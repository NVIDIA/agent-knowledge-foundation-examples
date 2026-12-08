# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: forecast week-of-2026-11-02 demand per carried site-item from sales history (sales_hist_wk), with a
leakage-safe temporal backtest against simple baselines. sklearn HistGradientBoosting = CPU control for cuML.

Origin: last observed week 2026-10-19 (history ends there); target 2026-11-02 => horizon h = 2 weeks.
Backtest: train on targets <= 2026-07-13, test on the full 13-week cycle 2026-07-27 .. 2026-10-19 (embargo = h)."""
import sqlite3

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from common import DATA, OUT, backend, con, q, write_json

H = 2
c = con()
item = q('select item_id, family_cd from dim_item', c)
carry = q('select site_id, item_id, qty_fcst as base_fcst from fcst_weekly where wk_start="2026-11-02"', c)

# ---- load history into a dense (pair x week) matrix
cur = sqlite3.connect(DATA / 'warehouse.sqlite').execute('select site_id, item_id, wk_start, qty_sold from sales_hist_wk')
parts = []
while True:
    rows = cur.fetchmany(2_000_000)
    if not rows:
        break
    parts.append(pd.DataFrame(rows, columns=['site_id', 'item_id', 'wk', 'q']).astype({'site_id': 'int16', 'item_id': 'int16', 'q': 'int32'}))
hist = pd.concat(parts, ignore_index=True)
del parts
weeks = np.sort(hist.wk.unique())
pairs = carry[['site_id', 'item_id']].sort_values(['site_id', 'item_id']).reset_index(drop=True)
pairs['pid'] = np.arange(len(pairs))
hist = hist.merge(pairs, on=['site_id', 'item_id'])
widx = {w: i for i, w in enumerate(weeks)}
Y = np.full((len(pairs), len(weeks)), np.nan, dtype=np.float32)
Y[hist.pid.values, hist.wk.map(widx).values] = hist.q.values
coverage = dict(pairs=len(pairs), weeks=len(weeks), first=weeks[0], last=weeks[-1], missing_cells=int(np.isnan(Y).sum()),
                all_zero_series=int((np.nansum(Y, 1) == 0).sum()), hist_rows_used=len(hist))
del hist
assert weeks[-1] == '2026-10-19'
W = len(weeks)
fam_codes = pairs.merge(item, on='item_id').family_cd.astype('category')
fam = fam_codes.cat.codes.values

# all weeks continue on a 7-day grid; target index for 2026-11-02 is W-1+2
T_FINAL = W - 1 + H


def feats(t):
    """features for target week index t using only weeks <= t-H."""
    o = t - H
    f = {
        'lag_h': Y[:, o], 'mean4': Y[:, o - 3:o + 1].mean(1), 'mean8': Y[:, o - 7:o + 1].mean(1),
        'lag13': Y[:, t - 13], 'lag26': Y[:, t - 26], 'lag39': Y[:, t - 39], 'lag52': Y[:, t - 52],
        'lag14': Y[:, t - 14], 'lag12': Y[:, t - 12] if t - 12 <= o else Y[:, o],
        'mean13_prev': Y[:, t - 13 - 3:t - 13 + 1].mean(1), 'cycle_pos': np.full(len(Y), t % 13), 'fam': fam,
    }
    return pd.DataFrame(f)


def baselines(t):
    o = t - H
    return dict(naive_last=Y[:, o], mean4=Y[:, o - 3:o + 1].mean(1),
                seasonal13=Y[:, t - 13] * (Y[:, o - 3:o + 1].mean(1) / np.maximum(Y[:, o - 13 - 3:o - 13 + 1].mean(1), 1)),
                lag52=Y[:, t - 52])


test_t = list(range(W - 13, W))                       # 2026-07-27 .. 2026-10-19
train_t = list(range(53, W - 13 - H))                 # targets with lag52 available, before test minus embargo
rng = np.random.default_rng(0)
samp = rng.choice(len(Y), size=40000, replace=False)
Xtr = pd.concat([feats(t).iloc[samp] for t in train_t]); ytr = np.concatenate([Y[samp, t] for t in train_t])
model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, categorical_features=['fam'], random_state=0)
model.fit(Xtr, ytr)

rows = []
resid = []
for t in test_t:
    y = Y[:, t]
    pred = dict(hgb=model.predict(feats(t)), **baselines(t))
    for k, p in pred.items():
        rows.append(dict(target=weeks[t], model=k, wape=float(np.abs(p - y).sum() / y.sum()), bias=float((p - y).sum() / y.sum())))
    resid.append(pd.DataFrame({'fam': fam, 'pos': t % 13, 'err': y - pred['hgb'], 'y': y}))
bt = pd.DataFrame(rows)
bt_summary = bt.groupby('model').agg(wape=('wape', 'mean'), bias=('bias', 'mean')).sort_values('wape')
resid = pd.concat(resid)
# per-family held-out WAPE and residual quantiles (for an upside scenario; marginal per-row, not aggregate calibration)
fam_names = dict(enumerate(fam_codes.cat.categories))
fam_q = resid.groupby('fam').err.quantile([0.1, 0.9]).unstack().rename(index=fam_names)
fam_wape = resid.groupby('fam').apply(lambda d: np.abs(d.err).sum() / d.y.sum(), include_groups=False).rename(index=fam_names)
base_t_wape = bt[bt.model == 'mean4'].wape.mean()

# ---- refit on all available targets and forecast 2026-11-02
all_t = list(range(53, W))
Xall = pd.concat([feats(t).iloc[samp] for t in all_t]); yall = np.concatenate([Y[samp, t] for t in all_t])
final = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, categorical_features=['fam'], random_state=0).fit(Xall, yall)
# target index beyond the matrix: extend Y with NaN columns so feature lookups for lags <= origin work
Y = np.concatenate([Y, np.full((len(Y), H), np.nan, dtype=np.float32)], axis=1)
fc = final.predict(feats(T_FINAL))
gate_pass = bool(bt_summary.loc['hgb', 'wape'] < base_t_wape)
out = pairs[['site_id', 'item_id']].copy()
out['target_week'] = '2026-11-02'; out['origin'] = '2026-10-19'; out['horizon_wk'] = H
out['fcst_ml'] = np.maximum(fc, 0)
out = out.merge(carry, on=['site_id', 'item_id'])
out['family_cd'] = fam_codes.values
out['p10'] = np.maximum(out.fcst_ml + out.family_cd.map(fam_q[0.1]).astype(float), 0)
out['p90'] = out.fcst_ml + out.family_cd.map(fam_q[0.9]).astype(float)
out['method'] = np.where(gate_pass, 'hgb_lags_cycle (sklearn, CPU control for cuML)', 'fallback BASE')
out['fcst_used'] = out.fcst_ml if gate_pass else out.base_fcst
out['unit'] = 'EA/week'
assert out[['site_id', 'item_id']].duplicated().sum() == 0 and np.isfinite(out.fcst_used).all()
out.to_parquet(OUT / 'q4_forecast.parquet', index=False)

res = dict(backend=backend(ml=f'scikit-learn {sklearn.__version__} HistGradientBoostingRegressor, CPU control for cuML'),
           task=dict(entity='site_id x item_id (carried: has a fcst_weekly row)', target='qty_sold in week starting 2026-11-02',
                     origin='2026-10-19 (last history week)', horizon_weeks=H,
                     split=f'train targets {weeks[train_t[0]]}..{weeks[train_t[-1]]} (40k sampled series), test {weeks[test_t[0]]}..{weeks[test_t[-1]]} all series, embargo {H} wk'),
           history_coverage=coverage,
           backtest_mean_over_13_test_weeks=bt_summary.reset_index().to_dict('records'),
           backtest_by_week=bt.to_dict('records'),
           heldout_wape_by_family=fam_wape.to_dict(), residual_q10_q90_by_family=fam_q.reset_index().to_dict('records'),
           quality_gate=dict(rule='hgb mean WAPE < mean4 baseline WAPE on held-out cycle', passed=gate_pass),
           totals_week_2026_11_02=dict(ml=float(out.fcst_ml.sum()), base_model=float(out.base_fcst.sum()),
                                       last_week_actual_2026_10_19=float(np.nansum(Y[:, W - 1])),
                                       same_cycle_pos_2026_08_03_actual=float(np.nansum(Y[:, W - 1 + H - 13]))),
           note='Forecast is modeled/advisory evidence, not firm demand. p10/p90 are per-row marginal residual quantiles; summed bounds are descriptive only.')
write_json('q4_forecast.json', res)
print(bt_summary); print(fam_wape); print(res['totals_week_2026_11_02']); print(coverage)
