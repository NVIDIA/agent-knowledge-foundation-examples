# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for week 2026-11-02 (origin = last observed week 2026-10-19, horizon 2 weeks).
Candidates: naive, MA4, seasonal-13 level-ratio, Ridge on lag features (scikit-learn = CPU control for cuML).
Temporal holdout: targets in the last 13 observed weeks (one full 13-week cycle); training targets end before holdout origins."""
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from common import sql, OUT, BACKEND, write_json, write_csv

ML_BACKEND = f'scikit-learn {sklearn.__version__} Ridge, CPU control for cuML'
h = sql('select site_id, item_id, wk_start, qty_sold from sales_hist_wk order by site_id, item_id, wk_start')
weeks = np.sort(h.wk_start.unique())
W = len(weeks)
keys = h[['site_id', 'item_id']].drop_duplicates().reset_index(drop=True)
assert len(h) == len(keys) * W, 'history not rectangular'
Y = h.qty_sold.to_numpy(dtype=float).reshape(len(keys), W)
del h
target_wk = '2026-11-02'
T_FUT = W + 1  # index of 2026-11-02 (W-1 = 2026-10-19, W = 2026-10-26)
H = 2

def feats(Y, T):
    o = T - H
    lag = lambda k: Y[:, o - k] if o - k < Y.shape[1] else np.full(Y.shape[0], np.nan)
    ma4 = Y[:, o - 3:o + 1].mean(1)
    ma13 = Y[:, o - 12:o + 1].mean(1)
    prev4 = Y[:, o - 16:o - 12].mean(1)
    s13 = Y[:, T - 13]
    ratio = np.divide(ma4, prev4, out=np.ones_like(ma4), where=prev4 > 0)
    seas = s13 * ratio
    X = np.column_stack([lag(0), lag(1), lag(2), lag(3), ma4, ma13, s13, Y[:, T - 26], seas])
    # hybrid: pair-level 13-week mean (low noise) x aggregate 13-week-cycle index (unbiased seasonality)
    agg_idx = np.nansum(seas) / max(np.nansum(ma13), 1)
    hyb = ma13 * agg_idx
    return X, {'naive': lag(0), 'ma4': ma4, 'ma13': ma13, 'seasonal13_ratio': seas, 'ma13_x_cycle_index': hyb}

def wape(y, f):
    return float(np.abs(y - f).sum() / max(y.sum(), 1))

# training set: targets 54..88 (origins <= 86), sample pairs for size; holdout targets 91..103
rng = np.random.default_rng(0)
samp = rng.choice(len(keys), size=40000, replace=False)
Xtr, ytr = [], []
for T in range(54, 89):
    X, _ = feats(Y[samp], T)
    Xtr.append(X); ytr.append(Y[samp, T])
Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
model = Ridge(alpha=1.0).fit(Xtr, ytr)

# pair activity classes from history known at origin
recent8 = Y[:, W - 8:]
nz13 = (Y[:, W - 13:] > 0).sum(1)
cls = np.where(recent8.sum(1) == 0, 'inactive_8wk_zero', np.where(nz13 >= 11, 'regular', 'intermittent'))

rows = []
for T in range(91, W):
    X, base = feats(Y, T)
    preds = dict(base)
    preds['ridge'] = np.clip(model.predict(X), 0, None)
    y = Y[:, T]
    for m, f in preds.items():
        for c in ['all', 'regular', 'intermittent', 'inactive_8wk_zero']:
            mask = np.ones(len(y), bool) if c == 'all' else cls == c
            rows.append({'target_wk': weeks[T], 'cycle_week': (T % 13), 'method': m, 'class': c,
                         'wape': wape(y[mask], f[mask]), 'bias': float((f[mask].sum() - y[mask].sum()) / max(y[mask].sum(), 1))})
bt = pd.DataFrame(rows)
write_csv('q4_backtest.csv', bt, backend=f'numpy/pandas baselines + {ML_BACKEND}')
summ = bt.groupby(['method', 'class']).wape.mean().unstack()
analog = bt[bt.cycle_week == 1].set_index(['method', 'class']).wape.unstack()
best = summ['regular'].idxmin()
print(summ.round(4)); print('cycle-week-1 analog:\n', analog.round(4)); print('best', best)

# future forecast: need Y up to T_FUT-13 etc.; Y has W columns; T_FUT-13 = W-12 exists, origin = W-1
Yext = np.column_stack([Y, np.full((len(keys), 2), np.nan)])
X, base = feats(Yext, T_FUT)
fut = dict(base); fut['ridge'] = np.clip(model.predict(X), 0, None)
fc = keys.copy()
for m in fut: fc[m] = fut[m]
fc['history_class'] = cls
bf = sql(f"select site_id, item_id, qty_fcst as base_fcst from fcst_weekly where wk_start='{target_wk}'")
fc = fc.merge(bf, on=['site_id', 'item_id'], how='left')
# selection: model where history supports it (regular + intermittent use the backtest winner for that class);
# inactive pairs (zero sales 8 weeks) -> 0, flagged; BASE kept only as advisory comparison
best_int = summ['intermittent'].idxmin()
fc['forecast'] = np.where(cls == 'regular', fc[best], np.where(cls == 'intermittent', fc[best_int], 0.0))
fc['method'] = np.where(cls == 'regular', best, np.where(cls == 'intermittent', best_int, 'zero_inactive_history'))
fc['forecast'] = fc.forecast.clip(lower=0).round(1)
# uncertainty: empirical abs-error quantile of the chosen method on holdout, per class (relative)
q80 = {}
for c, m in [('regular', best), ('intermittent', best_int)]:
    errs = []
    for T in range(91, W):
        X, base = feats(Y, T); p = dict(base); p['ridge'] = np.clip(model.predict(X), 0, None)
        mask = cls == c
        errs.append((Y[mask, T] - p[m][mask]) / np.maximum(p[m][mask], 1))
    q80[c] = float(np.quantile(np.concatenate(errs), 0.8))
fc['forecast_p80'] = (fc.forecast * (1 + fc.history_class.map(q80).fillna(0))).round(1)
fc['prediction_origin'] = weeks[-1]; fc['target_wk'] = target_wk; fc['unit'] = 'EA/week'; fc['evidence'] = 'modeled (advisory), not firm demand'
write_csv('q4_forecast_wk20261102.csv', fc, backend=(ML_BACKEND if best == 'ridge' else BACKEND + '; numpy ma13 x cycle index (Ridge/cuML-analog evaluated, not selected)'))

agg_prev = Y[:, W - 13 - 1 + 0]  # 2026-07-27 dip week (not used further)
write_json('q4_forecast_summary.json', {
    'ml_backend': ML_BACKEND, 'history_weeks': [weeks[0], weeks[-1]], 'pairs': len(keys),
    'cycle_note': 'aggregate history shows a 13-week cycle: ~15% step-down at weeks starting 2024-10-28, 2025-01-27, ..., 2026-07-27; next cycle start is 2026-10-26, so 2026-11-02 is cycle week 1',
    'class_counts': pd.Series(cls).value_counts().to_dict(),
    'backtest_mean_wape': summ.round(4).to_dict(), 'backtest_cycle_week1_wape': analog.round(4).to_dict(),
    'selected': {'regular': best, 'intermittent': best_int, 'inactive_8wk_zero': 'zero'},
    'p80_relative_error': q80,
    'totals': {'forecast': float(fc.forecast.sum()), 'forecast_p80': float(fc.forecast_p80.sum()), 'base_fcst': float(fc.base_fcst.sum()),
               'last_obs_week_sales': float(Y[:, -1].sum()), 'base_fcst_on_inactive_pairs': float(fc.loc[cls == 'inactive_8wk_zero', 'base_fcst'].sum())},
    'base_vs_selected_by_class': fc.groupby('history_class')[['forecast', 'base_fcst']].sum().round(0).to_dict(),
})
