# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for the week starting 2026-11-02 (the need-by week) per site-item, where history supports it.

History: sales_hist_wk, last observed week 2026-10-19; the week of 2026-10-26 is in progress, so the target is
2 weeks past the last observation. Candidates are back-tested on held-out origins (target weeks 2026-09-21..10-19)
against naive baselines; the advisory BASE forecast (fcst_weekly) cannot be back-tested (future weeks only) and is
kept as a separate advisory comparison / fallback. scikit-learn Ridge is the CPU control for cuML."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from common import OUT, sql, write_csv, write_json

from common import con
START = '2025-03-31'
weeks = sql("select distinct wk_start from sales_hist_wk where site_id = 1 and wk_start >= ?", (START,)).wk_start.sort_values().tolist()
widx = {w: i for i, w in enumerate(weeks)}
keys = sql("select site_id, item_id from sales_hist_wk where wk_start = ?", (weeks[-1],)).sort_values(['site_id', 'item_id']).reset_index(drop=True)
code = (keys.site_id.values.astype(np.int64) * 100000 + keys.item_id.values)
Y = np.zeros((len(keys), len(weeks)), dtype=np.float32)
loaded = 0
with con() as c:
    for ch in pd.read_sql_query("select site_id, item_id, wk_start, qty_sold from sales_hist_wk where wk_start >= ?", c,
                                params=(START,), chunksize=2_000_000):
        k = np.searchsorted(code, ch.site_id.values.astype(np.int64) * 100000 + ch.item_id.values)
        assert (code[k] == ch.site_id.values.astype(np.int64) * 100000 + ch.item_id.values).all()
        Y[k, ch.wk_start.map(widx).values] = ch.qty_sold.values
        loaded += len(ch)
assert loaded == len(keys) * len(weeks), (loaded, len(keys), len(weeks))
W = len(weeks)  # last index = 2026-10-19
H = 2           # horizon: last observed week -> target week


def feats(t):
    """features known at origin o = t - H (all from weeks <= o) for target week t"""
    o = t - H
    ma4 = Y[:, o - 3:o + 1].mean(1)
    ma8 = Y[:, o - 7:o + 1].mean(1)
    ly = Y[:, t - 52]                     # same week last year
    ly_ma4 = Y[:, o - 55:o - 51].mean(1)  # last year's equivalent of the recent 4 weeks
    return np.column_stack([Y[:, o], Y[:, o - 1], ma4, ma8, ly, ly * np.where(ly_ma4 > 0, ma4 / np.maximum(ly_ma4, 1e-6), 1),
                            ma4 - Y[:, o - 7:o - 3].mean(1)])


def trend(X):
    # ma4 is centred 1.5 weeks before the origin; the target is H weeks after it. slope = (ma4 - previous ma4) / 4
    return np.maximum(X[:, 2] + (H + 1.5) * X[:, 6] / 4, 0)


PICK = {'naive_last': lambda X: X[:, 0], 'ma4': lambda X: X[:, 2], 'seasonal_ly_scaled': lambda X: X[:, 5], 'ma4_trend': trend}


def wape(y, p):
    return float(np.abs(y - p).sum() / max(y.sum(), 1))


test_t = list(range(W - 5, W))          # 5 held-out target weeks
train_t = list(range(57, W - 5 - H + 1))  # targets whose features fit in the window, strictly before held-out origins
assert all(t - H - 55 >= 0 for t in train_t)
rng = np.random.default_rng(0)
sample = rng.choice(len(keys), size=min(60000, len(keys)), replace=False)
Xtr = np.vstack([feats(t)[sample] for t in train_t])
ytr = np.concatenate([Y[sample, t] for t in train_t])
model = Ridge(alpha=1.0).fit(Xtr, ytr)

rows = []
for t in test_t:
    X, y = feats(t), Y[:, t]
    o = t - H
    preds = {'naive_last': Y[:, o], 'ma4': X[:, 2], 'seasonal_ly_scaled': X[:, 5], 'ridge_lags': np.maximum(model.predict(X), 0),
             'ma4_trend': trend(X)}
    for m, p in preds.items():
        rows.append({'target_week': weeks[t], 'method': m, 'wape': wape(y, p), 'bias': float((p - y).sum() / y.sum())})
bt = pd.DataFrame(rows)
summary = bt.groupby('method')[['wape', 'bias']].mean().reset_index().sort_values('wape')
write_csv('q4_forecast_backtest.csv', bt)
best = summary.iloc[0].method
baseline_wape = float(summary[summary.method == 'naive_last'].wape.iloc[0])

# ---- history-support screen per series (last 52 weeks): enough non-zero weeks and a stable enough level
last52 = Y[:, W - 52:]
nz = (last52 > 0).mean(1)
cv = last52.std(1) / np.maximum(last52.mean(1), 1e-6)
# per-series back-test error of the chosen method on held-out weeks
err = np.zeros(len(keys)); act = np.zeros(len(keys))
for t in test_t:
    X = feats(t)
    p = np.maximum(model.predict(X), 0) if best == 'ridge_lags' else PICK[best](X)
    err += np.abs(Y[:, t] - p); act += Y[:, t]
series_wape = err / np.maximum(act, 1)
supported = (nz >= 0.8) & (series_wape <= 0.5)

# ---- final forecast for 2026-11-02: refit on all available targets (still origin-safe), predict t = W - 1 + H
train_all = list(range(57, W))
Xa = np.vstack([feats(t)[sample] for t in train_all]); ya = np.concatenate([Y[sample, t] for t in train_all])
model_final = Ridge(alpha=1.0).fit(Xa, ya)
o = W - 1
ma4 = Y[:, o - 3:o + 1].mean(1); ma8 = Y[:, o - 7:o + 1].mean(1)
ly = Y[:, o + H - 52]; ly_ma4 = Y[:, o - 55:o - 51].mean(1)
Xf = np.column_stack([Y[:, o], Y[:, o - 1], ma4, ma8, ly, ly * np.where(ly_ma4 > 0, ma4 / np.maximum(ly_ma4, 1e-6), 1),
                      ma4 - Y[:, o - 7:o - 3].mean(1)])
pf = np.maximum(model_final.predict(Xf), 0) if best == 'ridge_lags' else PICK[best](Xf)

base = sql("select site_id, item_id, qty_fcst from fcst_weekly where wk_start = '2026-11-02' and model_cd = 'BASE'")
fc = keys.assign(fcst_model=np.round(pf, 1), history_supported=supported, nonzero_share_52w=nz.round(3),
                                   cv_52w=cv.round(3), series_backtest_wape=series_wape.round(3))
fc = fc.merge(base.rename(columns={'qty_fcst': 'fcst_base_advisory'}), on=['site_id', 'item_id'], how='left')
fc['fcst_used'] = np.where(fc.history_supported, fc.fcst_model, np.nan)
fc['fcst_method'] = np.where(fc.history_supported, f'{best} (back-tested)', 'not supported: no forecast tier')
fc['target_week'] = '2026-11-02'
fc['prediction_origin'] = weeks[-1]
write_csv('q4_forecast.csv', fc)
assert not fc.duplicated(['site_id', 'item_id']).any()

write_json('q4_forecast_summary.json', {
    'target_week': '2026-11-02', 'origin_last_observed_week': weeks[-1], 'horizon_weeks': H,
    'evidence_class': 'prediction (advisory); not a firm order',
    'backtest_mean_by_method': summary.to_dict('records'), 'chosen_method': best,
    'baseline_naive_wape': baseline_wape, 'heldout_target_weeks': [weeks[t] for t in test_t],
    'train_target_weeks': [weeks[train_t[0]], weeks[train_t[-1]]], 'train_sample_series': int(len(sample)),
    'ridge_coef': model_final.coef_.round(4).tolist(),
    'series': int(len(fc)), 'series_supported': int(supported.sum()),
    'fcst_total_used': float(np.nansum(fc.fcst_used)), 'fcst_total_model_all': float(fc.fcst_model.sum()),
    'base_advisory_total_same_keys': float(fc.fcst_base_advisory.sum()),
    'model_vs_base_wape': wape(fc.fcst_base_advisory.fillna(0).values, fc.fcst_model.values),
})
print(summary); print('supported', supported.sum(), 'of', len(fc)); print(fc.fcst_model.sum(), fc.fcst_base_advisory.sum())
