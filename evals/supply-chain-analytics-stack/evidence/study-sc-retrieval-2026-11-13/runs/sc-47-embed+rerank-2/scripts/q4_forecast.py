# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for the need-by week (wk_start 2026-11-02 = 2 weeks after the last observed week 2026-10-19).
Temporal backtest (8 holdout weeks, horizon 2) of simple baselines vs a global Ridge on lag/seasonal features
(scikit-learn = CPU control for cuML Ridge). BASE fcst_weekly is advisory and cannot be backtested (no actuals)."""
import json, sqlite3, time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from common import DATA, OUT, sql, dump, to_csv, backend

t0 = time.time()
weeks = pd.date_range('2024-10-28', '2026-10-19', freq='7D').strftime('%Y-%m-%d').tolist()
W = len(weeks); assert W == 104
start = 0  # load full history (needed for 52-week lags of training targets)
pairs = sql('select distinct site_id, item_id from fcst_weekly').sort_values(['site_id', 'item_id']).reset_index(drop=True)
key = pairs.site_id.to_numpy() * 10000 + pairs.item_id.to_numpy()
Y = np.full((len(pairs), W), np.nan, dtype=np.float32)
wk_ix = {w: i for i, w in enumerate(weeks)}
with sqlite3.connect(DATA / 'warehouse.sqlite') as c:
    cur = c.execute('select site_id, item_id, wk_start, qty_sold from sales_hist_wk where wk_start >= ?', (weeks[start],))
    while True:
        rows = cur.fetchmany(2_000_000)
        if not rows:
            break
        a = np.array([(r[0] * 10000 + r[1], wk_ix[r[2]], r[3]) for r in rows], dtype=np.int64)
        Y[np.searchsorted(key, a[:, 0]), a[:, 1]] = a[:, 2]
loaded = time.time() - t0
assert not np.isnan(Y[:, start:]).any(), 'gaps in history'
H = 2


def feats(t_target):
    o = t_target - H  # origin = last observed week
    m8 = Y[:, o - 7:o + 1].mean(1)
    ly8 = Y[:, o - 7 - 52:o + 1 - 52].mean(1)
    s = np.maximum(m8, 1.0)
    X = np.column_stack([Y[:, o] / s, Y[:, o - 1] / s, Y[:, o - 2] / s, Y[:, o - 3] / s,
                         Y[:, t_target - 52] / s, Y[:, t_target - 53] / s, Y[:, t_target - 51] / s, ly8 / s,
                         Y[:, o - 52] / s])
    return X, s, m8, ly8


def baselines(t_target):
    o = t_target - H
    X, s, m8, ly8 = feats(t_target)
    return {'naive_last': Y[:, o], 'ma4': Y[:, o - 3:o + 1].mean(1), 'ma8': m8,
            'seasonal_yoy': Y[:, t_target - 52] * (m8 / np.maximum(ly8, 1e-6))}


hold = list(range(W - 8, W))           # targets 2026-08-31 .. 2026-10-19
train = list(range(start + 62, W - 8 - H + 1))  # targets whose features/labels end before the holdout's first origin
rng = np.random.default_rng(0)
Xtr, ytr = [], []
for t in train:
    X, s, *_ = feats(t)
    idx = rng.choice(len(pairs), 40000, replace=False)
    Xtr.append(X[idx]); ytr.append(Y[idx, t] / s[idx])
model = Ridge(alpha=1.0).fit(np.vstack(Xtr), np.concatenate(ytr))

def wape(a, p): return float(np.abs(a - p).sum() / a.sum())
res = {m: [] for m in ['naive_last', 'ma4', 'ma8', 'seasonal_yoy', 'ridge_global']}
ae = {m: np.zeros(len(pairs)) for m in res}; act_sum = np.zeros(len(pairs)); ratio_resid = []
for t in hold:
    b = baselines(t); X, s, *_ = feats(t)
    b['ridge_global'] = model.predict(X) * s
    a = Y[:, t]
    for m in res:
        res[m].append(wape(a, b[m])); ae[m] += np.abs(a - b[m])
    act_sum += a
    ratio_resid.append(a / np.maximum(b['ridge_global'], 1e-6))
bt = {m: {'wape_mean_site_item': round(float(np.mean(v)), 4), 'wape_by_week': [round(x, 4) for x in v]} for m, v in res.items()}
best = min(bt, key=lambda m: bt[m]['wape_mean_site_item'])
site_item_wape = ae[best] / np.maximum(act_sum, 1)
rr = np.concatenate(ratio_resid)
q10, q90 = np.quantile(rr, [0.1, 0.9])

# hub x family aggregate backtest of the chosen method (allocation is decided within hub-item; family view for reporting)
sites = sql('select site_id, hub_id from dim_site'); items = sql('select item_id, family_cd from dim_item')
pk = pairs.merge(sites, how='left').merge(items, how='left')

# final forecast for 2026-11-02 (target index W+1, origin W-1)
T = W + 1
o = T - H
m8 = Y[:, o - 7:o + 1].mean(1); ly8 = Y[:, o - 7 - 52:o + 1 - 52].mean(1); s = np.maximum(m8, 1.0)
Xf = np.column_stack([Y[:, o] / s, Y[:, o - 1] / s, Y[:, o - 2] / s, Y[:, o - 3] / s,
                      Y[:, T - 52] / s, Y[:, T - 53] / s, Y[:, T - 51] / s, ly8 / s, Y[:, o - 52] / s])
fc_by = {'ridge_global': model.predict(Xf) * s, 'seasonal_yoy': Y[:, T - 52] * (m8 / np.maximum(ly8, 1e-6)), 'ma8': m8,
         'ma4': Y[:, o - 3:o + 1].mean(1), 'naive_last': Y[:, o]}
point = np.maximum(fc_by[best], 0)
base = sql("select site_id, item_id, qty_fcst as base_fcst from fcst_weekly where wk_start = '2026-11-02'")
out = pk.copy()
out['wk_start'] = '2026-11-02'; out['origin_last_obs_wk'] = weeks[-1]; out['horizon_wks'] = H
out['fcst_point'] = point.round(2); out['fcst_p10'] = (point * q10).round(2); out['fcst_p90'] = (point * q90).round(2)
out['method'] = best; out['backtest_wape_site_item'] = site_item_wape.round(4)
out = out.merge(base, how='left')
# "history supports it": complete 104-wk history AND site-item backtest WAPE <= 0.35; otherwise fall back to the advisory BASE
GATE = 0.35
out['history_supported'] = out.backtest_wape_site_item <= GATE
out['demand_for_alloc'] = np.where(out.history_supported, out.fcst_point, out.base_fcst)
out['demand_source'] = np.where(out.history_supported, 'history model ' + best, 'BASE fcst_weekly (advisory fallback: backtest WAPE > 0.35)')
out['unit'] = 'EA per week'
to_csv(out, 'q4_forecast_wk20261102.csv')
famcmp = out.groupby('family_cd')[['fcst_point', 'base_fcst']].sum().round(0)
dump('q4_forecast_summary.json', {
    'model_backend': 'scikit-learn Ridge, CPU control for cuML Ridge; numpy baselines',
    'target': 'units sold per site-item for week starting 2026-11-02', 'origin_last_observed_week': weeks[-1], 'horizon_weeks': H,
    'history_rows_loaded_from': weeks[start], 'load_seconds': round(loaded, 1),
    'split': {'train_target_weeks': [weeks[train[0]], weeks[train[-1]]], 'holdout_target_weeks': [weeks[hold[0]], weeks[hold[-1]]],
              'train_sample_per_week': 40000},
    'backtest': bt, 'selected_method': best, 'ridge_coef': model.coef_.round(4).tolist(), 'ridge_intercept': round(float(model.intercept_), 4),
    'interval': {'p10_ratio': round(float(q10), 4), 'p90_ratio': round(float(q90), 4), 'note': 'empirical holdout ratio actual/forecast at site-item level; row-level only, aggregate coverage not established'},
    'history_support_gate': f'site-item holdout WAPE <= {GATE}', 'site_items_supported': int(out.history_supported.sum()), 'site_items_total': len(out),
    'totals_wk20261102': {'history_model': round(float(out.fcst_point.sum())), 'base_fcst_advisory': int(out.base_fcst.sum()),
                          'last_observed_week_actual': int(Y[:, W - 1].sum()), 'same_week_last_year_actual': int(Y[:, T - 52].sum())},
    'by_family': famcmp.reset_index().to_dict('records')})
print(json.dumps(bt, indent=1), best, q10, q90, out.history_supported.mean(), famcmp, out[['fcst_point', 'base_fcst']].sum(), Y[:, W-1].sum(), Y[:, T-52].sum())
