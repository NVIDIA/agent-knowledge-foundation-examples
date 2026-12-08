# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for the need-by week (wk 2026-11-02) from sales history, with a held-out backtest against simple
baselines. sklearn HistGradientBoosting/Ridge = CPU control for cuML. The BASE table forecast is advisory and kept separate."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from common import q, dump, backend, OUT

h = q("select site_id, item_id, wk_start, qty_sold from sales_hist_wk where wk_start >= '2025-06-02'")
W = h.pivot_table(index=['site_id', 'item_id'], columns='wk_start', values='qty_sold', aggfunc='sum').sort_index()
weeks = list(W.columns)
X = W.to_numpy(dtype=float)
keys = W.index.to_frame(index=False)
wi = {w: i for i, w in enumerate(weeks)}
last_obs = weeks[-1]  # 2026-10-19; target 2026-11-02 is horizon 2


def feats(origin_idx):
    """features known at origin (last observed week index); target = origin+2."""
    o = origin_idx
    lag = X[:, o - 7:o + 1]                     # last 8 weeks
    ly_t = X[:, o + 2 - 52]                     # same week last year as target
    ly_o = X[:, o - 52 - 7:o - 52 + 1].mean(1)  # last-year level aligned to origin window
    ma4, ma8 = lag[:, -4:].mean(1), lag.mean(1)
    slope = (lag[:, -4:].mean(1) - lag[:, :4].mean(1)) / 4
    return {'naive': lag[:, -1], 'ma4': ma4, 'ma8': ma8, 'ma4_trend': ma4 + slope * 3.5,
            'seasonal_ratio': np.where(ly_o > 0, ly_t * ma8 / np.where(ly_o > 0, ly_o, 1), ma8),
            'lag': lag, 'ly_t': ly_t, 'ly_o': ly_o}


def design(f):
    return np.column_stack([f['lag'], f['ly_t'], f['ly_o'], f['ma4_trend'], f['seasonal_ratio']])


# held-out backtest: train origins strictly before test origins; test targets 2026-10-05, 10-12, 10-19
test_origins = [wi['2026-09-21'], wi['2026-09-28'], wi['2026-10-05']]
train_origins = [wi['2026-08-17'], wi['2026-08-24'], wi['2026-08-31'], wi['2026-09-07']]  # targets <= 2026-09-21 (no overlap with test targets)
assert max(o + 2 for o in train_origins) <= min(test_origins)
rng = np.random.default_rng(0)
samp = rng.choice(len(X), 60000, replace=False)
Xtr = np.vstack([design(feats(o))[samp] for o in train_origins])
ytr = np.concatenate([X[samp, o + 2] for o in train_origins])
ridge = Ridge(alpha=1.0).fit(Xtr, ytr)

methods = ['naive', 'ma4', 'ma8', 'ma4_trend', 'seasonal_ratio', 'ridge']
err = {m: [] for m in methods}
abs_err_si = {m: np.zeros(len(X)) for m in methods}
act_si = np.zeros(len(X))
for o in test_origins:
    f = feats(o)
    y = X[:, o + 2]
    preds = {m: f[m] for m in methods if m != 'ridge'}
    preds['ridge'] = np.clip(ridge.predict(design(f)), 0, None)
    act_si += y
    for m in methods:
        abs_err_si[m] += np.abs(preds[m] - y)
        err[m].append({'target': weeks[o + 2], 'wape': float(np.abs(preds[m] - y).sum() / y.sum()), 'bias': float((preds[m] - y).sum() / y.sum())})
wape = {m: float(abs_err_si[m].sum() / act_si.sum()) for m in methods}
best = min(wape, key=wape.get)
baseline = 'naive'

# per-site-item support: history supports a forecast if recent sales exist and the chosen method's backtest WAPE <= 0.35
si_wape = np.where(act_si > 0, abs_err_si[best] / np.where(act_si > 0, act_si, 1), np.inf)
recent = X[:, -8:].sum(1)
supported = (recent > 0) & (si_wape <= 0.35)

# final forecast for wk 2026-11-02 from origin 2026-10-19 (refit ridge with all origins whose targets are observed)
if best == 'ridge':
    all_o = train_origins + test_origins + [wi['2026-10-12'] - 2 + 2]
    all_o = sorted(set(o for o in all_o if o + 2 <= wi[last_obs]))
    ridge = Ridge(alpha=1.0).fit(np.vstack([design(feats(o))[samp] for o in all_o]), np.concatenate([X[samp, o + 2] for o in all_o]))
fo = feats(wi[last_obs])
point = np.clip(ridge.predict(design(fo)), 0, None) if best == 'ridge' else fo[best]
fc = keys.copy()
fc['target_wk'] = '2026-11-02'
fc['origin_last_obs_wk'] = last_obs
fc['fcst_history'] = point
fc['backtest_wape_si'] = si_wape
fc['history_supported'] = supported
base = q("select site_id, item_id, qty_fcst as fcst_base from fcst_weekly where wk_start='2026-11-02'")
base2 = q("select site_id, item_id, qty_fcst as fcst_base_wk2 from fcst_weekly where wk_start='2026-11-09'")
fc = fc.merge(base, on=['site_id', 'item_id'], how='left').merge(base2, on=['site_id', 'item_id'], how='left')
# demand used downstream: history forecast where supported. BASE fails a plausibility check (≈0 correlation with
# recent actuals, see summary), so it is NOT used as fallback; weak-history site-items get an 8-wk mean, flagged, and
# are served after supported demand in the allocation.
fc['fcst_ma8'] = fo['ma8']
fc['demand_wk'] = np.where(fc.history_supported, fc.fcst_history, fc.fcst_ma8)
fc['demand_method'] = np.where(fc.history_supported, f'history:{best}', np.where(recent > 0, 'fallback:ma8 (weak history)', 'none: no sales in 8 wks'))
assert fc[['site_id', 'item_id']].duplicated().sum() == 0 and np.isfinite(fc.demand_wk).all() and (fc.demand_wk >= 0).all()
fc.to_csv(OUT / 'q4_forecast_site_item.csv', index=False)

# BASE table plausibility vs recent actuals (cannot be backtested: only future weeks are stored)
last4 = X[:, -4:].mean(1)
out = {'backend': backend() + '; scikit-learn Ridge, CPU control for cuML',
       'target': 'units sold per site-item in week starting 2026-11-02 (horizon 2 weeks from last observed week 2026-10-19)',
       'backtest': {'test_targets': [weeks[o + 2] for o in test_origins], 'train_targets_max': weeks[max(train_origins) + 2],
                    'wape': wape, 'per_origin': err, 'selected': best, 'baseline': baseline,
                    'lift_vs_naive_wape': wape[baseline] - wape[best],
                    'ridge_coef': dict(zip([f'lag{8 - i}' for i in range(8)] + ['ly_target', 'ly_level', 'ma4_trend', 'seasonal_ratio'], ridge.coef_.round(4).tolist()))},
       'support_rule': 'recent 8-wk sales > 0 and site-item backtest WAPE of selected method <= 0.35',
       'site_items': len(fc), 'history_supported': int(supported.sum()), 'weak_history_not_supported': int((~supported).sum()),
       'totals_wk_2026_11_02': {'history_forecast': float(point.sum()), 'BASE_fcst_weekly': float(fc.fcst_base.sum()),
                                'demand_used': float(fc.demand_wk.sum()), 'last_4wk_avg_actual': float(last4.sum())},
       'BASE_vs_recent_actuals': {'wape_BASE_vs_last4avg': float(np.abs(fc.fcst_base - last4).sum() / last4.sum()),
                                  'corr_BASE_last4avg': float(np.corrcoef(fc.fcst_base, last4)[0, 1]),
                                  'corr_history_fcst_last4avg': float(np.corrcoef(point, last4)[0, 1])},
       'evidence_class': 'modelled prediction (advisory); not firm demand'}
dump('q4_forecast_summary.json', out)
print(json.dumps(out, indent=1))
