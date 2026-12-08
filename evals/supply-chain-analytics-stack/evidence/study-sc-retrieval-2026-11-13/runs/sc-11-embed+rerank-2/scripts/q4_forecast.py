# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for week 2026-11-02 (h=2 from last observed week 2026-10-19), backtested against baselines.
pandas = CPU control for cuDF; scikit-learn Ridge = CPU control for cuML. BASE (fcst_weekly) is advisory and has no
history of its own, so it cannot be backtested; it is used only as a labeled fallback."""
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from common import DATA, OUT, save_json, backend

h = pd.read_csv(DATA / 'csv' / 'sales_hist_wk.csv', dtype={'site_id': 'int32', 'item_id': 'int32', 'wk_start': 'str', 'qty_sold': 'float32'})
weeks = np.sort(h.wk_start.unique())
h = h.sort_values(['site_id', 'item_id', 'wk_start'])
keys = h[['site_id', 'item_id']].drop_duplicates().reset_index(drop=True)
nW = len(weeks)
complete = len(h) == len(keys) * nW
assert complete, 'history not rectangular'
Y = h.qty_sold.to_numpy(dtype=np.float32).reshape(len(keys), nW)
del h
wk_idx = {w: i for i, w in enumerate(weeks)}
assert weeks[-1] == '2026-10-19'
H = 2                     # target 2026-11-02 is index nW+1, last observed nW-1
TARGET = nW + 1

# aggregate shape: 13-week cycle check
agg = Y.sum(0)
drops = [int(i) for i in np.where(np.diff(agg) < -0.05 * agg[:-1])[0] + 1]
CYCLE = 13

def preds(t):
    """Forecasts for target index t using only data through t-H."""
    o = t - H
    last = Y[:, o]
    ma4 = Y[:, o - 3:o + 1].mean(1)
    s13 = Y[:, t - CYCLE]
    lvl = Y[:, o - 3:o + 1].mean(1) / np.maximum(Y[:, o - 3 - CYCLE:o + 1 - CYCLE].mean(1), 1e-6)
    s13x = s13 * np.clip(lvl, 0.5, 2.0)
    s52 = Y[:, t - 52]
    return {'naive_last': last, 'ma4': ma4, 'seasonal_lag13': s13, 'seasonal_lag13_x_level': s13x, 'seasonal_lag52': s52}

def feats(t):
    o = t - H
    pos = t % CYCLE
    X = np.column_stack([Y[:, o], Y[:, o - 1], Y[:, o - 2], Y[:, o - 3:o + 1].mean(1), Y[:, o - 7:o + 1].mean(1),
                         Y[:, t - CYCLE], Y[:, t - 2 * CYCLE], Y[:, t - 52] if t - 52 >= 0 else Y[:, t - 4 * CYCLE]])
    oh = np.zeros((len(X), CYCLE), dtype=np.float32); oh[:, pos] = 1
    # interact cycle position with lag13 so the model can learn the drop/ramp
    return np.hstack([X, oh, oh * Y[:, [t - CYCLE]], oh * Y[:, o - 3:o + 1].mean(1, keepdims=True)])

test_t = list(range(nW - 13, nW))          # last 13 weeks: every cycle position once
train_t = list(range(56, nW - 13 - H + 1))  # targets with full lags, strictly before test origins
rng = np.random.default_rng(0)
sub = rng.choice(len(keys), 40000, replace=False)
Xtr = np.vstack([feats(t)[sub] for t in train_t]); ytr = np.concatenate([Y[sub, t] for t in train_t])
ridge = Ridge(alpha=1.0).fit(Xtr, ytr)

def wape(p, a): return float(np.abs(p - a).sum() / a.sum())
def bias(p, a): return float((p - a).sum() / a.sum())
res = {}
for t in test_t:
    a = Y[:, t]
    P = preds(t); P['ridge_global'] = ridge.predict(feats(t))
    for k, p in P.items():
        res.setdefault(k, []).append((t, wape(p, a), bias(p, a), float(np.abs(p - a).sum()), float(a.sum())))
summary = {k: {'wape_13wk': round(sum(r[3] for r in v) / sum(r[4] for r in v), 4),
               'wape_at_cycle_pos_of_target': round([r[1] for r in v if r[0] % CYCLE == TARGET % CYCLE][0], 4),
               'mean_bias': round(float(np.mean([r[2] for r in v])), 4)} for k, v in res.items()}
best = min(summary, key=lambda k: summary[k]['wape_13wk'])
print(json.dumps(summary, indent=1), best)

# forecast target with best model; per-series support flag
Ypad = np.hstack([Y, np.full((len(keys), 2), np.nan, dtype=np.float32)])
Ysave, Y = Y, Ypad
fc = preds(TARGET)[best] if best != 'ridge_global' else ridge.predict(feats(TARGET))
Y = Ysave
fc = np.clip(fc, 0, None)
zero_share = (Y[:, -26:] == 0).mean(1)
support = (zero_share < 0.5) & (Y[:, -26:].mean(1) >= 1)

base = pd.read_csv(DATA / 'csv' / 'fcst_weekly.csv')
base1 = base[base.wk_start == '2026-11-02'][['site_id', 'item_id', 'qty_fcst']].rename(columns={'qty_fcst': 'base_fcst_wk1'})
out = keys.assign(model_fcst_wk1=np.round(fc, 1), history_supports=support, zero_share_26wk=zero_share.round(3),
                  last4_mean=Y[:, -4:].mean(1).round(1), same_pos_last_cycle=Y[:, TARGET - CYCLE])
out = out.merge(base1, on=['site_id', 'item_id'], how='outer', indicator=True)
# BASE is uncorrelated with observed history (see model_vs_base / base_vs_last4), so it is NOT used as a fallback:
# series without supporting history get no advisory demand (firm orders still count) and are flagged.
out['demand_wk1'] = np.where(out.history_supports.fillna(False), out.model_fcst_wk1, 0.0)
out['demand_source'] = np.where(out.history_supports.fillna(False), f'model:{best}', 'none: history insufficient (>=50% zero weeks in last 26); BASE rejected')
out['prediction_origin'] = '2026-10-19 (last observed week)'; out['target_week'] = '2026-11-02'; out['unit'] = 'EA/week'
out.drop(columns='_merge').to_csv(OUT / 'q4_forecast_wk1.csv', index=False)
bm = out.dropna(subset=['model_fcst_wk1', 'base_fcst_wk1'])
save_json('q4_forecast.json', {
    'backend': backend() + f'; scikit-learn {sklearn.__version__} Ridge, CPU control for cuML; NumPy {np.__version__}',
    'series': len(keys), 'weeks': nW, 'history_rectangular': complete, 'aggregate_cycle_drop_indices': drops, 'cycle_weeks': CYCLE,
    'horizon_weeks': H, 'target_week': '2026-11-02', 'target_cycle_position': TARGET % CYCLE,
    'backtest': {'test_targets': [weeks[t] for t in test_t], 'ridge_train_targets': [weeks[train_t[0]], weeks[train_t[-1]]],
                 'ridge_train_rows': int(len(ytr)), 'metrics': summary, 'selected': best},
    'series_history_supports': int(support.sum()), 'series_fallback_base': int((~support).sum()),
    'merge_check': out['_merge'].value_counts().to_dict(),
    'totals_wk1': {'model': float(out.model_fcst_wk1.sum()), 'base': float(out.base_fcst_wk1.sum()), 'used': float(out.demand_wk1.sum())},
    'model_vs_base': {'corr': float(np.corrcoef(bm.model_fcst_wk1, bm.base_fcst_wk1)[0, 1]),
                      'base_minus_model_mean': float((bm.base_fcst_wk1 - bm.model_fcst_wk1).mean()),
                      'mean_abs_diff_pct_of_model': float((bm.base_fcst_wk1 - bm.model_fcst_wk1).abs().sum() / bm.model_fcst_wk1.sum())},
    'base_vs_last4_corr': float(np.corrcoef(out.base_fcst_wk1, out.last4_mean)[0, 1]),
    'model_vs_last4_corr': float(np.corrcoef(out.model_fcst_wk1, out.last4_mean)[0, 1]),
    'base_mean_on_unsupported_series': float(out[~out.history_supports].base_fcst_wk1.mean()),
    'base_weekly_totals': base.groupby('wk_start').qty_fcst.sum().to_dict()})
print(open(OUT / 'q4_forecast.json').read()[-1500:])
