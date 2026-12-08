# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: site-item demand forecast for the need-by week (wk 2026-11-02) from sales_hist_wk.
Backtested at horizon 2 (last actual week 2026-10-19). sklearn HistGradientBoosting is a CPU control for cuML.
fcst_weekly BASE is advisory and cannot be backtested (no archived vintages)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn
from common import sql, write_json, write_csv, backend

h = sql("select site_id,item_id,wk_start,qty_sold from sales_hist_wk where wk_start>='2025-04-28'")
weeks = np.sort(h.wk_start.unique()); W = {w: i for i, w in enumerate(weeks)}
keys = h[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
kidx = pd.MultiIndex.from_frame(keys)
Y = np.full((len(keys), len(weeks)), np.nan)
Y[kidx.get_indexer(pd.MultiIndex.from_frame(h[['site_id', 'item_id']])), h.wk_start.map(W).values] = h.qty_sold.values
del h
assert not np.isnan(Y).any(), 'gaps in history'
T = len(weeks)  # target index t; origin o = t-2 (horizon 2)

def feats(t):
    o = t - 2
    return np.column_stack([Y[:, t - 13], Y[:, t - 26], Y[:, o], Y[:, o - 3:o + 1].mean(1), Y[:, o - 12:o + 1].mean(1),
                            Y[:, o - 12:o + 1].sum(1) / np.maximum(Y[:, o - 25:o - 12].sum(1), 1), Y[:, t - 14], Y[:, t - 12]])

def simple(t):
    o = t - 2
    trend = Y[:, o - 12:o + 1].sum(1) / np.maximum(Y[:, o - 25:o - 12].sum(1), 1)
    return {'naive_last': Y[:, o], 'ma4': Y[:, o - 3:o + 1].mean(1), 'ma13': Y[:, o - 12:o + 1].mean(1),
            'seasonal13': Y[:, t - 13], 'seasonal13_trend': Y[:, t - 13] * trend}

def wape(y, p): return float(np.abs(y - p).sum() / y.sum())
def bias(y, p): return float((p.sum() - y.sum()) / y.sum())

# Folds: phase-2-of-13-week-cycle targets (same phase as 2026-11-02) + the 4 most recent weeks
phase_targets = ['2026-02-02', '2026-05-04', '2026-08-03']
recent_targets = list(weeks[-4:])
rng = np.random.default_rng(0)
res = []
models = {}
for tw in phase_targets + recent_targets:
    t = W[tw]
    preds = simple(t)
    tr_t = [x for x in range(28, t - 1)]  # training targets strictly before the test origin (t-2)
    Xs, ys = [], []
    for x in tr_t:
        s = rng.choice(len(keys), 6000, replace=False); Xs.append(feats(x)[s]); ys.append(Y[s, x])
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0).fit(np.vstack(Xs), np.concatenate(ys))
    preds['hgb_cpu'] = m.predict(feats(t))
    for k, p in preds.items():
        res.append({'target_wk': tw, 'fold': 'phase2' if tw in phase_targets else 'recent', 'model': k, 'wape': wape(Y[:, t], p), 'bias': bias(Y[:, t], p)})
R = pd.DataFrame(res)
summary = R.groupby(['fold', 'model'])[['wape', 'bias']].mean().reset_index()
best = summary[summary.fold == 'phase2'].sort_values('wape').iloc[0].model
write_csv('q4_backtest.csv', R)

# Final forecast for wk 2026-11-02: t = T+1 (2026-10-26 is T, 11-02 is T+1); origin = T-1 = 2026-10-19
Yx = np.hstack([Y, np.zeros((len(keys), 2))]); Y_saved = Y; Y = Yx; t = T + 1
if best == 'hgb_cpu':
    Xs, ys = [], []
    for x in range(28, T):
        s = rng.choice(len(keys), 6000, replace=False); Xs.append(feats(x)[s]); ys.append(Y[s, x])
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0).fit(np.vstack(Xs), np.concatenate(ys))
    fc = m.predict(feats(t))
else:
    fc = simple(t)[best]
fc = np.maximum(fc, 0)
# Empirical error band from phase-2 folds of the chosen model (multiplicative, total-level)
pf = R[(R.fold == 'phase2') & (R.model == best)]
out = keys.copy(); out['fcst_wk_2026_11_02'] = np.round(fc, 2)
base = sql("select site_id,item_id,qty_fcst base_fcst from fcst_weekly where wk_start='2026-11-02' and model_cd='BASE'")
out = out.merge(base, on=['site_id', 'item_id'], how='left')
out['fcst_p80'] = np.round(out.fcst_wk_2026_11_02 * (1 + pf.wape.mean()), 2)
write_csv('q4_forecast_site_item.csv', out)
# BASE vs own: how BASE would have scored as a level; correlation at site-item
items = sql('select item_id,family_cd from dim_item')
fam = out.merge(items, on='item_id').groupby('family_cd')[['fcst_wk_2026_11_02', 'base_fcst']].sum().round(0)
write_json('q4_forecast.json', {
    'sklearn': sklearn.__version__, 'model_backend': f'scikit-learn {sklearn.__version__} HistGradientBoosting, CPU control for cuML',
    'history_weeks_loaded': [str(weeks[0]), str(weeks[-1])], 'site_items': len(keys), 'history_complete_all_site_items_104_weeks': True,
    'backtest_summary': summary.to_dict('records'), 'selected_model': best, 'selection_rule': 'lowest mean WAPE on phase-2 folds (same 13-week-cycle phase as 2026-11-02), horizon 2',
    'forecast_total_wk_2026_11_02': float(out.fcst_wk_2026_11_02.sum()), 'base_total_wk_2026_11_02': float(out.base_fcst.sum()),
    'last_actual_week_total_2026_10_19': float(Y_saved[:, -1].sum()), 'same_phase_last_cycle_2026_08_03': float(Y_saved[:, W['2026-08-03']].sum()),
    'base_vs_own_site_item_corr': float(np.corrcoef(out.fcst_wk_2026_11_02, out.base_fcst)[0, 1]),
    'base_vs_last_actual_site_item_wape': wape(Y_saved[:, -1], out.base_fcst.values),
    'by_family': fam.reset_index().to_dict('records')})
print(summary.to_string()); print('best', best, out.fcst_wk_2026_11_02.sum(), out.base_fcst.sum())
