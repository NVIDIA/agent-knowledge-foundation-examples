# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for week 2026-11-02 (site x item) from sales_hist_wk, with rolling-origin backtest.
sklearn Ridge is the CPU control for cuML Ridge; numpy baselines are the named baselines."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from common import *

h = pd.read_csv(DATA / 'csv' / 'sales_hist_wk.csv')  # same table as warehouse.sqlite sales_hist_wk (SOURCE.md)
h = h.sort_values(['site_id', 'item_id', 'wk_start'])
weeks = np.sort(h.wk_start.unique())
W = len(weeks)
keys = h[['site_id', 'item_id']].iloc[::W].reset_index(drop=True)
assert len(keys) * W == len(h), 'ragged history'
Y = h.qty_sold.to_numpy().reshape(-1, W).astype(float)
assert str(weeks[-1]) == '2026-10-19'
H = 2  # last observed week 2026-10-19; target week 2026-11-02 is two steps ahead

def feats(T):
    """Features known at origin index T (inclusive) for target T+H."""
    y = Y[:, :T + 1]
    m13 = y[:, -13:].mean(1); m13p = y[:, -26:-13].mean(1)
    return {'last': y[:, -1], 'ma4': y[:, -4:].mean(1), 'ma13': m13,
            's13': y[:, T + H - 13], 's26': y[:, T + H - 26], 's52': y[:, T + H - 52] if T + H - 52 >= 0 else m13,
            'growth13': np.where(m13p > 0, m13 / np.maximum(m13p, 1e-9), 1.0), 'm13p': m13p,
            'zeros13': (y[:, -13:] == 0).sum(1)}

def baselines(f):
    return {'naive_last': f['last'], 'ma4': f['ma4'], 'ma13': f['ma13'], 'snaive13': f['s13'],
            'snaive13_x_growth': f['s13'] * np.clip(f['growth13'], 0, 3), 'snaive52': f['s52']}

def X_of(f):
    sc = np.maximum(f['ma13'], 1.0)
    return np.column_stack([f['last'] / sc, f['ma4'] / sc, f['s13'] / sc, f['s26'] / sc, f['s52'] / sc,
                            f['m13p'] / sc, np.clip(f['growth13'], 0, 3), f['zeros13'] / 13]), sc

test_T = list(range(W - 1 - H - 7, W - 1 - H + 1))     # 8 origins, targets 2026-08-31 .. 2026-10-19
train_T = list(range(60, test_T[0] - H))               # targets strictly before first test target
rng = np.random.default_rng(0)
Xs, ys = [], []
for T in train_T:
    f = feats(T); X, sc = X_of(f)
    idx = rng.choice(len(Y), 20000, replace=False)
    Xs.append(X[idx]); ys.append(Y[idx, T + H] / sc[idx])
ridge = Ridge(alpha=1.0).fit(np.vstack(Xs), np.concatenate(ys))

def wape(p, a): return float(np.abs(p - a).sum() / a.sum())
rows, cohort_rows = [], []
for T in test_T:
    f = feats(T); a = Y[:, T + H]
    preds = baselines(f); X, sc = X_of(f); preds['ridge_global'] = np.clip(ridge.predict(X) * sc, 0, None)
    inter = f['zeros13'] >= 2
    for k, p in preds.items():
        rows.append({'origin': str(weeks[T]), 'target': str(weeks[T + H]), 'model': k, 'wape': wape(p, a),
                     'bias': float((p - a).sum() / a.sum()),
                     'wape_regular': wape(p[~inter], a[~inter]), 'wape_intermittent': wape(p[inter], a[inter]) if inter.any() and a[inter].sum() > 0 else None})
bt = pd.DataFrame(rows)
summary = bt.groupby('model')[['wape', 'bias', 'wape_regular', 'wape_intermittent']].mean().sort_values('wape')
best = summary.index[0]

# final forecast from origin = last week
T = W - 1
f = feats(T); preds = baselines(f); X, sc = X_of(f); preds['ridge_global'] = np.clip(ridge.predict(X) * sc, 0, None)
fc = keys.copy()
fc['wk_start'] = '2026-11-02'
fc['fcst_model'] = preds[best]
for k in ['ma4', 'snaive13_x_growth']:
    fc[f'fcst_{k}'] = preds[k]
fc['zeros_last13'] = f['zeros13']
fc['ma13'] = f['ma13']
# history-support rule: regular series -> selected model; intermittent/phase-out (>=2 zero weeks in last 13) -> MA4,
# flagged; BASE is never silently substituted.
fc['history_support'] = np.where(f['zeros13'] >= 2, 'intermittent_or_phaseout', 'regular')
fc['qty_fcst'] = np.where(fc.history_support == 'regular', fc.fcst_model, fc.fcst_ma4)
fc['method'] = np.where(fc.history_support == 'regular', best, 'ma4 (fallback: intermittent/phase-out history)')
base = sql("select site_id, item_id, qty_fcst as base_fcst from fcst_weekly where wk_start='2026-11-02'")
fc = fc.merge(base, on=['site_id', 'item_id'], how='left', validate='one_to_one')
assert fc[['site_id', 'item_id']].duplicated().sum() == 0 and np.isfinite(fc.qty_fcst).all() and (fc.qty_fcst >= 0).all()
fc['prediction_origin'] = '2026-10-19'; fc['horizon_weeks'] = H; fc['unit'] = 'EA/week'; fc['evidence'] = 'modeled (advisory)'
cmp_base = fc.groupby('history_support').agg(series=('qty_fcst', 'size'), our_fcst=('qty_fcst', 'sum'), base_fcst=('base_fcst', 'sum')).reset_index()
cmp_base['last_week_actual'] = [Y[(f['zeros13'] >= 2) == (s != 'regular'), -1].sum() for s in cmp_base.history_support]

write_csv('q4_backtest.csv', bt)
write_csv('q4_forecast_wk20261102.csv', fc[['site_id', 'item_id', 'wk_start', 'qty_fcst', 'method', 'history_support', 'base_fcst',
                                             'fcst_ma4', 'fcst_snaive13_x_growth', 'zeros_last13', 'prediction_origin', 'horizon_weeks', 'unit', 'evidence']])
write_json('q4_forecast_summary.json', {
    'estimator_backend': f'scikit-learn {sklearn.__version__} Ridge, CPU control for cuML; numpy baselines',
    'history': {'series': int(len(Y)), 'weeks': W, 'first': str(weeks[0]), 'last': str(weeks[-1])},
    'split': {'test_targets': [str(weeks[t + H]) for t in test_T], 'train_origins': f'{weeks[train_T[0]]}..{weeks[train_T[-1]]}', 'horizon_weeks': H,
              'train_sample_per_origin': 20000},
    'backtest_mean_by_model': summary.reset_index().to_dict('records'), 'selected_model': best,
    'base_fcst_validation': 'not possible: fcst_weekly holds only future weeks, no archived BASE forecasts to score',
    'totals_wk_2026_11_02': {'our_fcst': float(fc.qty_fcst.sum()), 'base_fcst': float(fc.base_fcst.sum()),
                             'last_actual_wk_2026_10_19': float(Y[:, -1].sum())},
    'by_history_support': cmp_base.to_dict('records')})
print(summary.to_string()); print(cmp_base.to_string()); print(fc.qty_fcst.sum(), fc.base_fcst.sum(), Y[:, -1].sum())
