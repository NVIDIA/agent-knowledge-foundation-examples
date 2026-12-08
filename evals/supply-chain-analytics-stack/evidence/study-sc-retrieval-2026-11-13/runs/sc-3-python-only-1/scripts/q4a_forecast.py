# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: what might demand be? Backtested history-based forecast vs the advisory BASE forecast (fcst_weekly).

Grain: site_id x item_id x week. History: sales_hist_wk 2024-10-28 .. 2026-10-19 (104 weeks).
Target used downstream: week starting 2026-11-02 (the need-by week) = horizon 2 from the last observed week,
plus weeks 11-09..11-23 (h=3..5) for any supply left after the need-by week.
Backtest: origin 2026-09-21 (last week used), held out 09-28..10-19 (h=1..4); candidates fit only on data <= origin.
Global ridge regression (scikit-learn, CPU control for cuML) is trained on earlier origins only (<= 2026-08-24 targets).
"""
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge

from common import OUT, backend, q, write_json

t0 = time.time()
s = q('select site_id, item_id, wk_start, qty_sold from sales_hist_wk')
weeks = np.sort(s.wk_start.unique())
s['w'] = np.searchsorted(weeks, s.wk_start)
keys = s[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
keys['k'] = np.arange(len(keys))
s = s.merge(keys, on=['site_id', 'item_id'])
Y = np.zeros((len(keys), len(weeks)), dtype=np.float32)
Y[s.k.values, s.w.values] = s.qty_sold.values
del s
load_s = time.time() - t0
T = len(weeks)


def candidates(Y, o, h):
    """Forecast for week o+h using columns <= o only. Returns dict name -> vector."""
    last = Y[:, o]
    ma4, ma8, ma13 = Y[:, o - 3:o + 1].mean(1), Y[:, o - 7:o + 1].mean(1), Y[:, o - 12:o + 1].mean(1)
    # linear trend on last 13 weeks
    x = np.arange(13, dtype=np.float32) - 6
    seg = Y[:, o - 12:o + 1]
    slope = (seg * x).sum(1) / (x ** 2).sum()
    trend = np.clip(ma13 + slope * (6 + h), 0, None)
    # seasonal naive scaled by year-over-year level
    ly = Y[:, o + h - 52]
    ly8 = Y[:, o - 59:o - 51].mean(1)
    ratio = np.where(ly8 > 0, ma8 / np.maximum(ly8, 1e-6), 1.0)
    seas = np.clip(ly * np.clip(ratio, 0, 3), 0, None)
    return {'naive': last, 'ma4': ma4, 'ma8': ma8, 'ma13': ma13, 'trend13': trend, 'seasonal_yoy': seas}


def features(Y, o, h):
    c = candidates(Y, o, h)
    lags = Y[:, o - 7:o + 1]
    return np.column_stack([lags, c['ma13'], c['trend13'], c['seasonal_yoy'], Y[:, o + h - 52], np.full(len(Y), h)])


def wape(f, a):
    return float(np.abs(f - a).sum() / a.sum())


ORIGIN = int(np.where(weeks == '2026-09-21')[0][0])
H = [1, 2, 3, 4]

# --- train global ridge on earlier origins (targets strictly before the backtest window) ---
rng = np.random.default_rng(0)
sample = rng.choice(len(Y), size=60000, replace=False)
Xtr, ytr = [], []
for o in range(60, ORIGIN - 4, 3):          # origins with target <= ORIGIN (no overlap with held-out weeks)
    for h in H:
        if o + h <= ORIGIN:
            Xtr.append(features(Y[sample], o, h)); ytr.append(Y[sample, o + h])
Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
ridge = Ridge(alpha=1.0).fit(Xtr, ytr)

rows = []
pred_bt = {}
for h in H:
    actual = Y[:, ORIGIN + h]
    c = candidates(Y, ORIGIN, h)
    c['ridge_global'] = np.clip(ridge.predict(features(Y, ORIGIN, h)), 0, None)
    for name, f in c.items():
        rows.append({'method': name, 'h': h, 'wape': wape(f, actual), 'bias_pct': float(100 * (f.sum() / actual.sum() - 1))})
        pred_bt[(name, h)] = f
bt = pd.DataFrame(rows)
score = bt.groupby('method').wape.mean().sort_values()
baseline = 'ma4'

# --- stability gate: a method's production forecast must keep the relation to the ma4 baseline it showed in backtest ---
O = T - 1  # last observed week 2026-10-19
ma4_now = candidates(Y, O, 2)['ma4'].sum()
gate = []
for name in score.index:
    bt_ratio = pred_bt[(name, 2)].sum() / pred_bt[('ma4', 2)].sum()
    prod = np.clip(ridge.predict(features(Y, O, 2)), 0, None) if name == 'ridge_global' else candidates(Y, O, 2)[name]
    prod_ratio = prod.sum() / ma4_now
    gate.append({'method': name, 'backtest_wape': float(score[name]), 'backtest_ratio_to_ma4': float(bt_ratio),
                 'production_ratio_to_ma4': float(prod_ratio), 'passes': bool(abs(prod_ratio - bt_ratio) <= 0.03)})
gate = pd.DataFrame(gate)
best = gate[gate.passes].sort_values('backtest_wape').method.iloc[0]

# --- history-support gate (decided on information at the production origin) ---
recent_nz = (Y[:, O - 7:O + 1] > 0).sum(1)
hist_nz26 = (Y[:, O - 25:O + 1] > 0).sum(1)
# series-level backtest error of chosen method at h=2
a2 = Y[:, ORIGIN + 1:ORIGIN + 5]
f_bt = np.column_stack([pred_bt[(best, h)] for h in H])
series_wape = np.abs(f_bt - a2).sum(1) / np.maximum(a2.sum(1), 1)
status = np.where(recent_nz == 0, 'history_inactive',
                  np.where((hist_nz26 >= 20) & (recent_nz >= 6), 'history_supported', 'history_thin'))

# --- production forecasts for weeks 2026-11-02 .. 2026-11-23 (h = 2..5 from 2026-10-19) ---
target_weeks = ['2026-11-02', '2026-11-09', '2026-11-16', '2026-11-23']
fc = {}
for i, wk in enumerate(target_weeks):
    h = 2 + i
    if best == 'ridge_global':
        fc[wk] = np.clip(ridge.predict(features(Y, O, h)), 0, None)
    else:
        fc[wk] = candidates(Y, O, h)[best]
base = q('select site_id, item_id, wk_start, qty_fcst from fcst_weekly where model_cd = "BASE"')
base = base.pivot_table(index=['site_id', 'item_id'], columns='wk_start', values='qty_fcst').reset_index()
out = keys.copy()
out['history_status'] = status
out['backtest_series_wape'] = series_wape
out['recent_nonzero_weeks_8'] = recent_nz
for wk in target_weeks:
    out[f'model_{wk}'] = fc[wk]
out = out.merge(base.rename(columns={wk: f'base_{wk}' for wk in target_weeks}), on=['site_id', 'item_id'], how='left')
missing_base = int(out[f'base_{target_weeks[0]}'].isna().sum())
for wk in target_weeks:
    # used forecast: model where history supports it; 0 where history shows the series inactive; BASE otherwise
    out[f'used_{wk}'] = np.select([out.history_status == 'history_supported', out.history_status == 'history_inactive'],
                                  [out[f'model_{wk}'], 0.0], out[f'base_{wk}'].fillna(0))
out['used_method'] = out.history_status.map({'history_supported': f'{best} (backtested)',
                                             'history_inactive': 'zero: no sales in last 8 weeks (BASE ignored)',
                                             'history_thin': 'BASE fcst_weekly fallback (advisory, unvalidated)'})
out['prediction_origin'] = weeks[O]
out['unit'] = 'EA per week'
out.to_csv(OUT / 'q4_forecast.csv', index=False)
bt.to_csv(OUT / 'q4_forecast_backtest.csv', index=False)

sup = out.history_status == 'history_supported'
wk1 = target_weeks[0]
write_json('q4_forecast_summary.json', {
    'backend': backend(), 'ml_backend': f'scikit-learn {sklearn.__version__} Ridge, CPU control for cuML',
    'load_seconds': round(load_s, 1), 'series': len(keys), 'history_weeks': [str(weeks[0]), str(weeks[-1])],
    'backtest': {'origin': str(weeks[ORIGIN]), 'held_out_weeks': [str(weeks[ORIGIN + h]) for h in H],
                 'mean_wape_by_method': score.round(4).to_dict(), 'selected': best, 'gate_reference': baseline,
                 'stability_gate': gate.to_dict('records'),
                 'selected_backtest_bias_pct_h2': float(bt[(bt.method == best) & (bt.h == 2)].bias_pct.iloc[0]),
                 'selected_vs_naive_last_week_wape': [round(score[best], 4), round(score['naive'], 4)],
                 'ridge_training': {'series_sampled': len(sample), 'rows': int(len(ytr)), 'last_target_week': str(weeks[ORIGIN])}},
    'history_status_counts': out.history_status.value_counts().to_dict(),
    'missing_base_rows': missing_base,
    'week_2026_11_02_totals': {'model_supported_series': float(out.loc[sup, f'model_{wk1}'].sum()),
                               'base_supported_series': float(out.loc[sup, f'base_{wk1}'].sum()),
                               'base_all': float(out[f'base_{wk1}'].sum()), 'used_all': float(out[f'used_{wk1}'].sum()),
                               'last_actual_week_all': float(Y[:, O].sum())},
    'base_vs_model_on_supported_series_wape': float(np.abs(out.loc[sup, f'base_{wk1}'] - out.loc[sup, f'model_{wk1}']).sum() / out.loc[sup, f'model_{wk1}'].sum()),
    'base_on_inactive_series_units_wk1': float(out.loc[out.history_status == 'history_inactive', f'base_{wk1}'].sum()),
    'evidence_class': 'model estimate (advisory), not firm demand',
})
print(score, out.history_status.value_counts(), sep='\n')
