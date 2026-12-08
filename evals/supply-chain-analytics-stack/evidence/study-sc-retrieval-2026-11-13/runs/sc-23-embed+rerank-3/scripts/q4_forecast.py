# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: forecast site-item demand for week 2026-11-02 from sales history, with a held-out backtest.

Context cutoff: last observed week 2026-10-19 (week of 2026-10-26 is in progress, not in history), so the
target week 2026-11-02 is horizon h=2 weeks. Backtest uses the same h=2 origin rule on 12 held-out weeks
(2026-07-27..2026-10-19); the model is fit only on targets that end before the first held-out origin.
Candidates: MA4 baseline, seasonal-naive-13 (the history has a 13-week cycle), and a global Ridge on
level-normalised lags (scikit-learn, CPU control for cuML Ridge). Provided fcst_weekly BASE is advisory
and cannot be backtested (no past vintages); it is compared to the selected model.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge

RUN = Path(__file__).resolve().parents[1]
CSV, OUT = RUN / 'data' / 'csv', RUN / 'outputs'
BACKEND = f'pandas {pd.__version__} (CPU control for cuDF) + scikit-learn {sklearn.__version__} Ridge (CPU control for cuML)'
H = 2

h = pd.read_csv(CSV / 'sales_hist_wk.csv', dtype={'site_id': 'int32', 'item_id': 'int32', 'qty_sold': 'float32'})
weeks = np.sort(h.wk_start.unique())
assert len(weeks) == 104 and weeks[-1] == '2026-10-19'
h = h.sort_values(['site_id', 'item_id', 'wk_start'])
n_per = h.groupby(['site_id', 'item_id'], sort=False).size()
assert (n_per == 104).all()
keys = h[['site_id', 'item_id']].iloc[::104].reset_index(drop=True)
Y = h.qty_sold.to_numpy().reshape(-1, 104).astype(np.float64)
del h
N = len(Y)
POS = np.arange(200) % 13          # cycle position; index 0 = 2024-10-28
LAGS = list(range(H, H + 13)) + [26, 52]


def feats(Yc, t):
    """features for target index t using only y[..t-H]"""
    lvl = Yc[:, t - H - 12:t - H + 1].mean(1) + 1.0
    X = [Yc[:, t - l] / lvl[:, None].ravel() for l in LAGS]
    oh = np.zeros((len(Yc), 13)); oh[:, POS[t]] = 1
    return np.column_stack(X + [oh]), lvl


def ma4(Yc, t):
    return Yc[:, t - H - 3:t - H + 1].mean(1)


def snaive13(Yc, t):
    return Yc[:, t - 13]


test_t = list(range(92, 104))
train_t = list(range(56, 92 - H))
rng = np.random.default_rng(0)
tr_idx = rng.choice(N, size=min(60000, N), replace=False)
Xs, ys = [], []
for t in train_t:
    X, lvl = feats(Y[tr_idx], t)
    Xs.append(X); ys.append(Y[tr_idx, t] / lvl)
model = Ridge(alpha=1.0).fit(np.vstack(Xs), np.concatenate(ys))
del Xs, ys


def ridge(Yc, t):
    X, lvl = feats(Yc, t)
    return np.clip(model.predict(X) * lvl, 0, None)


cands = {'ma4_baseline': ma4, 'snaive13': snaive13, 'ridge_global': ridge}
abs_err = {c: np.zeros(N) for c in cands}
act_sum = np.zeros(N)
for t in test_t:
    act_sum += Y[:, t]
    for c, f in cands.items():
        abs_err[c] += np.abs(f(Y, t) - Y[:, t])
metrics = {c: {'wape_all': float(abs_err[c].sum() / act_sum.sum())} for c in cands}
best = min(metrics, key=lambda c: metrics[c]['wape_all'])
series_wape = abs_err[best] / np.maximum(act_sum, 1)
base_wape = abs_err['ma4_baseline'] / np.maximum(act_sum, 1)
recent_mean = Y[:, -13:].mean(1)
# "history supports it": series with sales in >= 10 of last 13 weeks, best-model held-out WAPE <= 0.35,
# (per-series comparison with MA4 is reported but not used as a gate: over 12 weeks it is too noisy)
active = (Y[:, -13:] > 0).sum(1) >= 10
supported = active & (series_wape <= 0.35)
for c in cands:
    metrics[c]['wape_supported'] = float(abs_err[c][supported].sum() / act_sum[supported].sum())
    metrics[c]['wape_unsupported'] = float(abs_err[c][~supported].sum() / max(act_sum[~supported].sum(), 1))

t_target = 105  # 2026-11-02
pred = cands[best](np.concatenate([Y, np.zeros((N, 2))], axis=1), t_target) if best != 'snaive13' else Y[:, t_target - 13]
fc = keys.copy()
fc['wk_start'] = '2026-11-02'
fc['fcst_model'] = pred
fc['history_supported'] = supported
fc['backtest_wape'] = series_wape
fc['ma4_backtest_wape'] = base_wape
fc['recent13_mean'] = recent_mean
fc['model_id'] = best
fc['prediction_origin'] = '2026-10-19 (last observed week); h=2'
base = pd.read_csv(CSV / 'fcst_weekly.csv')
base = base[base.wk_start == '2026-11-02'][['site_id', 'item_id', 'qty_fcst']].rename(columns={'qty_fcst': 'fcst_base_advisory'})
fc = fc.merge(base, on=['site_id', 'item_id'], how='left', validate='1:1')
assert fc.fcst_base_advisory.notna().all() and np.isfinite(fc.fcst_model).all() and (fc.fcst_model >= 0).all()
fc['fcst_used'] = np.where(fc.history_supported, fc.fcst_model, 0.0)
fc['fcst_used_unit'] = 'units/week, week 2026-11-02, advisory'
fc.to_csv(OUT / 'q4_forecast.csv', index=False)

ratio = fc.fcst_base_advisory / fc.fcst_model.clip(lower=1)
res = {'backend': BACKEND, 'target_week': '2026-11-02', 'horizon_weeks': H, 'context_cutoff': '2026-10-19',
       'backtest_weeks': [str(weeks[t]) for t in (test_t[0], test_t[-1])], 'train_target_weeks': [str(weeks[train_t[0]]), str(weeks[train_t[-1]])],
       'train_series_sample': int(len(tr_idx)), 'metrics_wape': metrics, 'selected_model': best,
       'support_rule': 'sold in >=10 of last 13 weeks AND selected-model held-out WAPE <= 0.35',
       'series': int(N), 'series_supported': int(supported.sum()), 'series_unsupported': int((~supported).sum()),
       'fcst_model_total_supported': float(fc.fcst_used.sum()), 'fcst_model_total_all': float(fc.fcst_model.sum()),
       'fcst_base_total': float(fc.fcst_base_advisory.sum()),
       'base_vs_model_ratio_quantiles': ratio.quantile([.05, .25, .5, .75, .95]).round(3).to_dict(),
       'note': 'Forecasts are advisory modelled evidence, not firm demand. BASE fcst has no vintages, so it cannot be backtested.'}
json.dump(res, open(OUT / 'q4_forecast_summary.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
