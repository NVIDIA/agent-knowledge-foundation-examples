# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: forecast site-item demand for week 2026-11-02 from sales_hist_wk; backtest vs baselines.
sklearn Ridge is the CPU control for cuML Ridge; pandas is the CPU control for cuDF."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from common import *

h = sql('select site_id, item_id, wk_start, qty_sold from sales_hist_wk')
w = h.pivot_table(index=['site_id', 'item_id'], columns='wk_start', values='qty_sold', aggfunc='sum')
del h
weeks = list(w.columns)
assert weeks[-1] == '2026-10-19' and len(weeks) == 104 and w.notna().all().all()
Y = w.values.astype(np.float64)
N, W = Y.shape
H = 2                       # last observed week 2026-10-19 (idx 103) -> target 2026-11-02 (idx 105)
TARGET_IDX = W + 1          # 105
P = 13                      # 13-week cycle detected in weekly totals (drops at idx 13,26,...,91)
tot = Y.sum(0); drops = [int(i) for i in np.where(np.diff(tot) < -1e6)[0] + 1]


def feats(T):
    o = T - H
    m_rec = Y[:, o - 12:o + 1].mean(1); m_prev = Y[:, o - 25:o - 12].mean(1)
    seas = Y[:, T - P] if T - P < W else None
    return o, m_rec, m_prev, seas


def predict(T, method, ridge=None):
    o, m_rec, m_prev, seas = feats(T)
    if method == 'naive_last': return Y[:, o]
    if method == 'ma13': return m_rec
    if method == 'snaive13': return seas
    if method == 'snaive13_drift': return np.clip(seas + (m_rec - m_prev), 0, None)
    if method == 'ridge_lags':
        return np.clip(ridge_pred(ridge, T), 0, None)


def ridge_X(T):
    o = T - H
    scale = Y[:, o - 12:o + 1].mean(1) + 1.0
    lags = Y[:, o - 25:o + 1][:, ::-1] / scale[:, None]           # lags 0..25 behind origin
    pos = np.zeros((N, P)); pos[:, T % P] = 1                       # cycle position of target
    return np.hstack([lags, pos]), scale


def ridge_pred(model, T):
    X, s = ridge_X(T)
    return model.predict(X) * s


# train ridge on early targets (sampled series), evaluate on the last full cycle
rng = np.random.default_rng(0)
samp = rng.choice(N, 40000, replace=False)
TEST = list(range(W - P, W))           # targets idx 91..103 (2026-07-27..2026-10-19)
TRAIN = list(range(27 + H, TEST[0] - H))
Xs, ys = [], []
for T in TRAIN:
    X, s = ridge_X(T)
    Xs.append(X[samp]); ys.append(Y[samp, T] / s[samp])
ridge = Ridge(alpha=1.0).fit(np.vstack(Xs), np.concatenate(ys))

methods = ['naive_last', 'ma13', 'snaive13', 'snaive13_drift', 'ridge_lags']
err = {m: np.zeros(N) for m in methods}; bias = {m: 0.0 for m in methods}
act = np.zeros(N)
for T in TEST:
    act += Y[:, T]
    for m in methods:
        p = predict(T, m, ridge)
        err[m] += np.abs(p - Y[:, T]); bias[m] += (p - Y[:, T]).sum()
metrics = {m: {'wape': float(err[m].sum() / act.sum()), 'bias_pct': float(bias[m] / act.sum())} for m in methods}
best = min(methods, key=lambda m: metrics[m]['wape'])

# residual quantiles of best method for an upper scenario
res = np.stack([predict(T, best, ridge) - Y[:, T] for T in TEST], 1)
series_wape = err[best] / np.maximum(act, 1)
recent_mean = Y[:, -P:].mean(1)
zeros_recent = (Y[:, -P:] == 0).sum(1)
# history support rule: 104 weeks present (all), recent run-rate >= 1 unit/week, backtest series WAPE <= 0.5
supported = (series_wape <= 0.5) & (recent_mean >= 1.0)

fc_ours = predict(TARGET_IDX, best, ridge)
under = np.quantile(-res, 0.9, axis=1)  # 90th pct under-forecast in backtest
fc_p90 = fc_ours + np.clip(under, 0, None)

base = sql("select site_id, item_id, qty_fcst as fcst_base_wk1 from fcst_weekly where wk_start=?", (NEED_BY,)).set_index(['site_id', 'item_id'])
out = pd.DataFrame({'fcst_hist': fc_ours, 'fcst_hist_p90': fc_p90, 'backtest_wape': series_wape, 'recent13_mean': recent_mean,
                    'recent13_zero_weeks': zeros_recent, 'history_supported': supported}, index=w.index).join(base, how='outer')
out['fcst_base_wk1'] = out.fcst_base_wk1.fillna(0)
# planning forecast: own model where history supports it; else fallback = recent 13-week run-rate (explicit), never BASE alone
out['history_supported'] = out.history_supported.fillna(False).astype(bool)
out['fcst_plan'] = np.where(out.history_supported, out.fcst_hist, out.recent13_mean.fillna(0))
out['fcst_plan_method'] = np.where(out.history_supported, best, 'fallback_recent13_mean')
out['fcst_plan_p90'] = np.where(out.history_supported, out.fcst_hist_p90, out[['recent13_mean', 'fcst_base_wk1']].max(axis=1))
out = out.reset_index()
out['target_week'] = NEED_BY; out['origin_week'] = weeks[-1]; out['unit'] = 'EA/week'
write_csv(out, 'q4_forecast_site_item.csv')

summ = {'library': {'sklearn': sklearn.__version__, 'note': 'sklearn Ridge = CPU control for cuML Ridge; no cuML run'},
        'history': {'series': int(N), 'weeks': [weeks[0], weeks[-1]], 'cycle_drops_idx': drops, 'cycle_drop_weeks': [weeks[i] for i in drops], 'period_weeks': P},
        'origin': weeks[-1], 'target_week': NEED_BY, 'horizon_weeks': H,
        'backtest': {'targets': [weeks[TEST[0]], weeks[TEST[-1]]], 'train_targets': [weeks[TRAIN[0]], weeks[TRAIN[-1]]], 'metrics': metrics, 'selected': best,
                     'note': 'BASE has no historical vintages, so it cannot be backtested; compared on level only'},
        'support': {'supported_series': int(out.history_supported.sum()), 'unsupported_series': int((~out.history_supported).sum()),
                    'rule': 'backtest WAPE<=0.5 over last 13 weeks and recent 13-week mean >= 1/wk'},
        'totals_wk1': {'fcst_hist_selected': float(out.fcst_hist.sum()), 'fcst_plan': float(out.fcst_plan.sum()), 'fcst_plan_p90': float(out.fcst_plan_p90.sum()),
                       'fcst_base_advisory': float(out.fcst_base_wk1.sum()), 'last_obs_week_actual': float(tot[-1]),
                       'same_cycle_position_last_cycle_actual(2026-08-03)': float(tot[TARGET_IDX - P])},
        'base_vs_hist_on_supported': {'base_sum': float(out.loc[out.history_supported, 'fcst_base_wk1'].sum()), 'hist_sum': float(out.loc[out.history_supported, 'fcst_hist'].sum()),
                                      'corr': float(np.corrcoef(out.loc[out.history_supported, 'fcst_base_wk1'], out.loc[out.history_supported, 'fcst_hist'])[0, 1])},
        'base_on_series_with_13_zero_weeks': float(out.loc[out.recent13_zero_weeks == 13, 'fcst_base_wk1'].sum())}
write_json('q4_forecast_summary.json', summ)
print(json.dumps(summ, indent=1))
