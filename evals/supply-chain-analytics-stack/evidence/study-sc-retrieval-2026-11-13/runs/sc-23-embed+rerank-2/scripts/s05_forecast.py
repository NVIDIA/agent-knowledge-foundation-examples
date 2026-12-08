# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast per site-item from sales_hist_wk (104 complete weeks, last week 2026-10-19).
Candidates (fit per series on a trailing 39-week window, vectorised over all series):
  OLS trend + 13-week phase dummies | OLS trend | 4-week mean | 13-week seasonal naive.
Rolling-origin backtest at horizons 2-5 (2026-11-02 is h=2 from the last observed week), 4 origins.
One primary model chosen on a held-out origin (per-series selection was tested and overfit);
'history supports it' = primary model backtest WAPE <= 0.35.
Otherwise a labelled fallback (4-week mean). The BASE forecast in fcst_weekly is compared, not used, see output.
sklearn-free closed-form least squares (CPU control for cuML LinearRegression)."""
import json
import numpy as np
import pandas as pd
from common import read, OUT, backend, write_json, CSV

hist = pd.read_csv(CSV / 'sales_hist_wk.csv', engine='pyarrow').sort_values(['site_id', 'item_id', 'wk_start'])
weeks = np.sort(hist.wk_start.unique()); T = len(weeks)
assert T == 104 and len(hist) % T == 0
Y = hist.qty_sold.to_numpy().reshape(-1, T).astype(float)
keys = hist[['site_id', 'item_id']].iloc[::T].reset_index(drop=True)
assert not keys.duplicated().any()
W = 39
phase = np.arange(T + 8) % 13


def design(idx, season=True):
    t = idx.astype(float)
    cols = [np.ones_like(t), t]
    if season:
        cols += [(phase[idx] == k).astype(float) for k in range(1, 13)]
    return np.column_stack(cols)


def predict(model, o, hs):
    """fit on weeks o-W+1..o (inclusive), predict weeks o+h."""
    fit = np.arange(o - W + 1, o + 1); tgt = np.array([o + h for h in hs])
    if model in ('ols_season', 'ols_trend'):
        s = model == 'ols_season'
        X = design(fit, s); B, *_ = np.linalg.lstsq(X, Y[:, fit].T, rcond=None)
        return np.clip((design(tgt, s) @ B).T, 0, None)
    if model == 'ma4':
        return np.repeat(Y[:, o - 3:o + 1].mean(1, keepdims=True), len(hs), 1)
    if model == 'snaive13':
        return Y[:, tgt - 13]


MODELS = ['ols_season', 'ols_trend', 'ma4', 'snaive13']
HS = [2, 3, 4, 5]
ORIGINS = [86, 90, 94, 98]  # last-observed index; evaluates weeks up to index 103
err = {m: np.zeros(len(Y)) for m in MODELS}; act = np.zeros(len(Y))
err_h2 = {m: [] for m in MODELS}
err_o = {m: [] for m in MODELS}; act_o = []
for o in ORIGINS:
    A = Y[:, [o + h for h in HS]]
    act += A.sum(1); act_o.append(A.sum(1))
    for m in MODELS:
        P = predict(m, o, HS)
        err[m] += np.abs(P - A).sum(1); err_o[m].append(np.abs(P - A).sum(1))
        err_h2[m].append(P[:, 0] - A[:, 0])
E = np.column_stack([err[m] for m in MODELS])
best = E.argmin(1)
wape_best = E[np.arange(len(Y)), best] / np.maximum(act, 1)
wape_ma4 = err['ma4'] / np.maximum(act, 1)
# selection-honest check: choose on the first 3 origins, score on the last origin only
E3 = np.column_stack([sum(err_o[m][:3]) for m in MODELS]); b3 = E3.argmin(1)
L = np.column_stack([err_o[m][3] for m in MODELS])
honest = dict(selected_on=[str(weeks[x]) for x in ORIGINS[:3]], scored_on=str(weeks[ORIGINS[3]]),
              wape_selected=round(float(L[np.arange(len(Y)), b3].sum() / act_o[3].sum()), 4),
              wape_single_model={m: round(float(err_o[m][3].sum() / act_o[3].sum()), 4) for m in MODELS})
# per-series selection does not beat a single global model out of sample -> use one primary model for all series
PRIMARY = min(MODELS, key=lambda m: err_o[m][3].sum())
wape_primary = err[PRIMARY] / np.maximum(act, 1)
supported = wape_primary <= 0.35
best = np.full(len(Y), MODELS.index(PRIMARY)); wape_best = wape_primary

o = T - 1  # last observed = 2026-10-19 (index 103); 2026-10-26 = h1, 2026-11-02 = h2 ... 2026-11-23 = h5
F = np.zeros((len(Y), 4))
for mi, m in enumerate(MODELS):
    sel = best == mi
    if sel.any():
        F[sel] = predict(m, o, HS)[sel]
fb = ~supported
F[fb] = predict('ma4', o, HS)[fb]
# per-series empirical h2 residual quantile for an upside scenario (pooled relative, from backtest of chosen model)
res = np.column_stack([np.column_stack(err_h2[m]) for m in MODELS]).reshape(len(Y), len(MODELS), len(ORIGINS))
r_sel = res[np.arange(len(Y)), np.where(supported, best, MODELS.index('ma4'))]  # pred-actual
under = (-r_sel).clip(min=0)  # under-forecast amounts
rel_q90 = float(np.quantile((-r_sel / np.maximum(Y[:, -13:].mean(1, keepdims=True), 1)).ravel(), 0.9))

wk_out = ['2026-11-02', '2026-11-09', '2026-11-16', '2026-11-23']
out = keys.copy()
for j, w in enumerate(wk_out):
    out[f'fc_{w}'] = np.round(F[:, j], 2)
out['fc_p90_2026-11-02'] = np.round(F[:, 0] * (1 + max(rel_q90, 0)), 2)
out['method'] = np.where(supported, np.array(MODELS)[best], 'fallback_ma4')
out['supported_by_history'] = supported
out['backtest_wape'] = np.round(np.where(supported, wape_best, wape_ma4), 4)
out['recent13_zero_share'] = (Y[:, -13:] == 0).mean(1).round(3)
base = read('fcst_weekly').pivot_table(index=['site_id', 'item_id'], columns='wk_start', values='qty_fcst')
base = base.reindex(pd.MultiIndex.from_frame(keys))
out['base_2026-11-02'] = base['2026-11-02'].values
out['prediction_origin'] = '2026-10-19'; out['unit'] = 'EA/week'
out.to_csv(OUT / 'q4_forecast_site_item.csv', index=False)

B1 = out['base_2026-11-02'].to_numpy(float)
tot_hist = Y.sum(0)
summary = dict(
    backend=f'numpy {np.__version__} closed-form least squares, CPU control for cuML; {backend()}',
    history=dict(series=len(Y), weeks=T, first=str(weeks[0]), last=str(weeks[-1]), complete=True),
    backtest=dict(origins=[str(weeks[x]) for x in ORIGINS], horizons=HS, window_weeks=W,
                  overall_wape={m: round(float(err[m].sum() / act.sum()), 4) for m in MODELS},
                  primary_model=PRIMARY, primary_rule='single model with lowest WAPE on the held-out last origin',
                  selection_honest_check=honest,
                  primary_wape_supported_series=round(float(err[PRIMARY][supported].sum() / act[supported].sum()), 4),
                  ma4_wape_supported_series=round(float(err['ma4'][supported].sum() / act[supported].sum()), 4)),
    supported_series=int(supported.sum()), fallback_series=int(fb.sum()),
    fallback_reason='primary-model backtest WAPE > 0.35 (mostly intermittent / phasing-out series)',
    fallback_recent_zero_share_median=float(np.median(out.recent13_zero_share[fb])) if fb.any() else None,
    forecast_totals={w: round(float(F[:, j].sum())) for j, w in enumerate(wk_out)},
    upside_p90_relative_uplift=round(rel_q90, 4),
    base_forecast_check=dict(base_wk1_total=int(np.nansum(B1)), corr_base_vs_last_week=round(float(np.corrcoef(B1, Y[:, -1])[0, 1]), 4),
                             corr_base_vs_our_forecast=round(float(np.corrcoef(B1, F[:, 0])[0, 1]), 4),
                             base_over_our_wk1=round(float(np.nansum(B1) / F[:, 0].sum()), 4),
                             verdict='BASE (fcst_weekly, model_cd BASE) is uncorrelated with each series history; treated as advisory only, '
                                     'not used for allocation (no backtestable BASE vintages exist)'),
    aggregate_last_weeks={str(weeks[i]): int(tot_hist[i]) for i in range(T - 6, T)},
)
write_json('q4_forecast_summary.json', summary)
print(json.dumps(summary, indent=1))
