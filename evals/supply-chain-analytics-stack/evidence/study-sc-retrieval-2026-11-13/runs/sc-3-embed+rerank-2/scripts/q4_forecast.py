# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for the allocation window (week starting 2026-10-26, h=1) and the next week (2026-11-02, h=2)
for every site-item in the Kestrel families (FRAME, SENSOR). scikit-learn = CPU control for cuML (cuml.accel can run it
unchanged). Time-ordered backtest: train on targets before week index 91, hold out one full 13-week cycle (91..103).
The advisory BASE forecast (fcst_weekly) is compared, not used, because it starts at 2026-11-02 and cannot be backtested."""
import json
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn
from common import *

h = sql("""select s.site_id, s.item_id, s.wk_start, s.qty_sold from sales_hist_wk s join dim_item i using(item_id)
           where i.family_cd in ('FRAME','SENSOR')""")
P = h.pivot_table(index=['site_id', 'item_id'], columns='wk_start', values='qty_sold', aggfunc='sum')
weeks = list(P.columns); Y = P.to_numpy(dtype=float)
assert not np.isnan(Y).any(), 'gaps in weekly history'
N, T = Y.shape  # T=104, last observed index 103 = 2026-10-19
CYCLE = 13
tot = Y.sum(0)
drops = [weeks[t] for t in range(1, T) if tot[t] < 0.93 * tot[t - 1]]


def feats(t_last, h):
    """features known at origin t_last (inclusive) for target t_last+h"""
    tgt = t_last + h
    L = Y[:, t_last - 12:t_last + 1][:, ::-1]  # lag1..lag13
    f = {f'lag{k+1}': L[:, k] for k in range(13)}
    f['m4'] = Y[:, t_last - 3:t_last + 1].mean(1); f['m13'] = Y[:, t_last - 12:t_last + 1].mean(1)
    f['m52'] = Y[:, t_last - 51:t_last + 1].mean(1)
    f['same_phase_13'] = Y[:, tgt - 13]; f['same_phase_26'] = Y[:, tgt - 26]; f['same_wk_52'] = Y[:, tgt - 52]
    f['trend13'] = (Y[:, t_last - 5:t_last + 1].mean(1) - Y[:, t_last - 12:t_last - 6].mean(1))
    ph = tgt % CYCLE
    for p in range(CYCLE):
        f[f'ph{p}'] = np.full(N, float(ph == p))
    f['ph0_x_m4'] = f['ph0'] * f['m4']
    return pd.DataFrame(f)


def wape(y, p):
    return float(np.abs(y - p).sum() / max(y.sum(), 1e-9))


HOLD0 = T - CYCLE  # first held-out target index (91)
rng = np.random.default_rng(0)
results, models = {}, {}
for H in (1, 2):
    Xtr, ytr = [], []
    for tgt in range(53 + H, HOLD0):
        sel = rng.choice(N, 12000, replace=False)
        Xtr.append(feats(tgt - H, H).iloc[sel]); ytr.append(Y[sel, tgt])
    Xtr = pd.concat(Xtr); ytr = np.concatenate(ytr)
    ridge = Ridge(alpha=1.0).fit(Xtr, ytr)
    hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0).fit(Xtr, ytr)
    rows = []
    for tgt in range(HOLD0, T):
        X = feats(tgt - H, H); y = Y[:, tgt]
        cands = {'naive_last': X.lag1.values, 'mean4': X.m4.values, 'seasonal_13': X.same_phase_13.values,
                 'ridge': np.clip(ridge.predict(X), 0, None), 'hgb': np.clip(hgb.predict(X), 0, None)}
        for k, p in cands.items():
            rows.append({'target_week': weeks[tgt], 'model': k, 'abs_err': float(np.abs(y - p).sum()), 'actual': float(y.sum()),
                         'bias': float((p - y).sum()), 'is_drop_week': weeks[tgt] in drops})
    bt = pd.DataFrame(rows)
    agg = bt.groupby('model').agg(abs_err=('abs_err', 'sum'), actual=('actual', 'sum'), bias=('bias', 'sum'))
    agg['wape'] = agg.abs_err / agg.actual; agg['bias_pct'] = agg.bias / agg.actual
    dw = bt[bt.is_drop_week].groupby('model').agg(abs_err=('abs_err', 'sum'), actual=('actual', 'sum'))
    agg['wape_drop_weeks'] = dw.abs_err / dw.actual
    results[f'h{H}'] = agg[['wape', 'bias_pct', 'wape_drop_weeks']].round(4).reset_index().to_dict('records')
    best = agg.wape.idxmin()
    models[H] = best
    # refit chosen model family on all targets up to T-1 and forecast
    Xa, ya = [], []
    for tgt in range(53 + H, T):
        sel = rng.choice(N, 12000, replace=False)
        Xa.append(feats(tgt - H, H).iloc[sel]); ya.append(Y[sel, tgt])
    Xa = pd.concat(Xa); ya = np.concatenate(ya)
    final = (Ridge(alpha=1.0) if best == 'ridge' else HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)).fit(Xa, ya) \
        if best in ('ridge', 'hgb') else None
    Xf = feats(T - 1, H)  # target T-1+H
    if final is not None:
        pf = np.clip(final.predict(Xf), 0, None)
    else:
        pf = {'naive_last': Xf.lag1, 'mean4': Xf.m4, 'seasonal_13': Xf.same_phase_13}[best].values
    # residual-based P80/P90 multipliers from the held-out cycle (chosen model)
    models[f'fc{H}'] = pf
    hold_pred = []
    for tgt in range(HOLD0, T):
        X = feats(tgt - H, H)
        m = {'ridge': ridge, 'hgb': hgb}.get(best)
        p = np.clip(m.predict(X), 0, None) if m is not None else {'naive_last': X.lag1, 'mean4': X.m4, 'seasonal_13': X.same_phase_13}[best].values
        hold_pred.append(pd.DataFrame({'p': p, 'y': Y[:, tgt]}))
    hp = pd.concat(hold_pred)
    models[f'q{H}'] = {'p80_add': float(np.quantile(hp.y - hp.p, 0.8)), 'p90_add': float(np.quantile(hp.y - hp.p, 0.9))}

# support classification: does the history support a forecast?
last13 = Y[:, -13:]
zeros13 = (last13 == 0).sum(1)
m13 = last13.mean(1); m52 = Y[:, -52:].mean(1)
supported = (zeros13 <= 2) & (m13 >= 5)
fc = pd.DataFrame(P.index.to_frame(index=False))
fc['fcst_wk_2026_10_26'] = models['fc1']; fc['fcst_wk_2026_11_02'] = models['fc2']
fc['mean_last4'] = Y[:, -4:].mean(1); fc['zero_weeks_last13'] = zeros13
fc['history_supports_model'] = supported
# where history does not support a model (intermittent / phasing out), use the recent mean (no extrapolation) and flag
fc.loc[~supported, 'fcst_wk_2026_10_26'] = fc.loc[~supported, 'mean_last4']
fc.loc[~supported, 'fcst_wk_2026_11_02'] = fc.loc[~supported, 'mean_last4']
fc['forecast_method'] = np.where(supported, models[1], 'mean_last4 (history insufficient: flagged)')
fc['fcst_p80_wk_2026_10_26'] = np.clip(fc.fcst_wk_2026_10_26 + np.where(supported, models['q1']['p80_add'], 0), 0, None)
base = sql("select site_id, item_id, qty_fcst as base_fcst_2026_11_02 from fcst_weekly where wk_start='2026-11-02'")
fc = fc.merge(base, on=['site_id', 'item_id'], how='left')
fc['prediction_origin'] = weeks[-1]; fc['evidence_class'] = 'modeled forecast (advisory, not a firm order)'
save(fc, 'q4_forecast_site_item.csv')

s = fc[fc.history_supports_model]
out = {'backend': f'scikit-learn {sklearn.__version__} Ridge/HistGradientBoosting + pandas {pd.__version__}; CPU control for cuML/cuDF',
       'series': int(N), 'weeks_history': int(T), 'first_week': weeks[0], 'last_week': weeks[-1],
       'aggregate_drop_weeks_detected': drops, 'note_cycle': 'aggregate history shows a 13-week cycle with a drop in the first week of each cycle; 2026-10-26 is the next such week',
       'holdout': f'targets {weeks[HOLD0]}..{weeks[-1]} (one 13-week cycle); training targets before {weeks[HOLD0]}',
       'backtest': results, 'chosen_h1': models[1], 'chosen_h2': models[2], 'p80_p90_additive_h1': models['q1'],
       'supported_series': int(supported.sum()), 'unsupported_series': int((~supported).sum()),
       'fcst_total_wk_2026_10_26': float(fc.fcst_wk_2026_10_26.sum()), 'fcst_total_wk_2026_11_02': float(fc.fcst_wk_2026_11_02.sum()),
       'last_actual_week_total': float(tot[-1]), 'same_week_last_year_total_2025_10_27': float(tot[weeks.index('2025-10-27')]),
       'base_fcst_check': {'base_total_2026_11_02': float(fc.base_fcst_2026_11_02.sum()),
                           'corr_base_vs_mean_last4': round(float(np.corrcoef(fc.base_fcst_2026_11_02, fc.mean_last4)[0, 1]), 4),
                           'corr_model_h2_vs_mean_last4': round(float(np.corrcoef(fc.fcst_wk_2026_11_02, fc.mean_last4)[0, 1]), 4),
                           'base_min': float(fc.base_fcst_2026_11_02.min()), 'zero_history_series_with_base_ge_20': int(((fc.mean_last4 == 0) & (fc.base_fcst_2026_11_02 >= 20)).sum())}}
write_json(out, 'q4_forecast_summary.json')
print(json.dumps(out, indent=1))
