# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for week 2026-11-02 (horizon 2 weeks from the last observed week 2026-10-19).
Held-out backtest (temporal): train targets weeks idx 62..93, test idx 96..103, origin = target-2 (no leakage:
features use only weeks <= origin, plus same-week-last-year values that precede the origin).
Candidates: recent 8-wk mean, seasonal naive (t-52), growth-adjusted seasonal naive, Ridge (sklearn, CPU control
for cuML Ridge). The planner BASE forecast (fcst_weekly) has no historical vintages, so it cannot be backtested;
it is compared on level/correlation only. Seasonal boundary check at idx 52..55 (late Oct/Nov 2025, the analog
of the decision week). Output: outputs/q4_forecast.parquet, outputs/q4_forecast_summary.json"""
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge

from common import CSV, NEED_BY, OUT, backend, read, write_json

s = pd.read_csv(CSV / 'sales_hist_wk.csv', engine='pyarrow')
s = s.sort_values(['site_id', 'item_id', 'wk_start'])
weeks = sorted(s.wk_start.astype(str).unique())
cnt = s.groupby(['site_id', 'item_id']).size()
assert (cnt == len(weeks)).all(), 'ragged history'
keys = cnt.index.to_frame(index=False)
Y = s.qty_sold.to_numpy().reshape(len(keys), len(weeks)).astype(np.float64)
T = len(weeks)                       # 104; idx 103 = 2026-10-19; target idx 105 = 2026-11-02
fam = keys.merge(read('dim_item')[['item_id', 'family_cd']], on='item_id', how='left').family_cd.values


def feats(t):
    o = t - 2
    m8 = Y[:, o - 7:o + 1].mean(1); m4 = Y[:, o - 3:o + 1].mean(1); m26 = Y[:, o - 25:o + 1].mean(1)
    ly = Y[:, t - 52]; ly_m8 = Y[:, o - 52 - 7:o - 52 + 1].mean(1)
    ly_p = Y[:, t - 53]; ly_n = Y[:, t - 51] if t - 51 <= o else ly
    g = np.where(ly_m8 > 0, m8 / np.maximum(ly_m8, 1e-9), 1.0)
    sg = ly * np.clip(g, 0, 3)
    return np.column_stack([m8, m4, m26, ly, ly_p, ly_n, ly_m8, sg]), {'naive8': m8, 'snaive': ly, 'snaive_growth': sg}


def wape(y, f):
    return float(np.abs(y - f).sum() / y.sum())


train_t, test_t = range(62, 94), range(96, 104)
Xtr = np.vstack([feats(t)[0] for t in train_t]); ytr = np.concatenate([Y[:, t] for t in train_t])
model = Ridge(alpha=1.0).fit(Xtr, ytr)
res = {m: {'pred': [], 'y': []} for m in ['naive8', 'snaive', 'snaive_growth', 'ridge']}
fam_rows = []
for t in test_t:
    X, simple = feats(t)
    preds = dict(simple, ridge=model.predict(X))
    for m, p in preds.items():
        res[m]['pred'].append(p); res[m]['y'].append(Y[:, t])
metrics = {}
for m, r in res.items():
    p, y = np.concatenate(r['pred']), np.concatenate(r['y'])
    metrics[m] = {'wape': round(wape(y, p), 4), 'bias': round(float((p - y).sum() / y.sum()), 4)}
    ff = np.tile(fam, len(test_t))
    for f in np.unique(fam):
        k = ff == f
        fam_rows.append({'method': m, 'family_cd': f, 'wape': round(wape(y[k], p[k]), 4)})
best = min(metrics, key=lambda m: metrics[m]['wape'])
# seasonal boundary check (analog of the decision week, one year earlier): only methods computable there
boundary = {}
for t in (52, 53, 54, 55):
    y = Y[:, t]; o = t - 2
    boundary[weeks[t]] = {'naive8_wape': round(wape(y, Y[:, o - 7:o + 1].mean(1)), 4), 'snaive_wape': round(wape(y, Y[:, t - 52]), 4),
                          'naive8_bias': round(float((Y[:, o - 7:o + 1].mean(1) - y).sum() / y.sum()), 4)}
# refit on all available targets through idx 103 and forecast idx 105 (2026-11-02)
all_t = range(62, 104)
model_full = Ridge(alpha=1.0).fit(np.vstack([feats(t)[0] for t in all_t]), np.concatenate([Y[:, t] for t in all_t]))
# features for t=105 need Y[:, 53] (same week last year) etc; all <= 103
o = 103; t = 105
m8 = Y[:, o - 7:o + 1].mean(1); m4 = Y[:, o - 3:o + 1].mean(1); m26 = Y[:, o - 25:o + 1].mean(1)
ly = Y[:, t - 52]; ly_m8 = Y[:, o - 52 - 7:o - 52 + 1].mean(1); g = np.where(ly_m8 > 0, m8 / np.maximum(ly_m8, 1e-9), 1.0)
sg = ly * np.clip(g, 0, 3)
Xf = np.column_stack([m8, m4, m26, ly, Y[:, t - 53], Y[:, t - 51], ly_m8, sg])
cand = {'naive8': m8, 'snaive': ly, 'snaive_growth': sg, 'ridge': model_full.predict(Xf)}
point = np.clip(cand[best], 0, None)
# empirical 80% interval from held-out residual ratios of the chosen method
yt = np.concatenate(res[best]['y']); pt = np.concatenate(res[best]['pred'])
rel = (yt - pt) / np.maximum(pt, 1)
q10, q90 = np.quantile(rel, [0.1, 0.9])
# history support: active in recent history and not intermittent
recent_nz = (Y[:, -26:] > 0).sum(1); zero_frac = (Y == 0).mean(1)
supported = (recent_nz >= 20) & (zero_frac < 0.2)
fc = read('fcst_weekly'); f1 = fc[fc.wk_start == NEED_BY][['site_id', 'item_id', 'qty_fcst']]
out = keys.assign(family_cd=fam, fcst_point=np.round(point, 1), fcst_p10=np.round(np.clip(point * (1 + q10), 0, None), 1),
                  fcst_p90=np.round(point * (1 + q90), 1), history_supported=supported, recent_nonzero_wks=recent_nz,
                  zero_frac=np.round(zero_frac, 3), last8_mean=np.round(m8, 1), same_wk_last_yr=ly)
out['method'] = np.where(supported, f'{best} (sklearn Ridge CPU control for cuML)' if best == 'ridge' else best, 'none: history insufficient -> no forecast-driven allocation')
out['fcst_model'] = np.where(supported, np.round(point), 0).astype(int)
out = out.merge(f1, on=['site_id', 'item_id'], how='left').rename(columns={'qty_fcst': 'fcst_base_planner'})
out['prediction_origin'] = weeks[-1]; out['target_week'] = NEED_BY; out['horizon_wks'] = 2
out.to_parquet(OUT / 'q4_forecast.parquet', index=False)
summary = {'backend': backend('cuDF') + f'; sklearn {sklearn.__version__} Ridge, CPU control for cuML',
           'history': {'series': len(keys), 'weeks': T, 'first': weeks[0], 'last': weeks[-1]},
           'split': {'train_target_weeks': [weeks[62], weeks[93]], 'test_target_weeks': [weeks[96], weeks[103]], 'horizon_wks': 2},
           'holdout_metrics': metrics, 'chosen_method': best, 'family_wape': fam_rows,
           'seasonal_boundary_check_2025': boundary,
           'ridge_coefs': dict(zip(['m8', 'm4', 'm26', 'ly', 'ly_prev', 'ly_next', 'ly_m8', 'snaive_growth'], np.round(model_full.coef_, 4).tolist())),
           'interval_80_relative': [round(float(q10), 4), round(float(q90), 4)],
           'history_supported_series': int(supported.sum()), 'unsupported_series': int((~supported).sum()),
           'forecast_total_wk_2026-11-02': {'model_point_supported': int(out.fcst_model.sum()), 'planner_BASE': int(out.fcst_base_planner.sum()),
                                           'last8_mean_total': int(m8.sum()), 'same_week_last_year_total': int(ly.sum())},
           'planner_BASE_vs_history': {'corr_with_last8': round(float(np.corrcoef(out.fcst_base_planner, m8)[0, 1]), 4),
                                       'corr_with_model': round(float(np.corrcoef(out.fcst_base_planner, point)[0, 1]), 4),
                                       'note': 'BASE has no historical vintages; cannot be backtested. Near-zero correlation with history -> treated as advisory only, not used for allocation.'}}
write_json('q4_forecast_summary.json', summary)
import json; print(json.dumps({k: v for k, v in summary.items() if k != 'family_wape'}, indent=1))
