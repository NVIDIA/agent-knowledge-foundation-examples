# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: what might demand be? Site-item weekly forecasts from sales_hist_wk (2024-10-28 .. 2026-10-19, 104 weeks, 300,074 site-items).

Origin = last observed week 2026-10-19 (context cutoff: sales known through week starting 2026-10-19).
Targets: week 2026-10-26 (h=1, consumes stock before arrivals) and week 2026-11-02 (h=2, the week the arrivals serve;
the only week overlapping fcst_weekly BASE, which is advisory and has no past vintages to backtest).
Model: Ridge on lag features (sklearn, CPU control for cuML Ridge). Baselines: naive last week, seasonal naive 13 and
52, trailing 13-week mean, HistGradientBoosting (comparator). Temporal split: train targets at the same 13-week phase
(t = 52/65/78 for h=1; 53/66/79 for h=2), validate on the most recent analog (t=91 / 92), then refit incl. validation.
'History supports' = >= 26 non-zero weeks in the last 52 and >0 sales in the last 13 weeks; otherwise no model forecast
(fallback: 0 advisory demand, firm orders still apply) and the row is flagged.
"""
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from common import OUT, backend, sql, write_json

BK = {'dataframe': backend('cuDF'), 'ml': f'scikit-learn {sklearn.__version__}, CPU control for cuML'}
s = sql('select site_id, item_id, wk_start, qty_sold from sales_hist_wk').sort_values(['site_id', 'item_id', 'wk_start'], kind='stable')
weeks = np.sort(s.wk_start.unique())
assert len(s) == s[['site_id', 'item_id']].drop_duplicates().shape[0] * len(weeks), 'ragged history'
Y = s.qty_sold.to_numpy().reshape(-1, len(weeks)).astype(float)
keys = s[['site_id', 'item_id']].iloc[::len(weeks)].reset_index(drop=True)
T = len(weeks)  # 104; index 104 = 2026-10-26, 105 = 2026-11-02
del s
agg = pd.DataFrame({'wk_start': weeks, 'units': Y.sum(0).astype(int)})
agg.to_csv(OUT / 'q4_sales_weekly_total.csv', index=False)


def col(t):
    return Y[:, t] if t < T else None


def feats(t, h):
    o = t - h
    return np.column_stack([Y[:, t - 13], Y[:, t - 26], Y[:, t - 39], Y[:, t - 52], Y[:, o], Y[:, o - 3:o + 1].mean(1), Y[:, o - 12:o + 1].mean(1)])


FEATS = ['lag_t-13', 'lag_t-26', 'lag_t-39', 'lag_t-52', 'last_obs', 'mean_last4', 'mean_last13']
wape = lambda p, a: float(np.abs(p - a).sum() / a.sum())
bias = lambda p, a: float(p.sum() / a.sum() - 1)
rng = np.random.default_rng(0)
results, preds = {}, {}
for h, train_t, val_t, target in [(1, [52, 65, 78], 91, 104), (2, [53, 66, 79], 92, 105)]:
    X = np.vstack([feats(t, h) for t in train_t]); y = np.concatenate([Y[:, t] for t in train_t])
    Xv, yv = feats(val_t, h), Y[:, val_t]
    ridge = Ridge(alpha=1.0).fit(X, y)
    sub = rng.choice(len(y), 200_000, replace=False)
    hgb = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X[sub], y[sub])
    o = val_t - h
    cand = {'ridge': ridge.predict(Xv), 'hist_gbm_comparator': hgb.predict(Xv), 'naive_last': Y[:, o], 'seasonal_naive_13': Y[:, val_t - 13],
            'seasonal_naive_52': Y[:, val_t - 52], 'mean_last13': Y[:, o - 12:o + 1].mean(1),
            'drift_trend (BASE-like extrapolation)': Y[:, o] + h * (Y[:, o] - Y[:, o - 4]) / 4}
    resid = yv - cand['ridge']
    results[f'h{h}'] = {'train_targets': [weeks[t] for t in train_t], 'validation_target': weeks[val_t], 'origin_for_validation': weeks[o],
                        'wape': {k: round(wape(v, yv), 4) for k, v in cand.items()}, 'bias': {k: round(bias(v, yv), 4) for k, v in cand.items()},
                        'ridge_coef': dict(zip(FEATS, ridge.coef_.round(4).tolist())), 'ridge_intercept': round(float(ridge.intercept_), 4)}
    # refit on train + validation, predict target from origin 2026-10-19
    X2 = np.vstack([X, Xv]); y2 = np.concatenate([y, yv])
    final = Ridge(alpha=1.0).fit(X2, y2)
    Xt = np.column_stack([Y[:, target - 13], Y[:, target - 26], Y[:, target - 39], Y[:, target - 52], Y[:, T - 1],
                          Y[:, T - 4:T].mean(1), Y[:, T - 13:T].mean(1)])
    p = np.clip(final.predict(Xt), 0, None)
    q10, q90 = np.quantile(resid, [0.1, 0.9])
    preds[h] = (p, np.clip(p + q10, 0, None), np.clip(p + q90, 0, None), q10, q90)
    results[f'h{h}']['interval_from_validation_residuals'] = {'q10': round(float(q10), 3), 'q90': round(float(q90), 3),
                                                              'empirical_coverage_val': round(float(((resid >= q10) & (resid <= q90)).mean()), 4)}

nz52 = (Y[:, T - 52:] > 0).sum(1)
supported = (nz52 >= 26) & (Y[:, T - 13:].sum(1) > 0)
fc = keys.copy()
fc['origin_wk'] = weeks[-1]
fc['history_weeks'] = T
fc['nonzero_weeks_last52'] = nz52
fc['supported'] = supported
for h, wk in [(1, '2026-10-26'), (2, '2026-11-02')]:
    p, lo, hi, _, _ = preds[h]
    fc[f'fc_{wk}'] = np.where(supported, p, 0.0)
    fc[f'fc_{wk}_p10'] = np.where(supported, lo, 0.0)
    fc[f'fc_{wk}_p90'] = np.where(supported, hi, 0.0)
fc['model'] = np.where(supported, 'ridge_lag13x4_v1', 'fallback_none:insufficient_history')
fc['unit'] = 'EA/week'
base = sql("select site_id, item_id, qty_fcst as base_2026_11_02 from fcst_weekly where wk_start='2026-11-02' and model_cd='BASE'")
fc = fc.merge(base, on=['site_id', 'item_id'], how='left', validate='one_to_one')
assert fc[['site_id', 'item_id']].duplicated().sum() == 0 and np.isfinite(fc['fc_2026-11-02']).all()
fc.to_parquet(OUT / 'q4_forecast.parquet', index=False)

fam = sql('select item_id, family_cd from dim_item')
f2 = fc.merge(fam, on='item_id')
cmp_fam = f2.groupby('family_cd').agg(ridge_2026_10_26=('fc_2026-10-26', 'sum'), ridge_2026_11_02=('fc_2026-11-02', 'sum'), base_2026_11_02=('base_2026_11_02', 'sum')).round(0).reset_index()
out = {'backend': BK, 'origin': weeks[-1], 'history': [weeks[0], weeks[-1]], 'site_items': int(len(fc)),
       'aggregate_pattern': 'total weekly sales rise ~1.6%/wk within 13-week cycles and reset at cycle start (2025-01-27, 2025-04-28, ..., 2026-07-27); 2026-10-26 starts a new cycle',
       'last_weeks_actual': agg.tail(6).to_dict('records'), 'same_phase_last_cycles': agg.iloc[[52, 53, 65, 66, 78, 79, 91, 92]].to_dict('records'),
       'backtest': results, 'supported_site_items': int(supported.sum()), 'unsupported_site_items': int((~supported).sum()),
       'totals': {'ridge_2026_10_26': round(float(fc['fc_2026-10-26'].sum())), 'ridge_2026_11_02': round(float(fc['fc_2026-11-02'].sum())),
                  'ridge_2026_11_02_p10_p90': [round(float(fc['fc_2026-11-02_p10'].sum())), round(float(fc['fc_2026-11-02_p90'].sum()))],
                  'base_2026_11_02': int(fc.base_2026_11_02.sum()), 'base_rows_missing': int(fc.base_2026_11_02.isna().sum())},
       'by_family': cmp_fam.to_dict('records'),
       'evidence_class': 'model estimate (advisory); not firm demand', 'file': 'outputs/q4_forecast.parquet'}
out['totals']['base_over_ridge_2026_11_02'] = round(out['totals']['base_2026_11_02'] / out['totals']['ridge_2026_11_02'] - 1, 4)
write_json('q4_forecast.json', out)
print(out['backtest'], out['totals'])
