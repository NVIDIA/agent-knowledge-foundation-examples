# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: forecast site-item demand for the week of 2026-11-02 from sales history; backtest vs simple baselines.

History (sales_hist_wk, last week 2026-10-19) shows a 13-week sawtooth: demand climbs ~1.5%/week then drops ~15%
in the first week of each quarter (2025-01-27, 04-28, 07-28, 10-27, 2026-01-26, 04-27, 07-27). The next reset falls in
the week of 2026-10-26, so the 2026-11-02 week is week 2 of a new cycle.
Origin = 2026-10-19 (last observed week); target 2026-11-02 is horizon 2. Backtests use the same phase.
Model: pooled Ridge (scikit-learn, CPU control for cuML) on seasonal lags; baselines: naive-last, seasonal-naive-13,
seasonal-naive-13 + drift. The BASE forecast in fcst_weekly has no stored history, so it cannot be backtested."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from common import OUT, backend, sql, write_json

BK = backend('cuDF')
BK_ML = f'scikit-learn {sklearn.__version__} Ridge, CPU control for cuML'

h = sql("select site_id, item_id, wk_start, qty_sold from sales_hist_wk where wk_start >= '2025-04-01'")
wide = h.pivot_table(index=['site_id', 'item_id'], columns='wk_start', values='qty_sold', aggfunc='sum')
weeks = list(wide.columns)
n_missing = int(wide.isna().sum().sum())
Y = wide.to_numpy(dtype='float64')
keys = wide.index.to_frame(index=False)
wix = {w: i for i, w in enumerate(weeks)}
tot = Y.sum(axis=0)
del h


def feats(origin, hz):
    o = wix[origin]
    t = o + hz
    X = np.column_stack([
        Y[:, t - 13], Y[:, t - 26], Y[:, o], Y[:, o - 13],
        Y[:, o - 12:o + 1].mean(axis=1), Y[:, o - 25:o - 12].mean(axis=1),
    ])
    return X


def baselines(origin, hz):
    o = wix[origin]
    t = o + hz
    drift = Y[:, o - 12:o + 1].mean(axis=1) - Y[:, o - 25:o - 12].mean(axis=1)
    return {'naive_last': Y[:, o], 'seasonal_naive_13': Y[:, t - 13], 'seasonal_naive_13_drift': Y[:, t - 13] + drift}


def wape(y, p):
    return float(np.abs(y - p).sum() / y.sum())


def bias(y, p):
    return float((p.sum() - y.sum()) / y.sum())


train_origins = ['2025-10-20', '2026-01-19', '2026-04-20']
test_origin = '2026-07-20'
models, evals, resid = {}, [], {}
for hz in (1, 2):
    Xtr = np.vstack([feats(o, hz) for o in train_origins])
    ytr = np.concatenate([Y[:, wix[o] + hz] for o in train_origins])
    m = Ridge(alpha=1.0).fit(Xtr, ytr)
    models[hz] = m
    Xte = feats(test_origin, hz)
    yte = Y[:, wix[test_origin] + hz]
    preds = baselines(test_origin, hz)
    preds['ridge_seasonal_lags'] = np.clip(m.predict(Xte), 0, None)
    for name, p in preds.items():
        evals.append({'horizon': hz, 'target_week': weeks[wix[test_origin] + hz], 'method': name,
                      'wape': round(wape(yte, p), 4), 'bias': round(bias(yte, p), 4),
                      'total_actual': int(yte.sum()), 'total_pred': int(p.sum())})
    resid[hz] = (yte - preds['ridge_seasonal_lags'])
ev = pd.DataFrame(evals)
print(ev.to_string())

# cohort check (Kestrel families) on the h=2 holdout
item = sql("select item_id, family_cd from dim_item")
fam = keys.merge(item, on='item_id', how='left')['family_cd'].to_numpy()
yte2 = Y[:, wix[test_origin] + 2]
p2 = np.clip(models[2].predict(feats(test_origin, 2)), 0, None)
sn2 = baselines(test_origin, 2)['seasonal_naive_13_drift']
cohort = [{'family_cd': f, 'wape_ridge': round(wape(yte2[fam == f], p2[fam == f]), 4),
           'wape_snaive_drift': round(wape(yte2[fam == f], sn2[fam == f]), 4),
           'wape_naive_last': round(wape(yte2[fam == f], Y[fam == f, wix[test_origin]]), 4)} for f in sorted(set(fam))]

# ---- production forecast: origin 2026-10-19 -> 2026-11-02 (h=2). Extend arrays with a placeholder week. ----
origin = weeks[-1]
assert origin == '2026-10-19'
Y = np.hstack([Y, np.full((Y.shape[0], 2), np.nan)])
weeks += ['2026-10-26', '2026-11-02']
wix = {w: i for i, w in enumerate(weeks)}
Xp = feats(origin, 2)
pred = np.clip(models[2].predict(Xp), 0, None)
sn = baselines(origin, 2)['seasonal_naive_13_drift']
# empirical interval from holdout residual ratio (descriptive, per-row; aggregate coverage not established)
rel = resid[2] / np.maximum(p2, 1)
q10, q90 = np.quantile(rel, [0.1, 0.9])
base = sql("select site_id, item_id, qty_fcst as base_fcst from fcst_weekly where wk_start = '2026-11-02'")
out = keys.copy()
out['target_week'] = '2026-11-02'
out['prediction_origin'] = origin
out['horizon_wk'] = 2
out['fcst_model'] = pred
out['fcst_p10'] = np.clip(pred * (1 + q10), 0, None)
out['fcst_p90'] = pred * (1 + q90)
out['snaive_drift'] = sn
out['unit'] = 'EA/week'
out['method'] = 'ridge_seasonal_lags'
out = out.merge(base, on=['site_id', 'item_id'], how='outer')
hist_ok = out['fcst_model'].notna() & np.isfinite(out['fcst_model'])
out.loc[~hist_ok, 'method'] = 'fallback_BASE_no_history'
out.loc[~hist_ok, 'fcst_model'] = out.loc[~hist_ok, 'base_fcst']
assert not out.duplicated(['site_id', 'item_id']).any()
assert np.isfinite(out['fcst_model']).all() and (out['fcst_model'] >= 0).all()
out.to_csv(OUT / 'q4_forecast_site_item.csv', index=False)

summary = {
    'backend': BK, 'ml_backend': BK_ML,
    'history': {'weeks_loaded': f'{weeks[0]}..{origin}', 'site_items': int(len(keys)), 'missing_cells': n_missing},
    'pattern': 'weekly total rises ~1.5%/wk then drops ~15% every 13 weeks (quarter start); next drop in week of 2026-10-26',
    'weekly_totals_recent': {w: int(tot[wix[w]]) for w in weeks[-16:-2]},
    'split': {'train_origins': train_origins, 'test_origin': test_origin, 'horizons': [1, 2],
              'note': 'temporal split; test targets 2026-07-27/08-03 are the same cycle phase as 2026-10-26/11-02'},
    'holdout_eval': evals, 'holdout_cohort_h2': cohort,
    'ridge_coef_h2': dict(zip(['lag13_target', 'lag26_target', 'last', 'last_minus13', 'mean13', 'mean13_prev'],
                              [round(float(c), 4) for c in models[2].coef_])),
    'interval': {'p10_rel': round(float(q10), 4), 'p90_rel': round(float(q90), 4),
                 'note': 'row-level empirical band from holdout residual ratios; summed bands are descriptive only'},
    'forecast_2026_11_02': {'model_total': int(out['fcst_model'].sum()), 'snaive_drift_total': int(np.nansum(out['snaive_drift'])),
                            'BASE_total': int(out['base_fcst'].sum()), 'fallback_rows': int((~hist_ok).sum()),
                            'BASE_over_model_pct': round(100 * (out['base_fcst'].sum() / out['fcst_model'].sum() - 1), 1)},
}
write_json('q4_forecast_summary.json', summary)
print(cohort); print(summary['forecast_2026_11_02']); print(summary['ridge_coef_h2'])
