# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast per site-item for the coverage week 2026-10-26..11-01 (h=1 from last observed week 2026-10-19)
and 2026-11-02 (h=2, compared with the advisory BASE forecast). Temporal backtest on held-out weeks; simple baselines vs a
scikit-learn model (CPU control for cuML). Selected method is used only as advisory demand in the allocation."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
import sklearn
from common import *

h = pd.read_csv(DATA / 'csv' / 'sales_hist_wk.csv', engine='pyarrow')
weeks = np.sort(h.wk_start.unique()); W = len(weeks)
wk_idx = {w: i for i, w in enumerate(weeks)}
key = h[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
key['k'] = np.arange(len(key))
h = h.merge(key, on=['site_id', 'item_id'])
Y = np.full((len(key), W), np.nan, dtype=np.float32)
Y[h.k.values, h.wk_start.map(wk_idx).values] = h.qty_sold.values
del h
checks = {'series': int(len(key)), 'weeks': int(W), 'first_week': str(weeks[0]), 'last_week': str(weeks[-1]),
          'missing_cells': int(np.isnan(Y).sum()), 'negative_cells': int((Y < 0).sum()),
          'weeks_contiguous': bool((pd.to_datetime(pd.Series(weeks)).diff().dropna() == pd.Timedelta(days=7)).all())}
Y = np.nan_to_num(Y)

def feats(t):
    """Features known at origin t (last observed column index t)."""
    ma4 = Y[:, t - 3:t + 1].mean(1); ma8 = Y[:, t - 7:t + 1].mean(1)
    slope = (Y[:, t - 3:t + 1].mean(1) - Y[:, t - 7:t - 3].mean(1)) / 4
    return {'l1': Y[:, t], 'l2': Y[:, t - 1], 'l3': Y[:, t - 2], 'l4': Y[:, t - 3], 'ma4': ma4, 'ma8': ma8, 'slope': slope,
            'l52a': Y[:, t - 51], 'l52b': Y[:, t - 52], 'ma4_ly': Y[:, t - 55:t - 51].mean(1)}

def baselines(F, hz):
    s = np.where(F['ma4_ly'] > 0, F['ma4'] / np.maximum(F['ma4_ly'], 1e-6), 1.0)
    ly = F['l52a'] if hz == 1 else Y[:, 0] * 0  # placeholder replaced below
    return {'naive_last': F['l1'], 'ma4': F['ma4'], 'ma4_drift': F['ma4'] + F['slope'] * (1.5 + hz)}

def seasonal(t, hz):
    F = feats(t)
    ratio = np.where(F['ma4_ly'] > 0, F['ma4'] / np.maximum(F['ma4_ly'], 1e-6), 1.0)
    return Y[:, t + hz - 52] * ratio

def X_of(F, hz):
    m = np.maximum(F['ma4'], 1.0)
    cols = [F[c] / m for c in ['l1', 'l2', 'l3', 'l4', 'ma8', 'l52a', 'l52b', 'ma4_ly']] + [F['slope'] / m, np.log1p(F['ma4']), np.full_like(m, hz)]
    return np.column_stack(cols), m

def wape(a, f):
    return float(np.abs(a - f).sum() / a.sum())

# temporal split: training targets <= 2026-08-31; validation targets 2026-09-28..2026-10-19 (last 4 weeks)
T_last = W - 1
val_targets = list(range(W - 4, W))
train_targets = [t for t in range(60, W - 7)]  # need >=55 weeks of lookback; 3-week embargo before validation
rng = np.random.default_rng(0)
Xs, ys = [], []
for tt in train_targets:
    for hz in (1, 2):
        o = tt - hz
        idx = rng.choice(len(key), 6000, replace=False)
        F = {k: v[idx] for k, v in feats(o).items()}
        X, m = X_of(F, hz); Xs.append(X); ys.append(Y[idx, tt] / m)
Xtr, ytr = np.vstack(Xs), np.concatenate(ys)
models = {'ridge': Ridge(alpha=1.0).fit(Xtr, ytr),
          'hgb': HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0).fit(Xtr, ytr)}

rows = []
fam = q('select item_id, family_cd from dim_item')
kf = key.merge(fam, on='item_id').family_cd.values
for hz in (1, 2):
    preds = {n: [] for n in ['naive_last', 'ma4', 'ma4_drift', 'seasonal_yoy', 'ridge', 'hgb']}
    acts = []
    for tt in val_targets:
        o = tt - hz
        F = feats(o)
        for n, v in baselines(F, hz).items():
            preds[n].append(v)
        preds['seasonal_yoy'].append(seasonal(o, hz))
        X, m = X_of(F, hz)
        for n, mdl in models.items():
            preds[n].append(np.maximum(mdl.predict(X) * m, 0))
        acts.append(Y[:, tt])
    a = np.concatenate(acts)
    for n, v in preds.items():
        f = np.concatenate(v)
        fam_w = {fc: round(wape(a[np.tile(kf == fc, len(val_targets))], f[np.tile(kf == fc, len(val_targets))]), 4) for fc in np.unique(kf)}
        rows.append({'horizon': hz, 'method': n, 'wape': round(wape(a, f), 4), 'bias_pct': round(float(100 * (f.sum() - a.sum()) / a.sum()), 3),
                     'worst_family_wape': max(fam_w.values()), 'wape_by_family': fam_w})
bt = pd.DataFrame(rows)
bt.drop(columns='wape_by_family').to_csv(OUT / 'q4_backtest.csv', index=False)
print(bt.drop(columns='wape_by_family'))

# select per horizon: lowest WAPE, must beat ma4 baseline (named baseline) else fall back to ma4
sel = {}
for hz in (1, 2):
    b = bt[bt.horizon == hz].sort_values('wape').iloc[0]
    base = bt[(bt.horizon == hz) & (bt.method == 'ma4')].iloc[0]
    sel[hz] = b.method if b.wape < base.wape else 'ma4'

def predict(method, hz):
    F = feats(T_last)
    if method in models:
        X, m = X_of(F, hz); return np.maximum(models[method].predict(X) * m, 0)
    if method == 'seasonal_yoy':
        return seasonal(T_last, hz)
    return baselines(F, hz)[method]

# conformal-style empirical interval from validation residual ratios of the selected method (row-level, descriptive)
fc = key[['site_id', 'item_id']].copy()
fc['fcst_wk_2026_10_26'] = np.round(predict(sel[1], 1), 2)
fc['fcst_wk_2026_11_02'] = np.round(predict(sel[2], 2), 2)
fc['method_h1'] = sel[1]; fc['method_h2'] = sel[2]
fc['prediction_origin'] = str(weeks[-1]); fc['unit'] = 'EA/week'; fc['evidence_class'] = 'model forecast (advisory)'
base = q("select site_id, item_id, qty_fcst as base_fcst_2026_11_02 from fcst_weekly where wk_start = '2026-11-02' and model_cd = 'BASE'")
fc = fc.merge(base, on=['site_id', 'item_id'], how='left')
assert fc[['site_id', 'item_id']].duplicated().sum() == 0 and np.isfinite(fc.fcst_wk_2026_10_26).all()
fc.to_csv(OUT / 'q4_forecast.csv', index=False)
last = Y[:, -1]
cmp = {'our_h2_total': float(fc.fcst_wk_2026_11_02.sum()), 'base_total': float(fc.base_fcst_2026_11_02.sum()),
       'last_week_actual_total': float(last.sum()),
       'corr_base_vs_last_week_series': float(np.corrcoef(fc.base_fcst_2026_11_02, last)[0, 1]),
       'corr_ours_h2_vs_last_week_series': float(np.corrcoef(fc.fcst_wk_2026_11_02, last)[0, 1]),
       'corr_base_vs_ours_h2': float(np.corrcoef(fc.base_fcst_2026_11_02, fc.fcst_wk_2026_11_02)[0, 1]),
       'base_wape_vs_last_week_actual(proxy, not a backtest)': wape(last, fc.base_fcst_2026_11_02.values),
       'ours_h2_wape_vs_last_week_actual(proxy)': wape(last, fc.fcst_wk_2026_11_02.values)}
res = {'backend': f'numpy {np.__version__} + pandas {pd.__version__}, CPU control for cuDF; scikit-learn {sklearn.__version__} (Ridge, HistGradientBoosting), CPU control for cuML',
       'data_checks': checks, 'split': {'train_target_weeks': [str(weeks[train_targets[0]]), str(weeks[train_targets[-1]])],
                                        'embargo_weeks': [str(weeks[W - 7]), str(weeks[W - 5])],
                                        'validation_target_weeks': [str(weeks[val_targets[0]]), str(weeks[val_targets[-1]])],
                                        'train_rows_sampled': int(len(ytr))},
       'backtest': rows, 'selected': {'h1_week_2026_10_26': sel[1], 'h2_week_2026_11_02': sel[2]},
       'forecast_totals': {'wk_2026_10_26': float(fc.fcst_wk_2026_10_26.sum()), 'wk_2026_11_02': float(fc.fcst_wk_2026_11_02.sum())},
       'base_forecast_comparison': cmp}
write_json('q4_forecast_summary.json', res)
print(json.dumps({k: res[k] for k in ['data_checks', 'split', 'selected', 'forecast_totals', 'base_forecast_comparison']}, indent=1))
