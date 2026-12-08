# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for week 2026-11-02 (horizon 2 from last observed week 2026-10-19).
Rolling-origin backtest of simple baselines vs a global gradient-boosting model (scikit-learn: CPU control for cuML),
and a plausibility check of the advisory BASE forecast (fcst_weekly). pandas = CPU control for cuDF."""
import json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from common import DATA, OUT, write_json, backend
import sklearn

s = pd.read_csv(DATA / 'csv/sales_hist_wk.csv', dtype={'site_id': 'int32', 'item_id': 'int32', 'qty_sold': 'float32'})
weeks = np.sort(s.wk_start.unique())
assert len(weeks) == 104 and weeks[-1] == '2026-10-19'
s['w'] = np.searchsorted(weeks, s.wk_start)
key = pd.MultiIndex.from_frame(s[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']))
Y = s.pivot(index=['site_id', 'item_id'], columns='w', values='qty_sold').reindex(key)
n_missing = int(Y.isna().sum().sum())
Y = Y.to_numpy(dtype=np.float32)
zero_frac = (Y == 0).mean(1)
H = 2  # origin week index o -> target o+2

def feats(o):
    ly = Y[:, o + H - 52]
    f = {'lag%d' % k: Y[:, o - k + 1] for k in range(1, 9)}
    f.update(ma4=Y[:, o - 3:o + 1].mean(1), ma8=Y[:, o - 7:o + 1].mean(1), ma13=Y[:, o - 12:o + 1].mean(1),
             ly=ly, ly_m1=Y[:, o + H - 53], ly_p1=Y[:, o + H - 51],
             ly_ratio=Y[:, o - 12:o + 1].sum(1) / np.maximum(Y[:, o - 64:o - 51].sum(1), 1),
             zero_frac=(Y[:, :o + 1] == 0).mean(1), woy=np.full(len(Y), (o + H) % 52))
    return pd.DataFrame(f)

def baselines(o):
    F = feats(o)
    t = np.arange(13, dtype=np.float32); X = Y[:, o - 12:o + 1]
    slope = ((t - t.mean()) * (X - X.mean(1, keepdims=True))).sum(1) / ((t - t.mean()) ** 2).sum()
    return {'naive_last': F.lag1.values, 'ma4': F.ma4.values, 'ma13': F.ma13.values, 'seasonal_naive': F.ly.values,
            'seasonal_x_growth': F.ly.values * F.ly_ratio.values,
            'linear_trend13': np.maximum(X.mean(1) + slope * (12 - 6 + H), 0)}

def wape(p, y):
    return float(np.abs(p - y).sum() / y.sum())

rng = np.random.default_rng(0)
train_origins = list(range(64, 88))      # targets weeks 66..89
test_origins = [89, 93, 97, 101]          # targets 91, 95, 99, 103 (never used in training)
Xtr, ytr = [], []
for o in train_origins:
    idx = rng.choice(len(Y), 20000, replace=False)
    Xtr.append(feats(o).iloc[idx]); ytr.append(Y[idx, o + H])
Xtr = pd.concat(Xtr); ytr = np.concatenate(ytr)
gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0).fit(Xtr, ytr)

bt = []
for o in test_origins:
    y = Y[:, o + H]
    preds = baselines(o); preds['hgb_global'] = gbm.predict(feats(o))
    for m, p in preds.items():
        bt.append({'origin_week': weeks[o], 'target_week': weeks[o + H], 'method': m, 'wape': wape(p, y), 'bias_pct': float(100 * (p.sum() - y.sum()) / y.sum())})
bt = pd.DataFrame(bt)
summary = bt.groupby('method')[['wape', 'bias_pct']].mean().sort_values('wape')
best = summary.index[0]

# residual quantiles for an upside (P80) scenario, from the held-out origins of the best method
res_ratio = []
for o in test_origins:
    p = (gbm.predict(feats(o)) if best == 'hgb_global' else baselines(o)[best]); y = Y[:, o + H]
    res_ratio.append(y - p)
res = np.concatenate(res_ratio)
q80 = float(np.quantile(res, 0.8))

# final forecast from origin 103 -> 2026-11-02
o = 103
Ff = feats(o)
point = gbm.predict(Ff) if best == 'hgb_global' else baselines(o)[best]
point = np.maximum(point, 0)
fc = pd.DataFrame(key.to_frame(index=False))
fc['target_week'] = '2026-11-02'; fc['prediction_origin'] = weeks[o]; fc['horizon_wk'] = H
fc['fcst_point'] = np.round(point, 2); fc['fcst_p80'] = np.round(np.maximum(point + q80, 0), 2)
fc['method'] = best; fc['unit'] = 'EA/week'
# history support: intermittent series fall back to 13-week mean, labeled
weak = zero_frac > 0.25
fc.loc[weak, 'fcst_point'] = np.round(Ff.ma13.values[weak], 2)
fc.loc[weak, 'fcst_p80'] = np.round(Ff.ma13.values[weak] + q80, 2)
fc.loc[weak, 'method'] = 'fallback_ma13 (intermittent: >25% zero weeks)'
base = pd.read_csv(DATA / 'csv/fcst_weekly.csv').query("wk_start=='2026-11-02'")[['site_id', 'item_id', 'qty_fcst']]
fc = fc.merge(base.rename(columns={'qty_fcst': 'base_fcst_advisory'}), on=['site_id', 'item_id'], how='left', validate='one_to_one')
assert fc[['site_id', 'item_id']].duplicated().sum() == 0 and np.isfinite(fc.fcst_point).all() and (fc.fcst_point >= 0).all()
fc.to_csv(OUT / 'q4_forecast_2026-11-02.csv', index=False)

# BASE plausibility: correlation with history and its error if it had been used as a forecast of the latest weeks
corr_base_last = float(np.corrcoef(fc.base_fcst_advisory, Y[:, 103])[0, 1])
corr_ours_last = float(np.corrcoef(fc.fcst_point, Y[:, 103])[0, 1])
wape_base_as_proxy = wape(fc.base_fcst_advisory.values, Y[:, 103])
out = {'backend': f'scikit-learn {sklearn.__version__} HistGradientBoostingRegressor, CPU control for cuML; {backend()}',
       'history': {'site_items': len(Y), 'weeks': 104, 'first_week': weeks[0], 'last_week': weeks[-1], 'missing_cells': n_missing,
                   'site_items_intermittent_gt25pct_zero': int(weak.sum())},
       'split': {'train_origins_weeks': [weeks[64], weeks[87]], 'train_rows': int(len(ytr)), 'test_origins': [weeks[o] for o in test_origins], 'horizon_weeks': H,
                 'leakage_guard': 'features use weeks <= origin only; test targets never in training'},
       'backtest': bt.to_dict('records'), 'backtest_mean': summary.reset_index().to_dict('records'), 'selected_method': best,
       'p80_additive_residual': q80,
       'forecast_total_point': float(fc.fcst_point.sum()), 'forecast_total_p80_rowsum': float(fc.fcst_p80.sum()),
       'p80_note': 'row-level P80 sums are descriptive; aggregate coverage not established',
       'base_advisory': {'total': int(fc.base_fcst_advisory.sum()), 'corr_with_last_week_sales': corr_base_last, 'corr_ours_with_last_week': corr_ours_last,
                         'wape_vs_last_observed_week': wape_base_as_proxy, 'min': int(fc.base_fcst_advisory.min()), 'max': int(fc.base_fcst_advisory.max()),
                         'verdict': 'not supported by history (near-zero correlation with site-item sales); not used'},
       'last_week_actual_total': float(Y[:, 103].sum())}
write_json('q4_forecast.json', out)
print(summary); print({k: v for k, v in out.items() if k not in ('backtest', 'backtest_mean')})
