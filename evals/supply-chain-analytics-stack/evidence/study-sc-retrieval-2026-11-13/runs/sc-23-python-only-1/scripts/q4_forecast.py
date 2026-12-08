# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for the as-of -> need-by week (wk 2026-10-26, h=1) and the following week (2026-11-02, h=2).
Global explicit-feature models (scikit-learn as CPU control for cuML) vs naive baselines, time-based holdout.
The advisory fcst_weekly BASE (starts 2026-11-02) is compared, not used as truth."""
import json, time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from common import sql, OUT, backend, write_json

t0 = time.time()
h = sql('select site_id, item_id, wk_start, qty_sold from sales_hist_wk')
weeks = np.array(sorted(h.wk_start.unique())); W = len(weeks)
keys = h[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
assert len(h) == len(keys) * W, 'history is not dense'
kidx = pd.Series(np.arange(len(keys)), index=pd.MultiIndex.from_frame(keys))
r = kidx.loc[pd.MultiIndex.from_frame(h[['site_id', 'item_id']])].to_numpy()
c = np.searchsorted(weeks, h.wk_start.to_numpy())
Y = np.zeros((len(keys), W), dtype=np.float32); Y[r, c] = h.qty_sold.to_numpy()
del h
load_s = time.time() - t0
weekdates = pd.to_datetime(weeks)
assert (np.diff(weekdates).astype('timedelta64[D]').astype(int) == 7).all()
T_LAST = W - 1                                  # 2026-10-19
tot = Y.sum(0)
drops = [str(weeks[i])[:10] for i in range(1, W) if tot[i] < 0.9 * tot[i - 1]]
CYCLE = 13

def feats(Y, T, hz):
    t = T + hz
    X = np.column_stack([Y[:, T - k] for k in range(8)] +
                        [Y[:, T - 3:T + 1].mean(1), Y[:, T - 12:T + 1].mean(1),
                         Y[:, t - 13], Y[:, t - 14], Y[:, t - 26], Y[:, t - 27], Y[:, t - 52],
                         Y[:, T - 3:T + 1].mean(1) - Y[:, T - 16:T - 12].mean(1),
                         np.full(len(Y), hz), np.full(len(Y), t % CYCLE), np.full(len(Y), float(t % CYCLE == 0))])
    return X

def baselines(Y, T, hz):
    t = T + hz
    drift = Y[:, T - 3:T + 1].mean(1) - Y[:, T - 16:T - 12].mean(1)
    return {'naive_last': Y[:, T], 'mean_4wk': Y[:, T - 3:T + 1].mean(1), 'seasonal_naive_13': Y[:, t - 13],
            'seasonal_13_plus_drift': np.maximum(Y[:, t - 13] + drift, 0)}

wape = lambda y, p: float(np.abs(y - p).sum() / y.sum())
bias = lambda y, p: float((p - y).sum() / y.sum())
rng = np.random.default_rng(7)
# ---- frozen time split: train targets in weeks 60..88, holdout targets 91..103 (2-week embargo) ----
Xtr, ytr = [], []
for t in range(60, 89):
    for hz in (1, 2):
        s = rng.choice(len(Y), 12000, replace=False)
        Xtr.append(feats(Y[s], t - hz, hz)); ytr.append(Y[s, t])
Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
models = {'ridge': Ridge(alpha=1.0), 'random_forest': RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=0)}
for m in models.values(): m.fit(Xtr, ytr)
hold = rng.choice(len(Y), 40000, replace=False)
rows = []
for t in range(91, W):
    for hz in (1, 2):
        T = t - hz; y = Y[hold, t]
        preds = baselines(Y[hold], T, hz)
        X = feats(Y[hold], T, hz)
        for k, m in models.items(): preds[k] = np.maximum(m.predict(X), 0)
        for k, p in preds.items():
            rows.append(dict(target_week=str(weeks[t])[:10], h=hz, cycle_start=(t % CYCLE == 0), method=k, wape=wape(y, p), bias=bias(y, p)))
bt = pd.DataFrame(rows)
bt.to_csv(OUT / 'q4_backtest.csv', index=False)
summ = bt.groupby(['method', 'h']).agg(wape=('wape', 'mean'), bias=('bias', 'mean')).reset_index()
summ_cs = bt[bt.cycle_start].groupby(['method', 'h']).agg(wape=('wape', 'mean'), bias=('bias', 'mean')).reset_index()
best = summ[summ.h == 1].sort_values('wape').iloc[0].method
best2 = summ[summ.h == 2].sort_values('wape').iloc[0].method

# ---- refit chosen model on all targets <= 103 and forecast weeks 104 (2026-10-26) and 105 (2026-11-02) ----
Xf, yf = [], []
for t in range(60, W):
    for hz in (1, 2):
        s = rng.choice(len(Y), 12000, replace=False)
        Xf.append(feats(Y[s], t - hz, hz)); yf.append(Y[s, t])
final = {k: type(m)(**m.get_params()).fit(np.vstack(Xf), np.concatenate(yf)) for k, m in models.items() if k in (best, best2)}
def predict(method, hz):
    if method in final: return np.maximum(final[method].predict(feats(Y, T_LAST, hz)), 0)
    return baselines(Y, T_LAST, hz)[method]
p1, p2 = predict(best, 1), predict(best2, 2)
# history support: nonzero in >= 11 of the last 13 weeks; otherwise intermittent/declining -> labeled fallback (last-4wk mean)
nz13 = (Y[:, -13:] > 0).sum(1)
supported = nz13 >= 11
fb = Y[:, -4:].mean(1)
fc = keys.copy()
fc['wk1_week'] = '2026-10-26'; fc['wk2_week'] = '2026-11-02'
fc['fcst_wk1'] = np.where(supported, p1, fb).round(1); fc['fcst_wk2'] = np.where(supported, p2, fb).round(1)
fc['method_wk1'] = np.where(supported, best, 'fallback_mean_4wk (history does not support model)')
fc['method_wk2'] = np.where(supported, best2, 'fallback_mean_4wk (history does not support model)')
fc['history_supported'] = supported; fc['nonzero_weeks_last13'] = nz13
fc['prediction_origin'] = str(weeks[T_LAST])[:10]; fc['unit'] = 'EA/week'; fc['evidence_class'] = 'modeled forecast (advisory)'
base = sql("select site_id, item_id, qty_fcst base_fcst_1102 from fcst_weekly where wk_start='2026-11-02' and model_cd='BASE'")
fc = fc.merge(base, on=['site_id', 'item_id'], how='left')
assert fc.base_fcst_1102.notna().all() and len(fc) == len(keys) and np.isfinite(fc.fcst_wk1).all()
fc.to_parquet(OUT / 'q4_forecast_site_item.parquet', index=False)
item = sql('select item_id, family_cd from dim_item')
fam = fc.merge(item, on='item_id').groupby('family_cd').agg(last_actual_wk=('item_id', 'size'), fcst_wk1=('fcst_wk1', 'sum'), fcst_wk2=('fcst_wk2', 'sum'), base_1102=('base_fcst_1102', 'sum')).reset_index().drop(columns='last_actual_wk')
cmp_ = dict(total_last_actual_2026_10_19=float(Y[:, -1].sum()), total_same_cycle_week_last_year_2025_10_27=float(tot[52]),
            our_wk1_2026_10_26=float(fc.fcst_wk1.sum()), our_wk2_2026_11_02=float(fc.fcst_wk2.sum()), base_2026_11_02=float(fc.base_fcst_1102.sum()),
            base_vs_ours_wk2_pct=round(100 * (fc.base_fcst_1102.sum() / fc.fcst_wk2.sum() - 1), 1),
            wape_base_vs_ours_wk2=round(wape(fc.fcst_wk2.to_numpy(), fc.base_fcst_1102.to_numpy()), 3),
            unsupported_series=int((~supported).sum()), unsupported_base_1102=float(fc.loc[~supported, 'base_fcst_1102'].sum()),
            unsupported_our_wk2=float(fc.loc[~supported, 'fcst_wk2'].sum()),
            unsupported_last4_actual=float(Y[~supported, -4:].sum(1).mean() if (~supported).any() else 0))
out = dict(backend=backend('cuDF') + '; ' + backend('cuML'), load_seconds=round(load_s, 1), series=len(keys), weeks=[str(weeks[0])[:10], str(weeks[-1])[:10]],
           aggregate_drop_weeks=drops, cycle_weeks=CYCLE, split=dict(train_targets='weeks 60-88 (2025-12-22..2026-07-06), 12k series/origin', embargo='weeks 89-90',
           holdout_targets='weeks 91-103 (2026-07-27..2026-10-19), 40k series, includes cycle-start week 2026-07-27'),
           backtest_mean_by_method=summ.round(4).to_dict('records'), backtest_cycle_start_week=summ_cs.round(4).to_dict('records'),
           chosen=dict(h1=best, h2=best2), comparison=cmp_, by_family=fam.round(0).to_dict('records'),
           horizon_contract='wk1 = 2026-10-26 (as-of to need-by); wk2 = 2026-11-02 (after need-by; pre-positioning only)')
write_json('q4_forecast_summary.json', out)
print(json.dumps(out, indent=1, default=str))
