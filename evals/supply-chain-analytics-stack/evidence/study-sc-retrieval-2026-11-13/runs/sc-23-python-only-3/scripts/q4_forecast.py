# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: forecast site x item demand for the need-by week (wk_start 2026-11-02) from sales_hist_wk.
Origin: last complete history week 2026-10-19 (as-of 2026-10-26) -> horizon 2 weeks.
Temporal backtest on held-out weeks with the same horizon; baselines: last week, 4-week mean, seasonal naive.
Candidate model: Ridge regression on lag features (CPU control for cuML). Advisory BASE forecast compared for plausibility only."""
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *

BK = backend('df'); BKM = backend('ml')
t0 = time.time()
h = read('sales_hist_wk', engine='pyarrow')
h['wk_start'] = h.wk_start.astype(str)
weeks = np.sort(h.wk_start.unique())
assert len(weeks) == 104 and weeks[-1] == '2026-10-19'
h['w'] = np.searchsorted(weeks, h.wk_start)
keys = h[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
keys['k'] = np.arange(len(keys))
h = h.merge(keys, on=['site_id', 'item_id'])
Y = np.full((len(keys), len(weeks)), np.nan)
Y[h.k.values, h.w.values] = h.qty_sold.values
complete = ~np.isnan(Y).any(axis=1)
del h
H = 2  # target week index = origin + 2

def feats(o):
    """features known at origin week index o (inclusive)."""
    X = np.column_stack([Y[:, o], Y[:, o - 1], Y[:, o - 2], Y[:, o - 3],
                         Y[:, o - 3:o + 1].mean(1), Y[:, o - 12:o + 1].mean(1),
                         Y[:, o + H - 52], Y[:, o + H - 52 - 1:o + H - 52 + 2].mean(1),  # same week last year (+-1)
                         Y[:, o - 52 - 3:o - 52 + 1].mean(1),                            # level last year at origin
                         Y[:, o + H - 13], Y[:, o + H - 26], Y[:, o - 16:o - 12].mean(1),  # same cycle position 13/26 wks ago, level 13 wks ago
                         np.full(len(Y), (o + H) % 13)])                                  # position in the observed 13-week cycle
    return X
names = ['lag0', 'lag1', 'lag2', 'lag3', 'mean4', 'mean13', 'ly_target', 'ly_target3', 'ly_origin4', 'cyc13_target', 'cyc26_target', 'level13ago', 'cycle_pos']

def baselines(o):
    X = feats(o)
    return {'naive_last': X[:, 0], 'mean4': X[:, 4],
            'seasonal_naive_growth': X[:, 6] * X[:, 4] / np.maximum(X[:, 8], 1),
            'seasonal_naive_13wk': X[:, 9] * X[:, 4] / np.maximum(X[:, 11], 1)}

# temporal split: training origins 56..87 (targets 58..89); held-out targets 90..103 (2026-07-20..2026-10-19, includes a 13-week cycle reset)
train_orig = list(range(56, 88)); test_orig = list(range(88, 102))
rng = np.random.default_rng(0)
samp = rng.choice(len(keys), 60000, replace=False)  # series sample for fitting (keeps CPU control fast)
Xtr = np.vstack([feats(o)[samp] for o in train_orig]); ytr = np.concatenate([Y[samp, o + H] for o in train_orig])
models = {'ridge': Ridge(alpha=1.0), 'hgb': HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0)}
for m in models.values():
    m.fit(Xtr, ytr)

rows = []
for o in test_orig:
    yt = Y[:, o + H]; X = feats(o)
    preds = baselines(o)
    for n, m in models.items():
        preds[n] = m.predict(X)
    for n, p in preds.items():
        e = p - yt
        rows.append(dict(origin_week=weeks[o], target_week=weeks[o + H], cycle_pos=(o + H) % 13, method=n, mae=float(np.abs(e).mean()),
                         wape=float(np.abs(e).sum() / yt.sum()), bias=float(e.sum() / yt.sum())))
bt = pd.DataFrame(rows)
summary = bt.groupby('method').agg(wape=('wape', 'mean'), mae=('mae', 'mean'), bias=('bias', 'mean')).sort_values('wape').reset_index()
best = summary.method.iloc[0]
reset = bt[bt.cycle_pos.isin([0, 1])].groupby('method').wape.mean().sort_values().to_dict()
bt['backend'] = BKM; bt.to_csv(OUT / 'q4_backtest.csv', index=False)
best_baseline = summary[summary.method.isin(['naive_last', 'mean4', 'seasonal_naive_growth', 'seasonal_naive_13wk'])].iloc[0]

# per-series support check on the held-out weeks: model must not be worse than the best baseline for that series' cohort
last = len(weeks) - 1
o_err_m = np.zeros(len(keys)); o_err_b = np.zeros(len(keys))
for o in test_orig:
    yt = Y[:, o + H]; X = feats(o)
    pm = models[best].predict(X) if best in models else baselines(o)[best]
    pb = baselines(o)[best_baseline.method]
    o_err_m += np.abs(pm - yt); o_err_b += np.abs(pb - yt)

# final forecast for wk 2026-11-02 (index last+2 from origin=last); refit on all origins incl. held-out for production
Xall = np.vstack([feats(o)[samp] for o in train_orig + test_orig]); yall = np.concatenate([Y[samp, o + H] for o in train_orig + test_orig])
final = type(models[best])(**models[best].get_params()).fit(Xall, yall) if best in models else None
Xf = feats(last)
fc = final.predict(Xf) if final is not None else baselines(last)[best]
fc = np.clip(fc, 0, None)
out = keys[['site_id', 'item_id']].copy()
out['wk_start'] = '2026-11-02'; out['fcst_model'] = np.round(fc, 2)
out['history_weeks'] = (~np.isnan(Y)).sum(1)
out['supported'] = complete & (out.history_weeks >= 60)
out['heldout_mae_model'] = o_err_m / len(test_orig); out['heldout_mae_baseline'] = o_err_b / len(test_orig)
base = read('fcst_weekly', engine='pyarrow')
base['wk_start'] = base.wk_start.astype(str)
b1 = base[base.wk_start == '2026-11-02'][['site_id', 'item_id', 'qty_fcst']].rename(columns={'qty_fcst': 'fcst_base_advisory'})
out = out.merge(b1, on=['site_id', 'item_id'], how='outer', indicator=True)
coverage = out._merge.value_counts().to_dict(); out = out.drop(columns='_merge')
out['supported'] = out.supported.fillna(False).astype(bool)
out['fcst_used'] = np.where(out.supported, out.fcst_model, out.fcst_base_advisory)
out['fcst_source'] = np.where(out.supported, f'{best} (sales_hist_wk)', 'BASE advisory fallback (no supporting history)')
out['origin'] = '2026-10-19'; out['horizon_weeks'] = H; out['unit'] = 'EA/week'
out['backend'] = BKM
out.to_csv(OUT / 'q4_forecast.csv', index=False)

# plausibility of BASE advisory vs recent actuals (not a backtest: BASE has no history)
both = out.dropna(subset=['fcst_base_advisory', 'fcst_model'])
recent = pd.Series(Y[:, last - 3:last + 1].mean(1), index=pd.MultiIndex.from_frame(keys[['site_id', 'item_id']]))
res = dict(backend=BK, ml_backend=BKM, series=len(keys), complete_series=int(complete.sum()), weeks=[weeks[0], weeks[-1]],
           task=dict(target='qty_sold per site x item for week starting 2026-11-02', origin='2026-10-19', horizon_weeks=H,
                     features=names, train_origins=[weeks[train_orig[0]], weeks[train_orig[-1]]], fit_sample_series=len(samp),
                     heldout_targets=[weeks[test_orig[0] + H], weeks[test_orig[-1] + H]]),
           backtest=summary.to_dict('records'), backtest_cycle_reset_weeks_wape=reset, selected=best, best_baseline=best_baseline.method,
           improvement_vs_best_baseline_wape=float(best_baseline.wape - summary.wape.iloc[0]),
           series_where_model_beats_baseline_heldout=float((o_err_m <= o_err_b).mean()),
           key_coverage_vs_BASE=coverage, supported_series=int(out.supported.sum()),
           totals=dict(model_wk1=float(out.fcst_model.sum()), base_advisory_wk1=float(out.fcst_base_advisory.sum()),
                       last4_mean_actual=float(recent.sum())),
           base_vs_model_wape=float((both.fcst_base_advisory - both.fcst_model).abs().sum() / both.fcst_model.sum()),
           seconds=round(time.time() - t0, 1))
dump(res, 'q4_forecast.json')
print(json.dumps(res, indent=1, default=str))
