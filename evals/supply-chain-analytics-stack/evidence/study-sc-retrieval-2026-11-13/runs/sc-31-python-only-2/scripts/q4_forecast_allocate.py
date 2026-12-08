# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4: forecast demand for the week of 2026-11-02 where sales history supports it, then propose an allocation of the
units that will actually arrive (KCL-2026-118 + R1, receipts by 2026-11-01).

Forecast: backtested candidates (naive, moving averages, seasonal naive, 13-wk trend, Ridge on lags) at the real
horizon (last actual week 2026-10-19 -> target week 2026-11-02 = 2 weeks ahead).  scikit-learn Ridge is the CPU
control for cuML.  Allocation: priority waterfill (core.proposed_rule); tier totals verified by an LP solved with
SciPy HiGHS (CPU control for cuOpt); LP arrays saved for cuOpt."""
import sqlite3
import time

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import sklearn
from scipy.optimize import linprog
from sklearn.linear_model import Ridge

from common import DATA, OUT, backend, write_json
from core import KEY, TIERS, base_frame, evaluate, proposed_rule, supply_frame

t0 = time.time()
df = base_frame()
sup = supply_frame('base')
elig = df.merge(sup[['hub_id', 'item_id']], on=['hub_id', 'item_id'])[KEY]

# ---------- load weekly sales history for eligible site x items ----------
with sqlite3.connect(DATA / 'warehouse.sqlite') as c:
    c.execute('create temp table tmp_elig (site_id integer, item_id integer)')   # temp schema only; source DB stays read-only
    c.executemany('insert into tmp_elig values (?, ?)', elig[KEY].astype(int).itertuples(index=False, name=None))
    hist = pd.read_sql('select h.site_id, h.item_id, h.wk_start, h.qty_sold from sales_hist_wk h '
                       'join tmp_elig e on e.site_id = h.site_id and e.item_id = h.item_id', c)
    c.execute('drop table tmp_elig')
weeks = sorted(hist.wk_start.unique())
W = len(weeks)
pairs = hist[KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True)
pairs['pid'] = np.arange(len(pairs))
hist = hist.merge(pairs, on=KEY)
Y = np.full((len(pairs), W), np.nan)
Y[hist.pid.values, hist.wk_start.map({w: i for i, w in enumerate(weeks)}).values] = hist.qty_sold.values
n_obs = (~np.isnan(Y)).sum(1)
Y = np.nan_to_num(Y)
print('history', Y.shape, 'pairs', len(pairs), 'weeks', weeks[0], weeks[-1], round(time.time() - t0, 1), 's')

H = 2  # target week index = origin index + H (origin = last observed week)


def feats(o, t):
    """Point-in-time features known at origin column o for target column t (= o + H)."""
    win = lambda k: Y[:, o - k + 1:o + 1]
    return {'naive': Y[:, o], 'ma4': win(4).mean(1), 'ma8': win(8).mean(1), 'ma13': win(13).mean(1),
            'snaive': Y[:, t - 52] if t - 52 >= 0 else win(4).mean(1),
            'trend13': np.clip(win(13).mean(1) + np.polyfit(np.arange(13), win(13).T, 1)[0] * (6 + H), 0, None)}


def X_of(f):
    return np.column_stack([f['naive'], f['ma4'], f['ma8'], f['ma13'], f['snaive'], f['trend13']])


# backtest: last 6 actual weeks as held-out targets; Ridge trained on 20 earlier targets (strictly before test targets)
test_t = list(range(W - 6, W))
train_t = list(range(W - 6 - 20 - H, W - 6 - H))           # ensures train labels end before the first test origin
rng = np.random.default_rng(0)
samp = rng.choice(len(pairs), size=min(40000, len(pairs)), replace=False)
Xtr = np.vstack([X_of(feats(t - H, t))[samp] for t in train_t])
ytr = np.concatenate([Y[samp, t] for t in train_t])
ridge = Ridge(alpha=1.0).fit(Xtr, ytr)

rows, resid = [], []
for t in test_t:
    f = feats(t - H, t)
    f['ridge'] = np.clip(ridge.predict(X_of(f)), 0, None)
    for m, p in f.items():
        rows.append({'method': m, 'target_wk': weeks[t], 'abs_err': float(np.abs(Y[:, t] - p).sum()),
                     'err': float((p - Y[:, t]).sum()), 'actual': float(Y[:, t].sum())})
    resid.append(pd.DataFrame({'pid': np.arange(len(pairs)), 'pred': f['ridge'], 'act': Y[:, t], 'ma13': f['ma13']}))
bt = pd.DataFrame(rows).groupby('method').agg(abs_err=('abs_err', 'sum'), err=('err', 'sum'), actual=('actual', 'sum')).reset_index()
bt['wape_pct'] = (100 * bt.abs_err / bt.actual).round(2)
bt['bias_pct'] = (100 * bt.err / bt.actual).round(2)
bt = bt.sort_values('wape_pct')
best = bt.iloc[0].method
print(bt)

# final forecast for 2026-11-02 from origin = last actual week (2026-10-19)
fo = feats(W - 1, W - 1 + H)
fo['ridge'] = np.clip(ridge.predict(X_of(fo)), 0, None)
point = fo[best]
# empirical interval from held-out residuals of the chosen method, by forecast-level decile
r = pd.concat(resid)
r['pred_sel'] = r.pred if best == 'ridge' else np.nan
if best != 'ridge':
    r['pred_sel'] = np.concatenate([feats(t - H, t)[best] for t in test_t])
r['bucket'] = pd.qcut(r.pred_sel, 10, labels=False, duplicates='drop')
edges = r.groupby('bucket').pred_sel.max().values
q = r.assign(res=r.act - r.pred_sel).groupby('bucket').res.quantile([0.1, 0.9]).unstack()
b = np.clip(np.searchsorted(edges, point), 0, len(edges) - 1)
fc = pairs[KEY].copy()
fc['fcst_wk1'] = np.round(point, 1)
fc['p10'] = np.clip(point + q[0.1].values[b], 0, None).round(1)
fc['p90'] = np.clip(point + q[0.9].values[b], 0, None).round(1)
fc['n_hist_weeks'] = n_obs
fc['last13_mean'] = fo['ma13'].round(2)
fc['cv13'] = (Y[:, W - 13:].std(1) / np.where(fo['ma13'] > 0, fo['ma13'], np.nan)).round(2)
fc['history_supports'] = (fc.n_hist_weeks >= 52)
fc['method'] = best
fc['prediction_origin'] = weeks[-1]
fc['target_week'] = '2026-11-02'
fc = fc.merge(df[KEY + ['base_fcst_wk1']], on=KEY, how='left')
fc.to_parquet(OUT / 'q4_forecast_wk1.parquet', index=False)

# BASE (advisory, model_cd BASE) vs history: not backtestable (future weeks only) -> report agreement with run-rate
base_vs = {'corr_base_vs_history_fcst': round(float(np.corrcoef(fc.base_fcst_wk1, fc.fcst_wk1)[0, 1]), 3),
           'corr_base_vs_last13_mean': round(float(np.corrcoef(fc.base_fcst_wk1, fc.last13_mean)[0, 1]), 3),
           'base_total': int(fc.base_fcst_wk1.sum()), 'history_fcst_total': round(float(fc.fcst_wk1.sum())),
           'last_actual_week_total': int(Y[:, -1].sum()),
           'wape_base_vs_history_fcst_pct': round(float(100 * np.abs(fc.base_fcst_wk1 - fc.fcst_wk1).sum() / fc.fcst_wk1.sum()), 1),
           'pairs_near_zero_recent_sales_but_base_ge_50': int(((fc.last13_mean < 2) & (fc.base_fcst_wk1 >= 50)).sum())}
print(base_vs)

# ---------- proposed allocation ----------
dfa = df.merge(fc[KEY + ['fcst_wk1', 'p90']], on=KEY, how='left').fillna({'fcst_wk1': 0.0, 'p90': 0.0})
dfa['fcst_wk1'] = dfa.fcst_wk1.round().astype('int64')       # unit-level need
alloc = proposed_rule(dfa, sup, 'fcst_wk1')
assert (alloc.groupby(['hub_id', 'item_id']).alloc.sum().reindex(pd.MultiIndex.from_frame(sup[['hub_id', 'item_id']])).fillna(0).values
        <= sup.supply.values).all()
for t in TIERS[:3]:
    assert (alloc[t] <= alloc['need_' + t] + 1e-9).all()
alloc_out = alloc.loc[alloc.alloc > 0, ['site_id', 'item_id', 'alloc']].rename(columns={'alloc': 'units'}).sort_values(KEY)
alloc_out.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
alloc.to_parquet(OUT / 'q4_proposed_allocation_detail.parquet', index=False)
placed = alloc.groupby(['hub_id', 'item_id']).alloc.sum()
unplaced = sup.set_index(['hub_id', 'item_id']).supply.sub(placed, fill_value=0)
unplaced = unplaced[unplaced > 0].rename('units').reset_index()
unplaced.to_csv(OUT / 'q4_unassigned_hub_units.csv', index=False)

# ---------- LP check (HiGHS; CPU control for cuOpt): max sum w_t x_t s.t. hub x item supply, x <= tier need ----------
w = {'t1_p1_firm': 1e4, 't2_firm': 1e2, 't3_next_week': 1.0}
var = pd.concat([alloc[['hub_id', 'item_id', 'site_id']].assign(tier=t, ub=alloc['need_' + t].values, w=w[t]) for t in w], ignore_index=True)
var = var[var.ub > 0].reset_index(drop=True)
hi = sup[['hub_id', 'item_id', 'supply']].reset_index(drop=True)
row = var.merge(hi.reset_index().rename(columns={'index': 'r'}), on=['hub_id', 'item_id'])['r'].values
A = sp.csr_matrix((np.ones(len(var)), (row, np.arange(len(var)))), shape=(len(hi), len(var)))
c = -var.w.values
lp = linprog(c, A_ub=A, b_ub=hi.supply.values.astype(float), bounds=np.column_stack([np.zeros(len(var)), var.ub.values]), method='highs')
var['x'] = lp.x
lp_t = var.groupby('tier').x.sum()
wf_t = alloc[list(w)].sum()
lp_check = {'status': lp.message, 'n_vars': len(var), 'n_constraints': len(hi), 'objective': -lp.fun,
            'tier_totals_lp': lp_t.round(1).to_dict(), 'tier_totals_waterfill': wf_t.to_dict(),
            'max_abs_tier_gap': float((lp_t - wf_t[lp_t.index]).abs().max()),
            'solver': f'scipy {scipy.__version__} linprog(method=highs), CPU control for cuOpt'}
np.savez_compressed(OUT / 'q4_lp_arrays_for_cuopt.npz', objective=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr,
                    A_shape=np.array(A.shape), b_ub=hi.supply.values.astype(float), lb=np.zeros(len(var)), ub=var.ub.values.astype(float),
                    integrality=np.zeros(len(var), dtype=int))
var[['hub_id', 'item_id', 'site_id', 'tier', 'ub', 'w']].to_parquet(OUT / 'q4_lp_variable_keys.parquet', index=False)
print(lp_check)

# ---------- evaluate proposed vs current rule on identical inputs ----------
from core import current_rule
ev_prop, e_prop = evaluate(dfa, alloc, sup, 'fcst_wk1', 'proposed (priority waterfill, history forecast)')
ev_cur, _ = evaluate(dfa, current_rule(dfa, sup), sup, 'fcst_wk1', 'current REL rule on same arrivals')
tiers = alloc[TIERS].sum().to_dict()
needs_tot = alloc[['need_' + t for t in TIERS[:3]]].sum().to_dict()
by_hub_fam = alloc.groupby(['hub_cd', 'family_cd']).alloc.sum().unstack(fill_value=0)
by_hub_fam.to_csv(OUT / 'q4_allocation_by_hub_family.csv')

res = {'backend': {'dataframe': backend('cuDF'), 'ml': f'scikit-learn {sklearn.__version__} Ridge, CPU control for cuML',
                   'optimizer': lp_check['solver']},
       'forecast': {'target_week': '2026-11-02', 'prediction_origin': weeks[-1], 'horizon_weeks': H, 'pairs': len(pairs),
                    'history_weeks': W, 'pairs_history_supported': int(fc.history_supports.sum()),
                    'eligible_site_items_without_history': int(len(elig) - len(pairs)),
                    'backtest': bt.to_dict('records'), 'selected_method': best,
                    'ridge_coefs': dict(zip(['naive', 'ma4', 'ma8', 'ma13', 'snaive', 'trend13'], np.round(ridge.coef_, 3))),
                    'interval': 'empirical 10/90 % held-out residual quantiles by forecast-level decile',
                    'total_point': round(float(fc.fcst_wk1.sum())), 'total_p90': round(float(fc.p90.sum())),
                    'base_vs_history': base_vs},
       'allocation': {'file': 'outputs/q4_proposed_allocation.csv', 'rows': len(alloc_out), 'units': int(alloc_out.units.sum()),
                      'supply_units': int(sup.supply.sum()), 'unassigned_hub_units': int(unplaced.units.sum()),
                      'unassigned_hub_items': len(unplaced), 'units_by_tier': {k: int(v) for k, v in tiers.items()},
                      'need_by_tier': {k: int(v) for k, v in needs_tot.items()}},
       'lp_check': lp_check, 'evaluation': [ev_cur, ev_prop]}
write_json('q4_forecast_allocate.json', res)
print(pd.DataFrame([ev_cur, ev_prop]).T, '\n', tiers, needs_tot, len(unplaced), unplaced.units.sum())
