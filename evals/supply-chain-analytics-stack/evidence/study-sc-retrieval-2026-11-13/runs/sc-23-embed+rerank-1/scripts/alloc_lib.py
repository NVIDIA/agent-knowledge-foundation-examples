# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation engine shared by Q4/Q5.

Decision: x[s,i] = units of the arriving supply of item i at hub h(s) sent to site s (integer, >= 0).
Model (per hub-item, separable): maximise sum_k w_k * y[s,i,k]  s.t.  sum_s,k y = min(A_hi, total need),
0 <= y[s,i,k] <= n[s,i,k], with tiers k in strict lexicographic weight order:
  T1 firm due (R/STD, req<=need-by) of active priority-contract customers, net of usable stock
  T2 other firm due, net of stock remaining after T1
  T3a..T3d supported history forecast for wk 2026-11-02 net of stock left after firm, in 4 equal slices (concave -> fair)
  T4 weak-history fallback demand (ma8) net of stock
  T5 remaining units (stock build) pro rata to the forecast.
A single-resource bounded LP with ordered weights is solved exactly by filling tiers in weight order; ties inside a tier are
split pro rata (a point on the optimal face) and integerised by largest remainder. verify_lp() re-solves sampled hub-items
with HiGHS and checks the objective.
"""
import numpy as np
import pandas as pd

TIERS = ['t1_priority_firm', 't2_firm', 't3a', 't3b', 't3c', 't3d', 't4_weak_fcst', 't5_build']
WEIGHTS = np.array([1000., 100., 10., 9., 8., 7., 3., 1.])


def needs(si, priority_ids, firm_lines, fc):
    """si: site_id,item_id,hub_id,family_cd,usable,firm_due. Returns per site-item tier needs (units)."""
    pl = firm_lines[firm_lines.cust_id.isin(priority_ids)].groupby(['site_id', 'item_id']).qty_ord.sum().rename('prio_due')
    d = si.merge(pl.reset_index(), on=['site_id', 'item_id'], how='left').fillna({'prio_due': 0})
    d = d.merge(fc[['site_id', 'item_id', 'demand_wk', 'history_supported']], on=['site_id', 'item_id'], how='left')
    d['demand_wk'] = d.demand_wk.fillna(0)
    d['history_supported'] = d.history_supported.fillna(False).astype(bool)
    d['other_due'] = d.firm_due - d.prio_due
    u = d.usable
    d['t1_priority_firm'] = (d.prio_due - u).clip(lower=0)
    u1 = (u - d.prio_due).clip(lower=0)
    d['t2_firm'] = (d.other_due - u1).clip(lower=0)
    u2 = (u1 - d.other_due).clip(lower=0)
    fnet = (d.demand_wk - u2).clip(lower=0)
    sup = d.history_supported
    for k in ['t3a', 't3b', 't3c', 't3d']:
        d[k] = np.where(sup, fnet / 4, 0.0)
    d['t4_weak_fcst'] = np.where(sup, 0.0, fnet)
    d['t5_build'] = 0.0  # filled in allocate() from residual supply
    return d


def _lr_round(frac, keys, totals):
    """largest-remainder integerisation of frac (array) within groups keys so each group sums to totals."""
    base = np.floor(frac + 1e-9)
    rem = frac - base
    df = pd.DataFrame({'g': keys, 'rem': rem, 'base': base})
    short = (totals - df.groupby('g').base.transform('sum')).round().astype(int).to_numpy()
    rank = df.sort_values('rem', ascending=False, kind='stable').groupby('g').cumcount().reindex(df.index).to_numpy()
    return base + (rank < short)


def allocate(d, arr):
    """d: output of needs() for all site-items; arr: hub_id,item_id,supply. Returns d with x (integer allocation) and per-tier fill."""
    d = d.merge(arr[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'], how='inner').copy()
    g = d.groupby(['hub_id', 'item_id'])
    left = d.supply.astype(float).to_numpy().copy()
    fill = np.zeros(len(d))
    for k in TIERS[:-1]:
        T = g[k].transform('sum').to_numpy()
        f = np.where(T > 0, np.clip(left / np.where(T > 0, T, 1), 0, 1), 0)
        d['y_' + k] = f * d[k].to_numpy()
        left = left - f * T
        fill += d['y_' + k].to_numpy()
    # T5: residual supply pro rata to forecast demand (equal split if a hub-item has no forecast at any site)
    dem = d.demand_wk.to_numpy() + 1e-9
    share = dem / g.demand_wk.transform(lambda s: s.sum() + 1e-9 * len(s)).to_numpy()
    d['y_t5_build'] = np.clip(left, 0, None) * share
    fill += d['y_t5_build'].to_numpy()
    key = d.hub_id.to_numpy() * 10000 + d.item_id.to_numpy()
    d['x'] = _lr_round(fill, key, d.groupby(['hub_id', 'item_id']).supply.transform('first').to_numpy()).astype(int)
    return d


def outcome(d, x_col='x'):
    """firm / priority / forecast-week coverage given usable stock + allocation (sites serve priority lines first)."""
    avail = d.usable + d[x_col]
    pr = np.minimum(d.prio_due, avail)
    firm = np.minimum(d.firm_due, avail)
    rest = (avail - firm).clip(lower=0)
    sup = d.history_supported
    fc_cov = np.minimum(d.demand_wk, rest)
    return pd.DataFrame({'prio_due': d.prio_due, 'prio_cov': pr, 'firm_due': d.firm_due, 'firm_cov': firm,
                         'fcst': d.demand_wk.where(sup, 0), 'fcst_cov': fc_cov.where(sup, 0),
                         'family_cd': d.family_cd, 'hub_id': d.hub_id, 'site_id': d.site_id})


def summarize(o):
    s = lambda a, b: float(o[a].sum() / o[b].sum()) if o[b].sum() else None
    return {'priority_due': float(o.prio_due.sum()), 'priority_cov_pct': s('prio_cov', 'prio_due'),
            'firm_due': float(o.firm_due.sum()), 'firm_cov_units': float(o.firm_cov.sum()), 'firm_cov_pct': s('firm_cov', 'firm_due'),
            'firm_short_units': float(o.firm_due.sum() - o.firm_cov.sum()),
            'fcst_wk_units': float(o.fcst.sum()), 'fcst_cov_pct': s('fcst_cov', 'fcst'), 'fcst_short_units': float(o.fcst.sum() - o.fcst_cov.sum()),
            'sites_with_firm_short': int(o[o.firm_cov < o.firm_due].site_id.nunique())}


def lp_arrays(d):
    """LP arrays for the same model (for cuOpt): maximise w.y -> minimise -w.y; one row per hub-item; bounds per tier."""
    rows = d.groupby(['hub_id', 'item_id']).ngroup().to_numpy()
    nrow = rows.max() + 1
    c, lb, ub, ri, vi = [], [], [], [], []
    n = 0
    for k, w in zip(TIERS, WEIGHTS):
        cap = d[k].to_numpy() if k != 't5_build' else np.full(len(d), np.inf)
        c.append(np.full(len(d), -w)); ub.append(cap); ri.append(rows); vi.append(np.arange(len(d)) + n); n += len(d)
    rhs = d.groupby(['hub_id', 'item_id']).supply.first().to_numpy().astype(float)
    return dict(c=np.concatenate(c), lb=np.zeros(n), ub=np.concatenate(ub), A_row=np.concatenate(ri), A_col=np.concatenate(vi),
                A_val=np.ones(n), b_ub=rhs, n_rows=nrow, integrality=np.ones(n, dtype=np.int8))


def verify_lp(d):
    """Solve the LP with SciPy HiGHS (CPU control for cuOpt) and compare its objective with the greedy fill."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    a = lp_arrays(d)
    A = csr_matrix((a['A_val'], (a['A_row'], a['A_col'])), shape=(a['n_rows'], len(a['c'])))
    r = linprog(a['c'], A_ub=A, b_ub=a['b_ub'], bounds=np.column_stack([a['lb'], a['ub']]), method='highs')
    greedy = sum(w * d['y_' + k].sum() for k, w in zip(TIERS, WEIGHTS))
    xg = np.concatenate([d['y_' + k].to_numpy() for k in TIERS])
    viol = max(float((A @ xg - a['b_ub']).max()), float((xg - a['ub']).max()), float(-xg.min()))
    return a, {'status': r.status, 'message': r.message, 'lp_objective': -r.fun, 'greedy_objective': greedy,
               'rel_gap': abs(-r.fun - greedy) / max(1, abs(greedy)), 'greedy_max_violation': viol, 'n_vars': len(a['c']), 'n_rows': a['n_rows']}
