# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiered allocation model shared by Q4 and Q5.

Decision: units x[s,i] of hub-item (h,i) arrivals sent to each carrying site s of hub h.
Tiers (lexicographic, encoded by weights): T1 P1-contract firm net need, T2 other firm net need,
T3 forecast net need (week 2026-11-02, after firm orders), T4 remainder (no value, pro-rata to forecast).
LP solved with SciPy HiGHS (CPU control for cuOpt LP); arrays saved for cuOpt.
The published vector is the pro-rata waterfall, verified to reach the LP optimum (same objective).
"""
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from common import OUT, largest_remainder

W = {'n1': 10000.0, 'n2': 100.0, 'n3': 1.0, 'n4': 0.0}
TIERS = ['n1', 'n2', 'n3']


def build_needs(cov, fc):
    t = cov[['site_id', 'item_id', 'hub_id', 'family_cd', 'stock', 'firm_due', 'firm_due_p1', 'net_p1', 'net_other']] \
        .merge(fc[['site_id', 'item_id', 'fcst_point', 'fcst_q80']], on=['site_id', 'item_id'], how='left')
    assert t['fcst_point'].notna().all()
    t['n1'] = t['net_p1'].astype('int64')
    t['n2'] = t['net_other'].astype('int64')
    left_after_firm = (t['stock'] - t['firm_due']).clip(lower=0)
    t['n3'] = np.ceil((t['fcst_point'] - left_after_firm).clip(lower=0)).astype('int64')
    return t


def waterfall(need, supply):
    """Integer pro-rata waterfall per hub-item. Returns per site-item allocation and per-tier fills."""
    d = need.merge(supply, on=['hub_id', 'item_id'], how='inner').copy()
    d['left'] = d['supply'].astype('int64')
    d['units'] = 0
    for k in TIERS:
        tot = d.groupby(['hub_id', 'item_id'])[k].transform('sum')
        give = np.minimum(d['left'], tot)
        d['_tot'] = give
        d['_share'] = np.where(tot > 0, d[k] * give / tot.replace(0, 1), 0.0)
        r = largest_remainder(d.drop(columns='units'), '_share', '_tot')
        d['fill_' + k] = r['units'].to_numpy()
        d['units'] = d['units'] + d['fill_' + k]
        d['left'] = d['left'] - d.groupby(['hub_id', 'item_id'])['fill_' + k].transform('sum')
    # remainder pro-rata to forecast point (equal if forecast sums to zero)
    w = d['fcst_point'].clip(lower=0) + 1e-6
    d['_tot'] = d['left']
    d['_share'] = d['left'] * w / w.groupby([d['hub_id'], d['item_id']]).transform('sum')
    r = largest_remainder(d.drop(columns='units'), '_share', '_tot')
    d['fill_n4'] = r['units'].to_numpy()
    d['units'] = d['units'] + d['fill_n4']
    return d.drop(columns=['_tot', '_share', 'left'])


def solve_lp(need, supply, tag):
    d = need.merge(supply, on=['hub_id', 'item_id'], how='inner').reset_index(drop=True)
    n = len(d)
    hi = d.groupby(['hub_id', 'item_id']).ngroup().to_numpy()
    m = hi.max() + 1
    # variables: [y1 (n), y2 (n), y3 (n), y4 (n)]
    c = -np.concatenate([np.full(n, W['n1']), np.full(n, W['n2']), np.full(n, W['n3']), np.full(n, W['n4'])])
    rows = np.tile(hi, 4)
    cols = np.arange(4 * n)
    A = coo_matrix((np.ones(4 * n), (rows, cols)), shape=(m, 4 * n)).tocsr()
    b = d.groupby(hi)['supply'].first().to_numpy().astype(float)
    ub = np.concatenate([d['n1'], d['n2'], d['n3'], np.full(n, np.inf)]).astype(float)
    bounds = np.column_stack([np.zeros(4 * n), ub])
    r = linprog(c, A_eq=A, b_eq=b, bounds=bounds, method='highs')
    np.savez_compressed(OUT / f'lp_{tag}.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr,
                        A_shape=np.array(A.shape), b_eq=b, lb=bounds[:, 0], ub=bounds[:, 1],
                        integrality=np.zeros(4 * n, dtype=int),
                        site_id=d['site_id'].to_numpy(), item_id=d['item_id'].to_numpy(), hub_id=d['hub_id'].to_numpy())
    return {'status': int(r.status), 'message': r.message, 'objective': float(-r.fun) if r.status == 0 else None,
            'n_vars': 4 * n, 'n_constraints': int(m), 'solver': f'scipy {scipy.__version__} HiGHS, CPU control for cuOpt LP'}


def evaluate(d, need_cols=('n1', 'n2', 'n3')):
    """Independent feasibility + objective of an integer allocation d[units] against needs (ignores tier labels)."""
    x = d['units'].to_numpy()
    f1 = np.minimum(x, d['n1']); r = x - f1
    f2 = np.minimum(r, d['n2']); r = r - f2
    f3 = np.minimum(r, d['n3'])
    return {'units': int(x.sum()), 'fill_p1': int(f1.sum()), 'fill_firm_other': int(f2.sum()), 'fill_fcst': int(f3.sum()),
            'objective': float(W['n1'] * f1.sum() + W['n2'] * f2.sum() + W['n3'] * f3.sum())}


def check_feasible(d, supply):
    s = d.groupby(['hub_id', 'item_id'])['units'].sum().rename('alloc').reset_index().merge(supply, how='left')
    return {'nonneg': bool((d['units'] >= 0).all()), 'integer': bool(np.issubdtype(d['units'].dtype, np.integer)),
            'hub_item_balance_violations': int((s['alloc'] != s['supply']).sum()),
            'over_supply_units': int((s['alloc'] - s['supply']).clip(lower=0).sum())}


def outcome(d, cov_cols):
    """Coverage metrics for an allocation d (needs stock, firm_due, firm_due_p1, n3, fcst_point)."""
    avail = d['stock'] + d['units']
    firm_cov = np.minimum(avail, d['firm_due'])
    p1_cov = np.minimum(avail, d['firm_due_p1'])
    after = (avail - d['firm_due']).clip(lower=0)
    fc_cov = np.minimum(after, d['fcst_point'])
    return {'firm_due': int(d['firm_due'].sum()), 'firm_covered': int(firm_cov.sum()),
            'firm_short': int((d['firm_due'] - firm_cov).sum()),
            'firm_short_site_items': int(((d['firm_due'] - firm_cov) > 0).sum()),
            'p1_contract_due': int(d['firm_due_p1'].sum()), 'p1_contract_short': int((d['firm_due_p1'] - p1_cov).sum()),
            'fcst_week_demand': int(d['fcst_point'].sum()), 'fcst_week_covered': int(fc_cov.sum()),
            'fcst_fill_pct': round(100 * fc_cov.sum() / d['fcst_point'].sum(), 2)}
