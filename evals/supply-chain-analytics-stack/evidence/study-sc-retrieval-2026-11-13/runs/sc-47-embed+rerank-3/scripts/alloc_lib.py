# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by q4b (proposal) and q5 (scenarios). CPU control for cuOpt: SciPy HiGHS LP.

Per hub (independent blocks), for each hub x item h with arrivals S_h and each site s served by the hub:
  tier 1  priority firm net need  p_s = max(0, prio_firm - usable)            (contract / P1 accounts)
  tier 2  other firm net need     f_s = max(0, firm - usable) - p_s
  tier 3  forecast net need       g_s = max(0, fcst_wk - max(0, usable - firm))  (advisory model estimate)
Variables x1,x2,x3 >= 0 (<= need) per site row, and z2,z3 in [0,1] per hub-item (min fill ratio of tier).
  max  1000*x1 + 100*x2 + 10*x3 + (z2 + z3)
  s.t. sum_s (x1+x2+x3) <= S_h ;  x2_s >= z2_h * f_s ;  x3_s >= z3_h * g_s
The weights encode the documented lexicographic rule (contract priority > firm orders > discretionary
forecast); z terms share a short tier pro-rata to need. Any units left after tier 3 (supply > all needs)
are spread pro-rata to the site's forecast (tier 4, deterministic rule, no LP needed). LP solutions
are rounded to integer units with largest-remainder per hub x item, so every arriving unit is allocated.
"""
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

W = {1: 1000.0, 2: 100.0, 3: 10.0}


def build_needs(supply_hi, stock, firm_lines, prio_ids, fc, site):
    """supply_hi: hub_id,item_id,S. Returns site x item need rows for hub-items with supply."""
    fl = firm_lines.assign(pr=firm_lines.cust_id.isin(prio_ids))
    fr = fl.groupby(['site_id', 'item_id']).agg(firm=('qty_ord', 'sum'),
                                                prio=('qty_ord', lambda q: q[fl.loc[q.index, 'pr']].sum())).reset_index()
    rows = site[['site_id', 'hub_id']].merge(supply_hi[['hub_id', 'item_id']], on='hub_id')
    rows = rows.merge(stock[['site_id', 'item_id', 'usable_ea']], on=['site_id', 'item_id'], how='left') \
        .merge(fr, on=['site_id', 'item_id'], how='left').merge(fc[['site_id', 'item_id', 'fcst']], on=['site_id', 'item_id'], how='left')
    rows[['usable_ea', 'firm', 'prio', 'fcst']] = rows[['usable_ea', 'firm', 'prio', 'fcst']].fillna(0)
    rows['p'] = (rows.prio - rows.usable_ea).clip(lower=0)
    rows['f'] = (rows.firm - rows.usable_ea).clip(lower=0) - rows.p
    rows['g'] = (rows.fcst - (rows.usable_ea - rows.firm).clip(lower=0)).clip(lower=0)
    return rows


def solve_hub(rows, S, save_path=None):
    """rows: need rows of one hub (columns item_id,p,f,g); S: Series item_id->supply. Returns x1,x2,x3 arrays."""
    items = np.sort(rows.item_id.unique())
    hi = pd.Series(np.arange(len(items)), index=items)
    r_h = hi[rows.item_id.values].values
    n, m = len(rows), len(items)
    p, f, g = rows.p.values, rows.f.values, rows.g.values
    # variable layout: [x1 (n) | x2 (n) | x3 (n) | z2 (m) | z3 (m)]
    nv = 3 * n + 2 * m
    c = np.concatenate([-W[1] * np.ones(n), -W[2] * np.ones(n), -W[3] * np.ones(n), -np.ones(2 * m)])
    ar = np.arange(n)
    # supply rows: sum x1+x2+x3 over rows of item <= S
    A1 = sp.csr_matrix((np.ones(3 * n), (np.tile(r_h, 3), np.concatenate([ar, n + ar, 2 * n + ar]))), shape=(m, nv))
    b1 = S.reindex(items).values.astype(float)
    # fairness: z2_h*f_s - x2_s <= 0 ; z3_h*g_s - x3_s <= 0  (only rows with positive need)
    k2, k3 = np.where(f > 0)[0], np.where(g > 0)[0]
    A2 = sp.csr_matrix((np.concatenate([f[k2], -np.ones(len(k2))]),
                        (np.tile(np.arange(len(k2)), 2), np.concatenate([3 * n + r_h[k2], n + k2]))), shape=(len(k2), nv))
    A3 = sp.csr_matrix((np.concatenate([g[k3], -np.ones(len(k3))]),
                        (np.tile(np.arange(len(k3)), 2), np.concatenate([3 * n + m + r_h[k3], 2 * n + k3]))), shape=(len(k3), nv))
    A = sp.vstack([A1, A2, A3]).tocsr()
    b = np.concatenate([b1, np.zeros(len(k2) + len(k3))])
    ub = np.concatenate([p, f, g, np.ones(2 * m)])
    lb = np.zeros(nv)
    if save_path is not None:  # arrays for a cuOpt replay (CSR, <= constraints, minimize)
        np.savez_compressed(save_path, c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=A.shape,
                            b_ub=b, lb=lb, ub=ub, integrality=np.zeros(nv, dtype=np.int8),
                            sense='minimize', row_sense='<=', note='x1|x2|x3 per need row, z2|z3 per item')
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method='highs')
    if res.status != 0:
        raise RuntimeError(f'HiGHS status {res.status}: {res.message}')
    x = res.x
    return x[:n], x[n:2 * n], x[2 * n:3 * n], {'status': int(res.status), 'message': res.message,
                                               'objective': float(res.fun), 'n_vars': nv, 'n_cons': A.shape[0]}


def largest_remainder(vals, total):
    vals = np.maximum(vals, 0)
    base = np.floor(vals + 1e-9)
    rem = int(round(total - base.sum()))
    if rem > 0:
        order = np.argsort(-(vals - base), kind='stable')
        base[order[:rem]] += 1
    elif rem < 0:  # numerical overshoot: take back from largest fractional parts of allocated rows
        order = np.argsort((vals - base) - (base > 0) * 1e6, kind='stable')
        for i in order[::-1][:(-rem)]:
            base[i] -= 1
    return base


def allocate(rows, supply_hi, lp_dir=None, log=None):
    """Run LP per hub, add tier-4 remainder, integerize. Returns rows with x1,x2,x3,x4,units."""
    S_all = supply_hi.set_index(['hub_id', 'item_id']).S
    out, receipts = [], []
    for hub_id, r in rows.groupby('hub_id', sort=True):
        r = r.copy()
        S = S_all.loc[hub_id]
        save = None if lp_dir is None else lp_dir / f'lp_hub_{hub_id:02d}.npz'
        x1, x2, x3, rc = solve_hub(r, S, save)
        r['x1'], r['x2'], r['x3'] = x1, x2, x3
        used = r.groupby('item_id')[['x1', 'x2', 'x3']].sum().sum(1)
        left = (S - used.reindex(S.index).fillna(0)).clip(lower=0)
        fsum = r.groupby('item_id').fcst.transform('sum')
        nrow = r.groupby('item_id').fcst.transform('size')
        share = np.where(fsum > 0, r.fcst / fsum.replace(0, np.nan), 1.0 / nrow)
        r['x4'] = left.reindex(r.item_id).values * share
        r['lp'] = r.x1 + r.x2 + r.x3 + r.x4
        r['units'] = 0.0
        for it, idx in r.groupby('item_id').groups.items():
            r.loc[idx, 'units'] = largest_remainder(r.loc[idx, 'lp'].values, S.loc[it])
        rc['hub_id'] = int(hub_id)
        receipts.append(rc)
        out.append(r)
    return pd.concat(out, ignore_index=True), receipts


def coverage(rows, alloc_col):
    """Firm / priority / forecast coverage of a site x item allocation (stock first, then allocation)."""
    a = rows[alloc_col].values
    usable, firm, prio, fc = rows.usable_ea.values, rows.firm.values, rows.prio.values, rows.fcst.values
    avail = usable + a
    cov_prio = np.minimum(prio, avail)
    cov_firm = np.minimum(firm, avail)
    cov_fc = np.minimum(fc, np.maximum(avail - firm, 0))
    return {'firm_units': float(firm.sum()), 'firm_covered': float(cov_firm.sum()),
            'prio_units': float(prio.sum()), 'prio_covered': float(cov_prio.sum()),
            'fcst_units': float(fc.sum()), 'fcst_covered': float(cov_fc.sum()),
            'alloc_units': float(a.sum()),
            'alloc_to_rows_without_need': float(a[(firm <= usable) & (fc <= np.maximum(usable - firm, 0))].sum())}


SCIPY = f'SciPy {scipy.__version__} linprog(method="highs"), CPU control for cuOpt'
