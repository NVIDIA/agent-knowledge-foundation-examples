# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation LP shared by Q4 and Q5 (SciPy HiGHS = CPU control for cuOpt LP; arrays saved for cuOpt).

Decision: units of each arriving hub-item sent to each site of that hub (+ optional family-level expedite pools).
Tiers (lexicographic via weights): 1 priority firm due (contract / P1) > 2 other firm due > 3 forecast (advisory,
next week, net of stock) > 4 remainder kept close to today's plan. Within tiers 1-3 a per-hub-item fill ratio r is
maximised so shortfalls are shared pro-rata rather than arbitrarily (fair-share rule).
"""
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

W = {1: 1e4, 2: 1e2, 3: 1.0, 4: 1e-3}


def build_needs(stock, firm, fcst, sites):
    """Per site-item net needs by tier. Usable stock serves priority lines first, then other firm, then forecast."""
    d = firm.groupby(['site_id', 'item_id']).apply(
        lambda g: pd.Series({'due_p': g.qty_ord[g.priority].sum(), 'due_o': g.qty_ord[~g.priority].sum()}), include_groups=False).reset_index()
    n = d.merge(fcst[['site_id', 'item_id', 'fcst_used']], on=['site_id', 'item_id'], how='outer')
    n = n.merge(stock.rename(columns={'units': 'stock'}), on=['site_id', 'item_id'], how='left').fillna(
        {'due_p': 0, 'due_o': 0, 'fcst_used': 0, 'stock': 0})
    s = n.stock.values
    n['need1'] = np.maximum(n.due_p - s, 0); s1 = np.maximum(s - n.due_p, 0)
    n['need2'] = np.maximum(n.due_o - s1, 0); s2 = np.maximum(s1 - n.due_o, 0)
    n['need3'] = np.floor(np.maximum(n.fcst_used - s2, 0))
    return n.merge(sites[['site_id', 'hub_id']], on='site_id')


def solve(supply, needs, plan_cap, items, expedite=None, save_arrays=None):
    """supply: hub_id,item_id,family_cd,S ; needs: site_id,hub_id,item_id,need1..3 ; plan_cap: site_id,hub_id,item_id,cap4
    expedite: dict family -> units (pool usable at any hub-item of that family; assumption flagged in outputs)."""
    expedite = expedite or {}
    rows = needs[(needs.need1 + needs.need2 + needs.need3) > 0][['site_id', 'hub_id', 'item_id', 'need1', 'need2', 'need3']]
    rows = rows.merge(plan_cap[['site_id', 'hub_id', 'item_id', 'cap4']], on=['site_id', 'hub_id', 'item_id'], how='outer')
    rows = rows.fillna({'need1': 0, 'need2': 0, 'need3': 0, 'cap4': 0})
    sup = supply.copy()
    fam = items[['item_id', 'family_cd']]
    rows = rows.merge(fam, on='item_id', how='left')
    rows = rows.merge(sup[['hub_id', 'item_id', 'S']], on=['hub_id', 'item_id'], how='left').fillna({'S': 0})
    # tier 4 for hub-items with supply but no plan line: allow up to the forecast-gross need3 (already in need3) -> cap4 0
    rows['exp_ok'] = rows.family_cd.isin([f for f, q in expedite.items() if q > 0])
    rows = rows[(rows.S > 0) | rows.exp_ok].reset_index(drop=True)
    rows['hi'] = rows.groupby(['hub_id', 'item_id']).ngroup()
    n = len(rows); H = rows.hi.max() + 1
    hi_tab = rows.groupby('hi').agg(hub_id=('hub_id', 'first'), item_id=('item_id', 'first'), S=('S', 'first'),
                                    N1=('need1', 'sum'), N2=('need2', 'sum'), N3=('need3', 'sum'), family_cd=('family_cd', 'first')).reset_index()
    ne = int(rows.exp_ok.sum())
    exp_rows = np.flatnonzero(rows.exp_ok.values)
    # variable layout: y1,y2,y3,y4 (n each) | r1,r2,r3 (H each) | e (ne)
    nv = 4 * n + 3 * H + ne
    iy = lambda k: np.arange(n) + (k - 1) * n
    ir = lambda k: 4 * n + (k - 1) * H + np.arange(H)
    ie = 4 * n + 3 * H + np.arange(ne)
    c = np.zeros(nv)
    for k in (1, 2, 3, 4):
        c[iy(k)] = -W[k]
    for k, col in ((1, 'N1'), (2, 'N2'), (3, 'N3')):
        c[ir(k)] = -0.1 * W[k] * hi_tab[col].values
    ub = np.concatenate([rows.need1, rows.need2, rows.need3, rows.cap4, np.ones(3 * H), np.full(ne, np.inf)]).astype(float)
    # an e var is bounded by the row's total need (expedite only fills needs)
    if ne:
        ub[ie] = (rows.need1 + rows.need2 + rows.need3).values[exp_rows]
    lb = np.zeros(nv)
    A_r, A_c, A_v, bu = [], [], [], []
    r0 = 0
    # (a) hub-item supply: sum_k y_k(rows of hi) - sum e(rows of hi) <= S_hi
    hi = rows.hi.values
    for k in (1, 2, 3, 4):
        A_r.append(hi); A_c.append(iy(k)); A_v.append(np.ones(n))
    if ne:
        A_r.append(hi[exp_rows]); A_c.append(ie); A_v.append(-np.ones(ne))
    bu.append(hi_tab.S.values); r0 += H
    # (b) fair share: r_k(hi) * need_k(row) - y_k(row) <= 0, only rows with need
    for k, col in ((1, 'need1'), (2, 'need2'), (3, 'need3')):
        idx = np.flatnonzero(rows[col].values > 0)
        m = len(idx)
        A_r += [r0 + np.arange(m), r0 + np.arange(m)]
        A_c += [ir(k)[hi[idx]], iy(k)[idx]]
        A_v += [rows[col].values[idx], -np.ones(m)]
        bu.append(np.zeros(m)); r0 += m
    # (c) expedite pool per family
    fams = sorted(f for f, q in expedite.items() if q > 0)
    for j, f in enumerate(fams):
        sel = np.flatnonzero(rows.family_cd.values[exp_rows] == f)
        A_r.append(np.full(len(sel), r0)); A_c.append(ie[sel]); A_v.append(np.ones(len(sel)))
        bu.append(np.array([expedite[f]])); r0 += 1
    A = sp.csr_matrix((np.concatenate(A_v), (np.concatenate(A_r), np.concatenate(A_c))), shape=(r0, nv))
    b = np.concatenate(bu).astype(float)
    if save_arrays:
        np.savez_compressed(save_arrays, c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=A.shape,
                            b_upper=b, b_lower=np.full(len(b), -np.inf), var_lb=lb, var_ub=ub, integrality=np.zeros(nv, dtype=np.int8))
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method='highs')
    info = {'solver': f'scipy {scipy.__version__} linprog(method=highs), CPU control for cuOpt LP', 'status': int(res.status),
            'message': res.message, 'objective': float(res.fun) if res.x is not None else None,
            'n_vars': int(nv), 'n_cons': int(r0), 'nnz': int(A.nnz)}
    if res.status != 0:
        return None, info
    x = res.x
    rows['y1'], rows['y2'], rows['y3'], rows['y4'] = (x[iy(k)] for k in (1, 2, 3, 4))
    rows['e'] = 0.0
    if ne:
        rows.loc[exp_rows, 'e'] = x[ie]
    viol = A @ x - b
    info['max_constraint_violation'] = float(max(viol.max(), 0))
    return rows, info


def round_alloc(rows):
    """Integer units per row by largest remainder within each hub-item. Expedite units (e) are a pool delivered to the
    hub-item, so the hub-item may hand out up to S + floor(sum e); units_exp_hi reports the hub-item's expedite units."""
    rows = rows.copy()
    rows['x'] = (rows.y1 + rows.y2 + rows.y3 + rows.y4).clip(lower=0)
    e_hi = np.floor(rows.groupby('hi').e.transform('sum') + 1e-6)
    base = np.floor(rows.x + 1e-6)
    frac = rows.x - base
    tot = rows.groupby('hi').x.transform('sum')
    target = np.minimum(np.round(tot), rows.S + e_hi)
    short = target - base.groupby(rows.hi).transform('sum')
    rank = frac.groupby(rows.hi).rank(method='first', ascending=False)
    rows['units'] = (base + (rank <= short)).astype(int)
    rows['units_exp_hi'] = e_hi
    first = ~rows.hi.duplicated()
    rows['units_exp'] = np.where(first, e_hi, 0).astype(int)  # count each hub-item's expedite once
    return rows


def evaluate(alloc, needs, firm_only_keys=None):
    """Coverage by tier for an integer site-item allocation (units added on top of usable stock)."""
    m = needs.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    u = m.units.values
    f1 = np.minimum(m.need1, u); u = u - f1
    f2 = np.minimum(m.need2, u); u = u - f2
    f3 = np.minimum(m.need3, u)
    due = m.due_p + m.due_o
    covered_due = due - (m.need1 - f1) - (m.need2 - f2)
    return {
        'firm_due_units': float(due.sum()), 'firm_due_covered': float(covered_due.sum()),
        'firm_due_coverage': float(covered_due.sum() / due.sum()),
        'priority_due_units': float(m.due_p.sum()), 'priority_due_covered': float((m.due_p - (m.need1 - f1)).sum()),
        'firm_short_units': float(((m.need1 - f1) + (m.need2 - f2)).sum()),
        'firm_short_site_items': int((((m.need1 - f1) + (m.need2 - f2)) > 0).sum()),
        'firm_short_sites': int(m[((m.need1 - f1) + (m.need2 - f2)) > 0].site_id.nunique()),
        'forecast_net_need_units': float(m.need3.sum()), 'forecast_net_need_covered': float(f3.sum()),
        'allocated_units': float(alloc.units.sum()),
    }
