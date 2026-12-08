# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4 (proposal) and Q5 (scenarios).

Decision grain: (site_id, item_id) for Kestrel families; supply grain: (hub_id, item_id) units arriving by 2026-11-01.
Need tiers after usable stock is applied in the same order (stock -> tier 0 first):
  t0 firm due lines of priority-contract customers (DOC-02910/05638/05792, effective <= need-by)
  t1 other firm due orders (R/STD, req_dt <= 2026-11-02)
  t2 forecast demand for week 2026-10-26 beyond firm orders (week demand = max(firm, forecast))
  t3 forecast demand for week 2026-11-02 (next-week cover; advisory)
LP (HiGHS = CPU control for cuOpt):  max sum_t w_t * sum_i u_it + eps * sum_{h,t} z_ht * 1
  s.t. sum_{i in h} x_i <= S_h + e_h ; sum_t u_it <= x_i ; 0 <= u_it <= n_it ; u_it >= z_ht * n_it (max-min fill per hub-item/tier);
       optional expedite e_h >= 0 for one family with sum_h e_h <= E (cost reported, not optimised against service).
Units beyond all tiers are spread pro-rata to week-2 forecast (then equally) so everything that arrives is assigned.
Integer rounding: largest remainder within each hub-item, never exceeding supply.
"""
import numpy as np, pandas as pd, scipy
import scipy.sparse as sp
from scipy.optimize import linprog

W = [1000.0, 100.0, 10.0, 1.0]
EPS = 0.5


def tier_needs(si):
    """net need per tier after usable stock (stock applied to tiers in priority order)"""
    firm_p = si.firm_priority.values
    firm_o = si.firm_due.values - firm_p
    wk1 = np.maximum(si.week_demand.values - si.firm_due.values, 0)
    wk2 = si.demand_wk2.values
    gross = np.vstack([firm_p, firm_o, wk1, wk2]).T.astype(float)
    stock = si.usable_ea.values.astype(float).copy()
    net = np.zeros_like(gross)
    for t in range(4):
        use = np.minimum(stock, gross[:, t]); net[:, t] = gross[:, t] - use; stock -= use
    return gross, net


def largest_remainder(df, raw_col, cap_col, out_col):
    df = df.copy()
    df['_f'] = np.floor(df[raw_col] + 1e-6)
    df['_r'] = df[raw_col] - df['_f']
    df = df.sort_values(['hub_id', 'item_id', '_r', 'site_id'], ascending=[True, True, False, True])
    left = (df.groupby(['hub_id', 'item_id'])[cap_col].transform('first') - df.groupby(['hub_id', 'item_id'])['_f'].transform('sum')).round()
    rank = df.groupby(['hub_id', 'item_id']).cumcount()
    df[out_col] = (df['_f'] + ((rank < left) & (df['_r'] > 1e-6))).astype(int)
    return df.drop(columns=['_f', '_r']).sort_values(['hub_id', 'item_id', 'site_id'])


def solve_lp(si, supply, expedite=None, save_arrays=None):
    """si: site-item frame (hub_id,item_id,site_id,...); supply: Series indexed by (hub_id,item_id).
    expedite: dict(family=..., units=..., usd=...) or None. Returns si with alloc columns and solver info."""
    si = si.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    gross, net = tier_needs(si)
    hi = si[['hub_id', 'item_id']].drop_duplicates().reset_index(drop=True)
    hi['h'] = np.arange(len(hi))
    si = si.merge(hi, on=['hub_id', 'item_id'], how='left')
    S = supply.reindex(pd.MultiIndex.from_frame(hi[['hub_id', 'item_id']])).fillna(0).values
    n, H = len(si), len(hi)
    exp_mask = np.zeros(H, bool)
    if expedite:
        fam_of_h = si.groupby('h').family_cd.first().reindex(range(H)).values
        exp_mask = fam_of_h == expedite['family']
    # only hub-items with supply (or expedite eligibility) need variables
    active_h = (S > 0) | exp_mask
    act = active_h[si.h.values]
    idx = np.where(act)[0]; m = len(idx)
    hmap = -np.ones(H, int); hs = np.where(active_h)[0]; hmap[hs] = np.arange(len(hs)); nh = len(hs)
    he = np.where(exp_mask[hs])[0]; ne = len(he)
    # variable layout: x[m] | u[m*4] | z[nh*4] | e[ne]
    ox, ou, oz, oe = 0, m, m + 4 * m, m + 4 * m + 4 * nh
    nv = oe + ne
    c = np.zeros(nv)
    for t in range(4):
        c[ou + t * m: ou + (t + 1) * m] = -W[t]
    c[oz:oe] = -EPS
    lb = np.zeros(nv); ub = np.full(nv, np.inf)
    nn = net[idx]
    for t in range(4):
        ub[ou + t * m: ou + (t + 1) * m] = nn[:, t]
    ub[oz:oe] = 1.0
    hh = hmap[si.h.values[idx]]
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    # supply per active hub-item: sum x - e <= S
    rows += list(hh); cols += list(ox + np.arange(m)); vals += [1.0] * m
    if ne:
        for k, h in enumerate(he):
            rows.append(h); cols.append(oe + k); vals.append(-1.0)
    rhs += list(S[hs]); r += nh
    # sum_t u - x <= 0
    for t in range(4):
        rows += list(r + np.arange(m)); cols += list(ou + t * m + np.arange(m)); vals += [1.0] * m
    rows += list(r + np.arange(m)); cols += list(ox + np.arange(m)); vals += [-1.0] * m
    rhs += [0.0] * m; r += m
    # fairness: z_ht * n_it - u_it <= 0 for n_it > 0
    for t in range(4):
        pos_n = np.where(nn[:, t] > 0)[0]
        k = len(pos_n)
        rows += list(r + np.arange(k)); cols += list(oz + t * nh + hh[pos_n]); vals += list(nn[pos_n, t])
        rows += list(r + np.arange(k)); cols += list(ou + t * m + pos_n); vals += [-1.0] * k
        rhs += [0.0] * k; r += k
    if ne:
        rows += [r] * ne; cols += list(oe + np.arange(ne)); vals += [1.0] * ne; rhs.append(float(expedite['units'])); r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    b = np.asarray(rhs, float)
    if save_arrays:
        sp.save_npz(save_arrays + '_A_ub.npz', A)
        np.savez(save_arrays + '_vectors.npz', c=c, b_ub=b, lb=lb, ub=ub, integrality=np.zeros(nv, int))
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.vstack([lb, ub]).T, method='highs')
    info = {'status': int(res.status), 'message': res.message, 'objective': float(res.fun) if res.status == 0 else None,
            'variables': int(nv), 'constraints': int(r), 'nonzeros': int(A.nnz), 'solver': f'scipy {scipy.__version__} linprog(method=highs), CPU control for cuOpt LP'}
    assert res.status == 0, res.message
    xv = res.x
    # independent feasibility replay
    viol = float(np.max(A @ xv - b)) if r else 0.0
    info['max_constraint_violation'] = viol
    x = np.zeros(n); x[idx] = xv[ox:ox + m]
    u = np.zeros((n, 4)); 
    for t in range(4):
        u[idx, t] = xv[ou + t * m: ou + (t + 1) * m]
    e = np.zeros(H)
    if ne:
        e[hs[he]] = xv[oe:oe + ne]
    si['lp_x'] = x
    si['supply'] = S[si.h.values] + np.round(e[si.h.values])
    # spread any remainder pro-rata to wk2 forecast, then equal
    tot = si.groupby('h').lp_x.transform('sum')
    rem = np.maximum(si.supply - tot, 0)
    wts = si.demand_wk2.clip(lower=0) + 1e-9
    share = wts / si.assign(w=wts).groupby('h').w.transform('sum')
    si['raw'] = si.lp_x + rem * share
    si = largest_remainder(si, 'raw', 'supply', 'alloc')
    si['expedite_units_hub_item'] = np.round(e[si.h.values])
    return si.drop(columns=['raw']), info, e


def equal_split(si, supply):
    """current rule (REL plan v3): equal integer split among carrying sites of each hub-item; remainder to lowest site_ids"""
    si = si.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    S = supply.reindex(pd.MultiIndex.from_frame(si[['hub_id', 'item_id']])).fillna(0).values.astype(int)
    g = si.groupby(['hub_id', 'item_id'])
    nsite = g.site_id.transform('size').values; k = g.cumcount().values
    si['supply'] = S
    si['alloc'] = S // nsite + (k < S % nsite)
    return si


def service(si, alloc_col='alloc'):
    """tier coverage after stock + allocation (filled in tier order)"""
    gross, _ = tier_needs(si)
    avail = si.usable_ea.values + si[alloc_col].values
    cov = np.zeros_like(gross)
    for t in range(4):
        cov[:, t] = np.minimum(avail, gross[:, t]); avail = avail - cov[:, t]
    return gross, cov


def metrics(si, alloc_col='alloc'):
    gross, cov = service(si, alloc_col)
    short = gross - cov
    firm = gross[:, 0] + gross[:, 1]; firm_cov = cov[:, 0] + cov[:, 1]
    wk1 = firm + gross[:, 2]; wk1_cov = firm_cov + cov[:, 2]
    out = {'allocated_units': int(si[alloc_col].sum()),
           'priority_firm_due': float(gross[:, 0].sum()), 'priority_firm_short': float(short[:, 0].sum()),
           'firm_due': float(firm.sum()), 'firm_short': float(firm.sum() - firm_cov.sum()), 'firm_fill': round(float(firm_cov.sum() / firm.sum()), 4),
           'wk1_demand': round(float(wk1.sum()), 1), 'wk1_short': round(float(wk1.sum() - wk1_cov.sum()), 1), 'wk1_fill': round(float(wk1_cov.sum() / wk1.sum()), 4),
           'wk2_cover_short': round(float(short[:, 3].sum()), 1),
           'site_items_firm_short': int(((firm - firm_cov) > 0.5).sum()),
           'site_items_wk1_short': int(((wk1 - wk1_cov) > 0.5).sum())}
    s = si.assign(_ws=wk1 - wk1_cov, _fs=firm - firm_cov).groupby('site_id')[['_ws', '_fs']].sum()
    out['sites_wk1_short'] = int((s._ws > 0.5).sum()); out['sites_firm_short'] = int((s._fs > 0.5).sum())
    return out
