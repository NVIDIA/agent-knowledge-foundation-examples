# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4 (proposal) and Q5 (scenarios).

LP (HiGHS via scipy.optimize.linprog = CPU control for cuOpt LP). Arrays are saved as .npz for a cuOpt replay.

Decision grain: site_id x item_id. Each site draws only on its own hub's arrivals of that item.
Tiers (ordinal weights, not currency):
  u1  unmet firm due of contract priority-one customers   weight 1000
  u2  unmet other firm due (status R, type STD)            weight  100
  e   expedite units bought (valid quotes only)           weight   10  -> bought for firm orders, never for forecast
  u3  unmet forecast need, week of 2026-11-02 (advisory)  weight    1
  z_k max unmet-forecast fraction within hub-item k       weight 0.01 -> fair (fill-to-level) split
Cover: stock + x + e + u1 + u2 + u3 >= P1 + F + N.  Supply: sum_j in k x_j <= A_k.  Pool: sum e_j (family) <= quote qty.
After the LP, arrivals left over in a hub-item (supply above week-1 requirement) are spread pro rata to the
model forecast of that hub-item's sites (tier 4, advisory) so that every arriving unit has a destination.
"""
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

SOLVER = f'scipy {scipy.__version__} linprog(method=highs), CPU control for cuOpt LP'
W = {'u1': 1000.0, 'u2': 100.0, 'e': 10.0, 'u3': 1.0, 'z': 0.01}


def largest_remainder(df, val, group, cap_col):
    """Integerise df[val] so each group's sum equals floor(min(sum, cap)) without exceeding per-row ceilings."""
    base = np.floor(df[val] + 1e-9)
    rem = df[val] - base
    target = np.floor(df.groupby(group)[val].transform('sum') + 1e-6)
    target = np.minimum(target, df[cap_col])
    short = (target - base.groupby([df[g] for g in group]).transform('sum')).clip(lower=0)
    order = rem.groupby([df[g] for g in group]).rank(method='first', ascending=False)
    return (base + (order <= short).astype(int)).astype(int)


def solve_proposed(req, supply, expedite=None, save_arrays=None):
    """req: site_id,item_id,hub_id,family_cd,stock,p1,firm,need,fcst  supply: hub_id,item_id,arriving
    expedite: dict family -> units available (valid quotes only)."""
    expedite = expedite or {}
    hi = supply[['hub_id', 'item_id', 'arriving']].copy()
    r = req.merge(hi, on=['hub_id', 'item_id'], how='left').fillna({'arriving': 0})
    elig_e = r['family_cd'].isin(list(expedite)) & ((r['p1'] + r['firm']) > 0)
    r = r[(r['arriving'] > 0) | elig_e].reset_index(drop=True)
    n = len(r)
    k_codes, k_uni = pd.factorize(r['hub_id'].astype(str) + '_' + r['item_id'].astype(str))
    K = len(k_uni)
    A_k = r.groupby(k_codes)['arriving'].first().to_numpy()
    s, p1, f, N = (r[c].to_numpy(dtype=float) for c in ['stock', 'p1', 'firm', 'need'])
    R = p1 + f + N
    # variable blocks
    ix = lambda b: np.arange(n) + b * n
    X, U1, U2, U3, E = (ix(b) for b in range(5))
    Z = 5 * n + np.arange(K)
    nv = 5 * n + K
    c = np.zeros(nv)
    c[U1], c[U2], c[E], c[U3], c[Z] = W['u1'], W['u2'], W['e'], W['u3'], W['z']
    fams = sorted(expedite)
    rows, cols, vals, b = [], [], [], []
    # supply rows
    rows += list(k_codes); cols += list(X); vals += [1.0] * n; b += list(A_k)
    off = K
    # cover rows: -x -e -u1 -u2 -u3 <= s - R
    for blk in (X, E, U1, U2, U3):
        rows += list(off + np.arange(n)); cols += list(blk); vals += [-1.0] * n
    b += list(s - R)
    off += n
    # fairness rows: u3_j - N_j z_k <= 0
    rows += list(off + np.arange(n)); cols += list(U3); vals += [1.0] * n
    rows += list(off + np.arange(n)); cols += list(Z[k_codes]); vals += list(-N)
    b += [0.0] * n
    off += n
    for i, fam in enumerate(fams):
        m = np.where((r['family_cd'] == fam).to_numpy())[0]
        rows += [off + i] * len(m); cols += list(E[m]); vals += [1.0] * len(m); b.append(float(expedite[fam]))
    off += len(fams)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(off, nv))
    b = np.array(b, dtype=float)
    lb = np.zeros(nv)
    elig = (r['family_cd'].isin(fams) & ((r['p1'] + r['firm']) > 0)).to_numpy()
    ub = np.concatenate([np.maximum(0, R - s) * (r['arriving'].to_numpy() > 0), p1, f, N,
                         np.where(elig, p1 + f, 0), np.ones(K)])
    if save_arrays:
        np.savez_compressed(save_arrays, c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=A.shape,
                            b_ub=b, lb=lb, ub=ub, integrality=np.zeros(nv, dtype=int),
                            var_blocks=np.array(['x', 'u1', 'u2', 'u3', 'e', 'z']), n_site_items=n, n_hub_items=K)
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method='highs')
    info = {'status': int(res.status), 'message': res.message, 'objective': float(res.fun) if res.x is not None else None,
            'n_vars': int(nv), 'n_rows': int(A.shape[0]), 'n_nonzeros': int(A.nnz)}
    if res.status != 0:
        raise RuntimeError(f'LP not optimal: {res.message}')
    x = res.x
    r['x_lp'] = x[X]
    r['e_lp'] = x[E]
    # independent feasibility check on the continuous solution
    used = pd.Series(r['x_lp']).groupby(k_codes).sum().to_numpy()
    info['max_supply_violation'] = float((used - A_k).max())
    info['max_cover_violation'] = float(((R - s) - (x[X] + x[E] + x[U1] + x[U2] + x[U3])).max())
    for fam in fams:
        info[f'expedite_used_{fam}'] = float(r.loc[r['family_cd'] == fam, 'e_lp'].sum())
    # tier 4: leftover arrivals pro rata to model forecast within hub-item
    r['k'] = k_codes
    left = (A_k - used).clip(min=0)
    r['left_k'] = left[k_codes]
    w = r['fcst'].where(r['arriving'] > 0, 0)
    wsum = w.groupby(r['k']).transform('sum')
    cnt = r.groupby('k')['k'].transform('size')
    share = np.where(wsum > 0, w / wsum.replace(0, np.nan), 1.0 / cnt)
    r['x_tot'] = r['x_lp'] + np.where(r['arriving'] > 0, r['left_k'] * share, 0)
    r['cap'] = r['arriving']
    r['units'] = largest_remainder(r, 'x_tot', ['hub_id', 'item_id'], 'cap')
    r['units_tier1_3'] = np.floor(r['x_lp'] + 1e-6).astype(int)
    r['expedite_units'] = np.floor(r['e_lp'] + 1e-6).astype(int)
    return r, info


def current_rule(plan, supply, req, expedite=None):
    """Plan v3 shares (forecast-proportional) scaled pro rata to scenario arrivals; expedite (if any) spread pro rata
    to the BASE 4-week forecast across all site-items of the family (the plan's own rule)."""
    p = plan[['site_id', 'item_id', 'hub_id', 'qty_alloc']].merge(supply[['hub_id', 'item_id', 'arriving']], on=['hub_id', 'item_id'], how='left').fillna({'arriving': 0})
    tot = p.groupby(['hub_id', 'item_id'])['qty_alloc'].transform('sum')
    p['x'] = p['qty_alloc'] * np.minimum(1.0, p['arriving'] / tot.where(tot > 0))
    p['cap'] = p['arriving']
    p['units'] = largest_remainder(p, 'x', ['hub_id', 'item_id'], 'cap')
    out = req[['site_id', 'item_id']].merge(p[['site_id', 'item_id', 'units']], how='left').fillna({'units': 0})
    out['expedite_units'] = 0
    for fam, q in (expedite or {}).items():
        m = req['family_cd'] == fam
        raw = (q * req.loc[m, 'base4'] / req.loc[m, 'base4'].sum()).to_numpy()
        units = np.floor(raw)
        extra = int(q - units.sum())
        units[np.argsort(-(raw - units), kind='stable')[:extra]] += 1
        out.loc[m.to_numpy(), 'expedite_units'] = units
    return out


def metrics(req, alloc, label):
    """Coverage of the tiers given stock + allocation (+ expedite), stock netted P1 -> firm -> forecast."""
    m = req.merge(alloc[['site_id', 'item_id', 'units', 'expedite_units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0, 'expedite_units': 0})
    avail = m['stock'] + m['units'] + m['expedite_units']
    c1 = np.minimum(m['p1'], avail)
    c2 = np.minimum(m['firm'], (avail - c1).clip(lower=0))
    c3 = np.minimum(m['need'], (avail - c1 - c2).clip(lower=0))
    firm_all = m['p1'] + m['firm']
    short_sites = m.assign(sh=(firm_all - c1 - c2)).groupby('site_id')['sh'].sum()
    return {'case': label,
            'p1_firm_due': int(m['p1'].sum()), 'p1_covered': int(c1.sum()),
            'firm_due_total': int(firm_all.sum()), 'firm_covered_total': int((c1 + c2).sum()),
            'firm_coverage_pct': round(100 * float((c1 + c2).sum() / firm_all.sum()), 2),
            'firm_short_units': int((firm_all - c1 - c2).sum()), 'sites_with_firm_short': int((short_sites > 0).sum()),
            'fcst_need_wk1': int(m['need'].sum()), 'fcst_need_covered': int(c3.sum()),
            'fcst_need_coverage_pct': round(100 * float(c3.sum() / m['need'].sum()), 2),
            'units_allocated': int(m['units'].sum()), 'expedite_units': int(m['expedite_units'].sum())}
