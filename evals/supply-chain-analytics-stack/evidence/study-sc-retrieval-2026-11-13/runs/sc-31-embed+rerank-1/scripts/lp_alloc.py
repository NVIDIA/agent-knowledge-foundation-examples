# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation LP (HiGHS via SciPy, CPU control for cuOpt LP) with optional expedite purchases.

Decision x[s,i] >= 0 units of hub-item (h,i) sent to site s (s served by hub h); e[h,i] >= 0 expedited units.
  sum_s x[s,i] - e[h,i] <= S[h,i]                 (what arrives by 2026-11-01, per hub-item)
  sum_{h,i in family f} e[h,i] <= Q_f              (valid quote quantity, per family)
  x + u_l >= gap_l = L_l - stock  for l = 1..3     (shortfall vs cumulative requirement levels)
min 1000*sum u1 + 100*sum u2 + 1*sum u3 + price_f * e
Levels: L1 priority-account firm due, L2 all firm due, L3 firm due + advisory forecast for week 2026-11-02.
Weights make the objective lexicographic (a unit can lower each u_l by at most 1, 1000 > 100+1, 100 > 31 > 1), so
expedite is bought only to protect firm orders, never for forecast. Arrays are saved for a cuOpt re-solve.
"""
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

from common import OUT

W = {'L1': 1000.0, 'L2': 100.0, 'L3': 1.0}


def solve(req, supply, quotes=None, tag='base'):
    """req: site_id,item_id,hub_id,family_cd,stock,L1,L2,L3 ; supply: hub_id,item_id,units_in ;
    quotes: family_cd, units, usd_per_unit (valid only)."""
    sup = supply[['hub_id', 'item_id', 'units_in']].copy()
    elig_hi = sup[['hub_id', 'item_id']]
    exp_hi = pd.DataFrame(columns=['hub_id', 'item_id', 'family_cd'])
    if quotes is not None and len(quotes):
        g = req[req.family_cd.isin(quotes.family_cd) & (req.L2 > req.stock)]
        exp_hi = g[['hub_id', 'item_id', 'family_cd']].drop_duplicates()
        elig_hi = pd.concat([elig_hi, exp_hi[['hub_id', 'item_id']]]).drop_duplicates()
    r = req.merge(elig_hi, on=['hub_id', 'item_id']).sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    hi = r[['hub_id', 'item_id']].drop_duplicates().reset_index(drop=True)
    hi['g'] = np.arange(len(hi))
    hi = hi.merge(sup, how='left').fillna({'units_in': 0})
    r = r.merge(hi[['hub_id', 'item_id', 'g']], how='left')
    n = len(r)
    gaps = {l: np.clip(r[l].values - r.stock.values, 0, None).astype(float) for l in ('L1', 'L2', 'L3')}
    uidx = {l: np.flatnonzero(gaps[l] > 0) for l in gaps}
    nu = {l: len(uidx[l]) for l in gaps}
    off_u = {}
    k = n
    for l in ('L1', 'L2', 'L3'):
        off_u[l] = k
        k += nu[l]
    ex = exp_hi.merge(hi[['hub_id', 'item_id', 'g']], how='left').reset_index(drop=True)
    off_e = k
    nv = k + len(ex)

    c = np.zeros(nv)
    for l in ('L1', 'L2', 'L3'):
        c[off_u[l]:off_u[l] + nu[l]] = W[l]
    price = {}
    if len(ex):
        price = dict(zip(quotes.family_cd, quotes.usd_per_unit))
        c[off_e:] = ex.family_cd.map(price).values

    rows, cols, vals, b = [], [], [], []
    # hub-item supply rows
    rows += list(r.g.values); cols += list(range(n)); vals += [1.0] * n
    if len(ex):
        rows += list(ex.g.values); cols += list(range(off_e, nv)); vals += [-1.0] * len(ex)
    b += list(hi.units_in.values.astype(float))
    m = len(hi)
    # quote rows
    if len(ex):
        for f, q in zip(quotes.family_cd, quotes.units):
            idx = np.flatnonzero(ex.family_cd.values == f)
            rows += [m] * len(idx); cols += list(off_e + idx); vals += [1.0] * len(idx); b.append(float(q)); m += 1
    # shortfall rows: -x_j - u_j <= -gap_j
    for l in ('L1', 'L2', 'L3'):
        j = uidx[l]
        rr = m + np.arange(len(j))
        rows += list(rr) + list(rr); cols += list(j) + list(off_u[l] + np.arange(len(j)))
        vals += [-1.0] * (2 * len(j)); b += list(-gaps[l][j]); m += len(j)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(m, nv))
    b = np.asarray(b)
    res = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method='highs')
    np.savez_compressed(OUT / f'lp_{tag}.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr,
                        A_shape=np.array(A.shape), b_ub=b, lb=np.zeros(nv), ub=np.full(nv, np.inf),
                        integrality=np.zeros(nv, dtype=np.int8),
                        backend=np.array(f'SciPy {scipy.__version__} linprog HiGHS, CPU control for cuOpt LP (arrays ready for cuOpt)'),
                        x_index=r[['site_id', 'item_id', 'hub_id']].values, e_index=ex[['hub_id', 'item_id']].values if len(ex) else np.zeros((0, 2)))
    info = {'tag': tag, 'status': int(res.status), 'message': res.message, 'objective': float(res.fun) if res.status == 0 else None,
            'n_vars': int(nv), 'n_rows': int(m), 'nnz': int(A.nnz), 'solver': f'SciPy {scipy.__version__} linprog HiGHS, CPU control for cuOpt LP',
            'arrays': f'outputs/lp_{tag}.npz (c, CSR A_ub, b_ub, bounds, integrality=0: continuous relaxation)'}
    if res.status != 0:
        return info, None, None
    xv = res.x
    # independent feasibility check
    viol = float(np.max(A @ xv - b)) if m else 0.0
    info['max_constraint_violation'] = viol
    info['shortfall_by_level'] = {l: float(xv[off_u[l]:off_u[l] + nu[l]].sum()) for l in ('L1', 'L2', 'L3')}
    e = ex.copy()
    if len(ex):
        e['units'] = np.round(xv[off_e:], 6)
        e = e[e.units > 1e-6]
        info['expedite_units'] = e.groupby('family_cd').units.sum().round(3).to_dict()
        info['expedite_cost_usd'] = float((e.units * e.family_cd.map(price)).sum())
    x = r[['site_id', 'item_id', 'hub_id']].copy()
    x['units_lp'] = xv[:n]
    return info, x, e


def objective(cov, levels_df):
    """Lexicographic objective value of an integer allocation evaluated on the same levels."""
    d = cov.merge(levels_df, on=['site_id', 'item_id'], how='left')
    avail = d.stock + d.units
    return {l: float(np.clip(d[l] - avail, 0, None).sum()) for l in ('L1', 'L2', 'L3')}
