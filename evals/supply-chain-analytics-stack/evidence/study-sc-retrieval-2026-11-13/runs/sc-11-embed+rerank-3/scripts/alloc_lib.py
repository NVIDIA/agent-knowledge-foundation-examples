# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation LP (HiGHS via SciPy, CPU control for cuOpt LP) and the current equal-split rule.

Decision grain: site x item. Each site draws only on its own hub's arriving units of that item.
Tiers (lexicographic through weights):
  p  priority-contract firm net need   (weight W_P per unit)
  f  other firm net need               (weight W_F per unit)
  z  per hub-item common fill ratio of discretionary (forecast) need, d >= z*D  (weight W_Z per hub-item)
  d  discretionary units                (epsilon weight)
  e  optional expedite units per hub-item of a quoted family (cost W_E per unit, bounded by quote quantity)
Units arriving beyond all needs are then shared pro rata to forecast (surplus, not need-driven)."""
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

W_P, W_F, W_Z, W_D, W_E = 1e4, 1e2, 1.0, 1e-3, 1.0
SOLVER = f'SciPy {scipy.__version__} linprog(method="highs"), CPU control for cuOpt LP'


def largest_remainder(df, qty, total, key=('hub_id', 'item_id')):
    """Integerize df[qty] within groups so each group's sum is min(floor(total), round(sum)); deterministic."""
    df = df.copy()
    df['_fl'] = np.floor(df[qty] + 1e-9)
    df['_fr'] = df[qty] - df._fl
    g = df.groupby(list(key))
    target = np.minimum(np.floor(g[total].transform('first') + 1e-9), np.round(g[qty].transform('sum')))
    extra = (target - g._fl.transform('sum')).clip(lower=0)
    df = df.sort_values(list(key) + ['_fr', 'site_id'], ascending=[True] * len(key) + [False, True])
    rank = df.groupby(list(key)).cumcount()
    df[qty + '_int'] = (df._fl + (rank < extra.loc[df.index]).astype(int)).astype(int)
    return df.drop(columns=['_fl', '_fr']).sort_index()


def solve(u, supply, expedite=None, save_arrays=None):
    """u: site-item rows with hub_id,item_id,site_id,family_cd,P,F,D,share_w. supply: hub_id,item_id,S.
    expedite: dict family -> max units (destination hub-item chosen by the model). Returns (alloc df, info)."""
    u = u.merge(supply, on=['hub_id', 'item_id'], how='left').fillna({'S': 0}).reset_index(drop=True)
    gkey = u.groupby(['hub_id', 'item_id']).ngroup().values
    G = gkey.max() + 1
    gdf = u.groupby(['hub_id', 'item_id'], as_index=False).agg(S=('S', 'first'), family_cd=('family_cd', 'first'), D=('D', 'sum'))
    n = len(u)
    fams = sorted(expedite) if expedite else []
    egroups = np.where(gdf.family_cd.isin(fams))[0] if fams else np.array([], dtype=int)
    ne = len(egroups)
    # column layout: p[n] f[n] d[n] z[G] e[ne]
    ip, iff, idd, iz, ie = 0, n, 2 * n, 3 * n, 3 * n + G
    nv = 3 * n + G + ne
    c = np.zeros(nv)
    c[ip:ip + n] = -W_P; c[iff:iff + n] = -W_F; c[idd:idd + n] = -W_D
    c[iz:iz + G] = -W_Z * (gdf.D.values > 0); c[ie:ie + ne] = W_E
    lb = np.zeros(nv)
    ub = np.concatenate([u.P.values, u.F.values, u.D.values, np.ones(G), np.full(ne, np.inf)]).astype(float)
    rows, cols, vals, rhs = [], [], [], []
    # supply rows: sum_k (p+f+d) - e_g <= S_g
    r = gkey
    for off in (ip, iff, idd):
        rows.append(r); cols.append(off + np.arange(n)); vals.append(np.ones(n))
    if ne:
        rows.append(egroups); cols.append(ie + np.arange(ne)); vals.append(-np.ones(ne))
    rhs.append(gdf.S.values.astype(float))
    nrow = G
    # fairness rows: z_g*D_k - d_k <= 0 for D_k > 0
    k = np.where(u.D.values > 0)[0]
    rr = nrow + np.arange(len(k))
    rows += [rr, rr]; cols += [iz + gkey[k], idd + k]; vals += [u.D.values[k].astype(float), -np.ones(len(k))]
    rhs.append(np.zeros(len(k))); nrow += len(k)
    # expedite budget rows per family
    for fam in fams:
        sel = np.where(gdf.family_cd.values[egroups] == fam)[0]
        rows.append(np.full(len(sel), nrow)); cols.append(ie + sel); vals.append(np.ones(len(sel)))
        rhs.append(np.array([float(expedite[fam])])); nrow += 1
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nrow, nv))
    b = np.concatenate(rhs)
    if save_arrays:
        sp.save_npz(save_arrays + '_A_ub.npz', A)
        np.savez(save_arrays + '_vectors.npz', c=c, b_ub=b, lb=lb, ub=ub, integrality=np.zeros(nv, dtype=int))
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method='highs')
    info = {'solver': SOLVER, 'status': int(res.status), 'message': res.message, 'objective': float(res.fun) if res.x is not None else None,
            'n_vars': int(nv), 'n_rows': int(nrow), 'nnz': int(A.nnz)}
    if res.status != 0:
        return None, info
    x = res.x
    u['p'] = x[ip:ip + n]; u['f'] = x[iff:iff + n]; u['d'] = x[idd:idd + n]
    gdf['z'] = x[iz:iz + G]; gdf['e'] = 0.0
    if ne:
        gdf.loc[egroups, 'e'] = x[ie:ie + ne]
    gdf['e'] = np.round(gdf.e)
    u = u.merge(gdf[['hub_id', 'item_id', 'e', 'z']], on=['hub_id', 'item_id'])
    u['S_tot'] = u.S + u.e
    # independent feasibility check on the continuous solution
    used = u.assign(t=u.p + u.f + u.d).groupby(['hub_id', 'item_id']).agg(t=('t', 'sum'), S=('S_tot', 'first'))
    info['max_supply_violation'] = float((used.t - used.S).max())
    info['bounds_ok'] = bool(((u.p <= u.P + 1e-6) & (u.f <= u.F + 1e-6) & (u.d <= u.D + 1e-6)).all() and (x >= -1e-6).all())
    # integerize needs-driven part, then share surplus pro rata to share_w
    u['need_alloc'] = u.p + u.f + u.d
    u = largest_remainder(u, 'need_alloc', 'S_tot')
    left = u.groupby(['hub_id', 'item_id']).need_alloc_int.transform('sum')
    u['rem'] = u.S_tot - left
    w = u.share_w.where(u.groupby(['hub_id', 'item_id']).share_w.transform('sum') > 0, 1.0)
    u['surplus_raw'] = u.rem * w / w.groupby([u.hub_id, u.item_id]).transform('sum')
    u = largest_remainder(u, 'surplus_raw', 'rem')
    u['units'] = u.need_alloc_int + u.surplus_raw_int
    chk = u.groupby(['hub_id', 'item_id']).agg(units=('units', 'sum'), S=('S_tot', 'first'))
    info['int_supply_violation_units'] = int((chk.units - chk.S).clip(lower=0).sum())
    info['int_unallocated_units'] = int((chk.S - chk.units).clip(lower=0).sum())
    return u, info


def equal_split(u, supply):
    """Current rule: each hub-item's arriving units split equally across the hub's stocking sites (largest remainder)."""
    u = u.merge(supply, on=['hub_id', 'item_id'], how='left').fillna({'S': 0}).sort_values(['hub_id', 'item_id', 'site_id']).copy()
    stock = u[u.stocking]
    n = stock.groupby(['hub_id', 'item_id']).site_id.transform('size')
    fl = (stock.S // n).astype(int)
    rank = stock.groupby(['hub_id', 'item_id']).cumcount()
    u['units'] = 0
    u.loc[stock.index, 'units'] = fl + (rank < (stock.S - fl * n)).astype(int)
    return u


def evaluate(u, label):
    """Firm coverage with usable stock + allocation; priority lines first; discretionary fill vs forecast need."""
    x = u.copy()
    avail = x.usable_ea + x.units
    pr_cov = np.minimum(x.firm_due_priority, avail)
    firm_cov = np.minimum(x.firm_due, avail)
    after_firm = (avail - x.firm_due).clip(lower=0)
    disc_cov = np.minimum(x.fcst_model, after_firm)
    short = x.firm_due - firm_cov
    return {'scenario_rule': label,
            'allocated_units': int(x.units.sum()),
            'firm_due': int(x.firm_due.sum()), 'firm_covered': int(firm_cov.sum()), 'firm_short': int(short.sum()),
            'firm_coverage': round(float(firm_cov.sum() / x.firm_due.sum()), 4),
            'priority_due': int(x.firm_due_priority.sum()), 'priority_covered': int(pr_cov.sum()),
            'site_items_short': int((short > 0).sum()), 'sites_short': int(x.loc[short > 0, 'site_id'].nunique()),
            'forecast_need_wk1': int(x.fcst_model.sum()), 'forecast_need_covered': int(disc_cov.sum()),
            'forecast_cover_ratio': round(float(disc_cov.sum() / max(x.fcst_model.sum(), 1)), 4),
            'units_to_site_items_without_firm_or_forecast_need': int(x.loc[(x.firm_due == 0) & (x.fcst_model == 0), 'units'].sum())}
