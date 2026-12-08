# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation library shared by q4/q5: inputs, current equal-split rule, proposed priority waterfall, LP certificate
(SciPy HiGHS = CPU control for cuOpt), and coverage evaluation. All joins are by (hub_id, item_id) / (site_id, item_id)."""
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from common import OUT, con, q

W_PRIO, W_FIRM, W_FCST = 1000.0, 100.0, 1.0


def load_base():
    c = con()
    site = q('select site_id, hub_id from dim_site', c)
    item = q('select item_id, family_cd from dim_item', c)
    stock = pd.read_parquet(OUT / 'q1_usable_stock.parquet')
    firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
    fc = pd.read_parquet(OUT / 'q4_forecast.parquet')[['site_id', 'item_id', 'fcst_used', 'p90', 'base_fcst']]
    # universe = carried site-items (fcst row) plus any site-item with firm due demand
    keys = pd.concat([fc[['site_id', 'item_id']], firm[['site_id', 'item_id']]]).drop_duplicates()
    d = keys.merge(site, on='site_id').merge(item, on='item_id')
    d = d.merge(stock, how='left').merge(firm, how='left').merge(fc, how='left')
    d['carried'] = d.fcst_used.notna()
    d = d.fillna({'usable_ea': 0, 'firm_ea': 0, 'firm_prio_ea': 0, 'fcst_used': 0, 'p90': 0, 'base_fcst': 0})
    d['firm_oth_ea'] = d.firm_ea - d.firm_prio_ea
    return d.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)


def needs(d, fcst_col='fcst_used'):
    u = d.usable_ea.values
    n1 = np.maximum(0, d.firm_prio_ea.values - u); u1 = np.maximum(0, u - d.firm_prio_ea.values)
    n2 = np.maximum(0, d.firm_oth_ea.values - u1); u2 = np.maximum(0, u1 - d.firm_oth_ea.values)
    n3 = np.maximum(0, np.round(d[fcst_col].values) - u2)
    n3 = np.where(d.carried.values, n3, 0)
    return n1, n2, n3


def _lr_int(frac, grp, target):
    """largest-remainder integerization of nonnegative frac so each group sums to integer target[g]."""
    fl = np.floor(frac + 1e-9)
    rem = frac - fl
    short = target - np.bincount(grp, fl, minlength=len(target))
    order = np.lexsort((-rem, grp))
    rank = np.empty(len(frac), int)
    g_sorted = grp[order]
    starts = np.searchsorted(g_sorted, np.arange(len(target)))
    rank[order] = np.arange(len(frac)) - starts[g_sorted]
    return (fl + (rank < short[grp])).astype(np.int64)


def supply_by_hub_item(asn, col='qty_rev'):
    return asn[asn.by_cutoff].groupby(['hub_id', 'item_id'], as_index=False)[col].sum().rename(columns={col: 'supply'})


def attach_groups(d, sup):
    s = d[d.carried].merge(sup, on=['hub_id', 'item_id'], how='inner')
    s = s[s.supply > 0].sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    s['g'] = s.groupby(['hub_id', 'item_id']).ngroup()
    return s


def current_rule(d, sup):
    s = attach_groups(d, sup)
    n = s.groupby('g').site_id.transform('size').values
    rank = s.groupby('g').cumcount().values
    S = s.supply.values
    s['units'] = (S // n + (rank < (S - (S // n) * n))).astype(int)
    return s


def waterfall(d, sup, fcst_col='fcst_used'):
    s = attach_groups(d, sup)
    n1, n2, n3 = needs(s, fcst_col)
    g = s.g.values; G = g.max() + 1
    S = s.groupby('g').supply.first().values.astype(float)
    alloc = np.zeros(len(s), np.int64)
    left = S.copy()
    tiers = []
    for n in (n1, n2, n3):
        N = np.bincount(g, n, minlength=G)
        take = np.minimum(left, N)
        frac = np.where(N[g] > 0, n * take[g] / np.where(N[g] > 0, N[g], 1), 0)
        a = _lr_int(frac, g, take.astype(np.int64))
        alloc += a; tiers.append(a); left = left - take
    # remainder: pro-rata to forecast (equal if a group has zero forecast)
    f = np.maximum(s[fcst_col].values, 0)
    F = np.bincount(g, f, minlength=G)
    cnt = np.bincount(g, minlength=G)
    frac = np.where(F[g] > 0, f * left[g] / np.where(F[g] > 0, F[g], 1), left[g] / cnt[g])
    a = _lr_int(frac, g, left.astype(np.int64))
    alloc += a
    s['units'] = alloc
    s['units_tier_prio'], s['units_tier_firm'], s['units_tier_fcst'] = tiers
    s['units_remainder'] = a
    s['n1'], s['n2'], s['n3'] = n1, n2, n3
    return s


def lp_certificate(s, fcst_col='fcst_used', save=None):
    """max sum 1000*y1+100*y2+1*y3 s.t. y1+y2+y3 <= x, sum_g x = S_g, 0<=yk<=nk, x>=0. HiGHS (CPU control for cuOpt)."""
    n1, n2, n3 = needs(s, fcst_col)
    m = len(s); g = s.g.values; G = g.max() + 1
    # variable order: x(0..m-1), y1, y2, y3
    cobj = np.concatenate([np.zeros(m), -W_PRIO * np.ones(m), -W_FIRM * np.ones(m), -W_FCST * np.ones(m)])
    r = np.arange(m)
    A_ub = coo_matrix((np.concatenate([-np.ones(m), np.ones(3 * m)]),
                       (np.concatenate([r, r, r, r]), np.concatenate([r, m + r, 2 * m + r, 3 * m + r]))), shape=(m, 4 * m)).tocsr()
    b_ub = np.zeros(m)
    A_eq = coo_matrix((np.ones(m), (g, r)), shape=(G, 4 * m)).tocsr()
    b_eq = s.groupby('g').supply.first().values.astype(float)
    bounds = np.column_stack([np.zeros(4 * m), np.concatenate([np.full(m, np.inf), n1, n2, n3])])
    res = linprog(cobj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    if save:
        np.savez_compressed(OUT / save, c=cobj, A_ub_data=A_ub.data, A_ub_indices=A_ub.indices, A_ub_indptr=A_ub.indptr,
                            A_ub_shape=A_ub.shape, b_ub=b_ub, A_eq_data=A_eq.data, A_eq_indices=A_eq.indices,
                            A_eq_indptr=A_eq.indptr, A_eq_shape=A_eq.shape, b_eq=b_eq, lb=bounds[:, 0], ub=bounds[:, 1],
                            integrality=np.zeros(4 * m, np.int8), sense='minimize',
                            var_keys=np.array([f'{k}:{a}:{b}' for k in ('x', 'y1', 'y2', 'y3') for a, b in zip(s.site_id, s.item_id)]))
    x = res.x[:m] if res.status == 0 else None
    return dict(status=int(res.status), message=res.message, objective=float(res.fun) if res.status == 0 else None,
                n_vars=4 * m, n_rows=m + G, solver=f'scipy {scipy.__version__} linprog(method="highs"), CPU control for cuOpt'), x


def weighted_obj(s, units, fcst_col='fcst_used'):
    n1, n2, n3 = needs(s, fcst_col)
    a = units.astype(float)
    y1 = np.minimum(a, n1); y2 = np.minimum(a - y1, n2); y3 = np.minimum(a - y1 - y2, n3)
    return -(W_PRIO * y1.sum() + W_FIRM * y2.sum() + W_FCST * y3.sum())


def evaluate(d, alloc, fcst_col='fcst_used'):
    """Coverage of firm due (priority + other) and next-week forecast from usable stock + allocation."""
    e = d.merge(alloc[['site_id', 'item_id', 'units']], how='left', on=['site_id', 'item_id']).fillna({'units': 0})
    avail = e.usable_ea + e.units
    cp = np.minimum(e.firm_prio_ea, avail); r = avail - cp
    co = np.minimum(e.firm_oth_ea, r); r = r - co
    cf = np.minimum(e[fcst_col].round(), r)
    e['covered_prio'], e['covered_oth'], e['covered_fcst'] = cp, co, cf
    e['short_firm'] = e.firm_ea - cp - co
    tot = dict(firm_due=int(e.firm_ea.sum()), firm_covered=int((cp + co).sum()), firm_short=int(e.short_firm.sum()),
               firm_fill=round(float((cp + co).sum() / e.firm_ea.sum()), 4),
               prio_due=int(e.firm_prio_ea.sum()), prio_covered=int(cp.sum()),
               fcst_wk1102=int(e[fcst_col].round().sum()), fcst_covered_after_firm=int(cf.sum()),
               site_items_short=int((e.short_firm > 0).sum()), sites_short=int(e.loc[e.short_firm > 0, 'site_id'].nunique()),
               allocated_units=int(alloc.units.sum()))
    return tot, e
