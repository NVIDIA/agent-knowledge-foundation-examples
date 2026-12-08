# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared allocation/evaluation logic (pandas API; runs unchanged under cudf.pandas)."""
import numpy as np
import pandas as pd
from common import sql, OUT

CURRENT_PLAN_ID = None


def current_plan():
    """SOP-114: current plan = highest version with status REL (WIP = draft, ARC = archived)."""
    p = sql('select * from alloc_plan')
    rel = p[p.status_cd == 'REL'].sort_values('version')
    return p, int(rel.iloc[-1].plan_id)


def site_needs(stock, firm, fcst=None):
    """Site-item needs, netting usable stock against priority firm, then other firm, then forecast."""
    f = firm.assign(prio=firm.priority_contract.astype(bool))
    g = (f.pivot_table(index=['site_id', 'item_id'], columns='prio', values='qty_ord', aggfunc='sum', fill_value=0)
         .rename(columns={True: 'firm_prio', False: 'firm_other'}).reset_index())
    for c in ('firm_prio', 'firm_other'):
        if c not in g: g[c] = 0
    keys = g[['site_id', 'item_id']]
    if fcst is not None:
        keys = pd.concat([keys, fcst[['site_id', 'item_id']]]).drop_duplicates()
    n = keys.merge(g, on=['site_id', 'item_id'], how='left').merge(stock, on=['site_id', 'item_id'], how='left')
    if fcst is not None:
        n = n.merge(fcst[['site_id', 'item_id', 'fcst']], on=['site_id', 'item_id'], how='left')
    else:
        n['fcst'] = 0
    n = n.fillna({'firm_prio': 0, 'firm_other': 0, 'usable_ea': 0, 'fcst': 0})
    n['fcst'] = n.fcst.round()  # integer units
    s = n.usable_ea
    n['need_prio'] = (n.firm_prio - s).clip(lower=0); s = (s - n.firm_prio).clip(lower=0)
    n['need_firm'] = (n.firm_other - s).clip(lower=0); s = (s - n.firm_other).clip(lower=0)
    n['need_fcst'] = (n.fcst - s).clip(lower=0)
    return n


def evaluate(alloc, needs, site, item):
    """alloc: site_id,item_id,units. Fill tiers in order prio firm -> other firm -> forecast at each site-item."""
    m = needs.merge(alloc.groupby(['site_id', 'item_id'], as_index=False).units.sum(), on=['site_id', 'item_id'], how='left')
    m['units'] = m.units.fillna(0)
    a = m.units
    m['got_prio'] = np.minimum(a, m.need_prio); a = a - m.got_prio
    m['got_firm'] = np.minimum(a, m.need_firm); a = a - m.got_firm
    m['got_fcst'] = np.minimum(a, m.need_fcst); a = a - m.got_fcst
    m['excess'] = a
    m['short_prio'] = m.need_prio - m.got_prio
    m['short_firm'] = m.need_firm - m.got_firm
    m['short_fcst'] = m.need_fcst - m.got_fcst
    m = m.merge(site, on='site_id', how='left').merge(item[['item_id', 'family_cd']], on='item_id', how='left')
    return m


def metrics(ev):
    fp, fo = ev.firm_prio.sum(), ev.firm_other.sum()
    sp, sf, sc = ev.short_prio.sum(), ev.short_firm.sum(), ev.short_fcst.sum()
    firm_short_sites = ev.loc[(ev.short_prio + ev.short_firm) > 0, 'site_id'].nunique()
    return dict(firm_due_units=int(fp + fo), firm_short_units=int(sp + sf), firm_fill_pct=round(100 * (1 - (sp + sf) / (fp + fo)), 3),
                priority_firm_units=int(fp), priority_short_units=int(sp),
                priority_fill_pct=round(100 * (1 - sp / fp), 2) if fp else None,
                sites_with_firm_short=int(firm_short_sites), site_items_with_firm_short=int(((ev.short_prio + ev.short_firm) > 0).sum()),
                fcst_units=int(ev.fcst.sum()), fcst_net_need=int(ev.need_fcst.sum()), fcst_short_units=int(sc),
                fcst_net_need_fill_pct=round(100 * (1 - sc / ev.need_fcst.sum()), 3) if ev.need_fcst.sum() else None,
                allocated_units_at_need_site_items=int(ev.units.sum()), excess_over_need_units=int(ev.excess.sum()))


def round_shares(df, group, weight, total):
    """Integer split of `total` (per group) proportional to `weight`, largest remainder; deterministic tie-break."""
    d = df.copy()
    wsum = d.groupby(group)[weight].transform('sum')
    raw = np.where(wsum > 0, d[weight] / wsum.where(wsum > 0, 1) * d[total], 0.0)
    d['_fl'] = np.floor(raw + 1e-9); d['_rem'] = raw - d._fl
    left = (d.groupby(group)[total].transform('first') - d.groupby(group)._fl.transform('sum')).round().astype(int)
    d['_left'] = left.where(wsum > 0, 0)
    d = d.sort_values(group + ['_rem', 'site_id'], ascending=[True] * len(group) + [False, True])
    d['_rk'] = d.groupby(group).cumcount()
    d['alloc'] = (d._fl + (d._rk < d._left).astype(int)).astype(int)
    return d.drop(columns=['_fl', '_rem', '_rk', '_left']).sort_index()


TIERS = [('need_prio', 100.0), ('need_firm', 10.0), ('need_fcst', 1.0)]


def tier_lp(N, S, extra_supply=None, save=None):
    """LP (cuOpt-shaped): per hub-item g and tier t, fill fraction f[g,t] in [0,1];
    sum_t N[g,t] f[g,t] <= S[g] (+ e[g] if expedite);  max sum_t w_t N[g,t] f[g,t].
    extra_supply: dict(eligible=bool array over g, total=units, cost=per-unit) adds variables e[g] >= 0 with sum e <= total.
    Solved with SciPy HiGHS as CPU control for cuOpt. Returns (fills [G,3], e or None, info)."""
    import scipy.sparse as sp
    from scipy.optimize import linprog
    G = N.shape[0]; w = np.array([t[1] for t in TIERS])
    c = -(N * w).ravel()
    rows = np.repeat(np.arange(G), 3); cols = np.arange(3 * G)
    A = sp.csr_matrix((N.ravel(), (rows, cols)), shape=(G, 3 * G))
    b = S.astype(float).copy(); bounds = [(0, 1)] * (3 * G)
    ne = 0
    if extra_supply is not None:
        el = np.flatnonzero(extra_supply['eligible']); ne = len(el)
        A = sp.hstack([A, sp.csr_matrix((-np.ones(ne), (el, np.arange(ne))), shape=(G, ne))])
        A = sp.vstack([A, sp.csr_matrix((np.ones(ne), (np.zeros(ne, int), 3 * G + np.arange(ne))), shape=(1, 3 * G + ne))]).tocsr()
        b = np.append(b, extra_supply['total'])
        c = np.append(c, np.full(ne, 1e-3))   # tiny tie-break: do not place expedite units that add no service
        bounds += [(0, None)] * ne
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if save:
        np.savez_compressed(save, c=c, A_data=A.tocsr().data, A_indices=A.tocsr().indices, A_indptr=A.tocsr().indptr, A_shape=A.shape,
                            b_ub=b, lb=np.array([lo for lo, _ in bounds], float), ub=np.array([np.inf if hi is None else hi for _, hi in bounds], float),
                            integrality=np.zeros(len(c), int), sense='minimize')
    info = dict(status=int(res.status), message=res.message, objective=float(res.fun) if res.x is not None else None,
                n_vars=int(A.shape[1]), n_cons=int(A.shape[0]))
    if res.status != 0:
        return None, None, info
    x = res.x
    fills = x[:3 * G].reshape(G, 3)
    e = x[3 * G:] if ne else None
    # independent feasibility check
    used = (fills * N).sum(1)
    cap = S + (np.bincount(el, weights=e, minlength=G) if ne else 0)
    info['max_capacity_violation'] = float(np.max(used - cap))
    info['bounds_ok'] = bool((fills > -1e-9).all() and (fills < 1 + 1e-9).all())
    return fills, (np.bincount(el, weights=e, minlength=G) if ne else None), info


def greedy_tiers(N, S):
    """Closed-form lexicographic fill (reference check for the LP)."""
    rem = S.astype(float).copy(); A = np.zeros_like(N, dtype=float)
    for t in range(3):
        A[:, t] = np.minimum(N[:, t], rem); rem -= A[:, t]
    return A, rem


def build_allocation(supply, needs, site, prepos_weight=None, lp_save=None, extra=None):
    """supply: hub_id,item_id,qty (units arriving). needs: site_needs() output (+ optional fcst_wk2 col for pre-positioning).
    Returns (alloc df site_id,item_id,units,tier columns), hub-item table, lp info."""
    n = needs.merge(site[['site_id', 'hub_id']], on='site_id')
    sup = supply.groupby(['hub_id', 'item_id'], as_index=False).qty.sum()
    agg = n.groupby(['hub_id', 'item_id'], as_index=False)[[t for t, _ in TIERS]].sum()
    hi = sup.merge(agg, on=['hub_id', 'item_id'], how='outer').fillna(0)
    if extra is not None:
        hi = hi.merge(extra['eligible_keys'].assign(_el=True), on=['hub_id', 'item_id'], how='left')
        hi['_el'] = hi['_el'].notna()
    hi = hi.sort_values(['hub_id', 'item_id']).reset_index(drop=True)
    N = hi[[t for t, _ in TIERS]].to_numpy(float); S = hi.qty.to_numpy(float)
    ex = None if extra is None else dict(eligible=hi._el.to_numpy(bool), total=extra['total'])
    fills, e, info = tier_lp(N, S, ex, save=lp_save)
    if fills is None:
        raise RuntimeError(f'LP failed: {info}')
    hi['expedite'] = np.round(e) if e is not None else 0
    S2 = S + hi.expedite.to_numpy()
    ref, _ = greedy_tiers(N, S2)
    lpA = fills * N
    info['max_abs_diff_lp_vs_greedy_units'] = float(np.abs(lpA - ref).max())
    # integer tier allotments from greedy on (integer) supply, which the LP reproduces
    for j, (t, _) in enumerate(TIERS):
        hi['A_' + t] = ref[:, j].round().astype(int)
    hi['supply_total'] = S2
    hi['leftover'] = (S2 - hi[['A_' + t for t, _ in TIERS]].sum(1)).astype(int)
    parts = []
    for t, _ in TIERS:
        d = n[n[t] > 0][['site_id', 'item_id', 'hub_id', t]].merge(hi[['hub_id', 'item_id', 'A_' + t]], on=['hub_id', 'item_id'])
        d = round_shares(d, ['hub_id', 'item_id'], t, 'A_' + t)
        assert (d.alloc <= d[t] + 1e-9).all()
        parts.append(d[['site_id', 'item_id', 'alloc']].assign(tier=t))
    # leftover: pre-position pro-rata to next-week forecast at carrying sites (beyond need; advisory)
    if prepos_weight is not None:
        d = n[['site_id', 'item_id', 'hub_id']].merge(prepos_weight, on=['site_id', 'item_id'])
        d = d[d.w > 0].merge(hi[['hub_id', 'item_id', 'leftover']], on=['hub_id', 'item_id'])
        d = round_shares(d, ['hub_id', 'item_id'], 'w', 'leftover')
        parts.append(d[['site_id', 'item_id', 'alloc']].assign(tier='prepos_wk2'))
    long = pd.concat(parts)
    alloc = long.pivot_table(index=['site_id', 'item_id'], columns='tier', values='alloc', aggfunc='sum', fill_value=0).reset_index()
    alloc['units'] = alloc[[c for c in alloc.columns if c not in ('site_id', 'item_id')]].sum(1)
    alloc = alloc[alloc.units > 0]
    # hub-items with leftover but no carrying site -> held at hub
    placed = alloc.merge(site[['site_id', 'hub_id']], on='site_id').groupby(['hub_id', 'item_id']).units.sum()
    hi = hi.merge(placed.rename('placed').reset_index(), on=['hub_id', 'item_id'], how='left').fillna({'placed': 0})
    hi['held_at_hub'] = hi.supply_total - hi.placed
    assert (hi.held_at_hub >= -1e-6).all(), 'over-allocation'
    return alloc, hi, info
