# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation engine shared by Q4 (base) and Q5 (scenarios).

Needs per site-item (units, EA), all computed on the same assumptions:
  n1 priority firm  = max(0, Fp - U)                      Fp = firm due units of priority customers (served first)
  n2 other firm     = max(0, F - U) - n1                   F  = all firm due units (R/STD, req_dt <= 2026-11-02)
  n3 advisory       = max(0, D2 - P),  P = max(0, U - max(F, D1))
                      D1/D2 = model forecast weeks 2026-10-26 / 2026-11-02 (firm orders assumed part of the same
                      demand stream, so not added on top); P = usable stock projected to remain at need-by.
Policy 'proposed': per hub-item, fill n1, then n2, then n3; the binding tier is rationed pro rata to need; any
  units left after n3 go pro rata to D2 (cover for the following week), else to the current plan shares.
Policy 'current_rules': released plan v3 quantities, scaled pro rata to what actually arrives at each hub-item.
LP check (scipy HiGHS, CPU control for cuOpt): max sum w_t x_kt  s.t. per hub-item sum_k,t x_kt + hold_h - e_h = S_h,
  sum_{h in family} e_h <= Q_f (valid expedite quotes), 0 <= x_kt <= n_kt; w = (10000, 100, 1), e costs 0.01.
"""
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

W = {1: 10000.0, 2: 100.0, 3: 1.0}
EXP_EPS = 0.01
LP_BACKEND = f'scipy {scipy.__version__} linprog(method=highs), CPU control for cuOpt LP'


def needs_table(firm, stock, fc, site, item):
    k = pd.concat([fc[['site_id', 'item_id']], firm[['site_id', 'item_id']]]).drop_duplicates()
    d = (k.merge(firm, on=['site_id', 'item_id'], how='left').merge(stock, on=['site_id', 'item_id'], how='left')
         .merge(fc[['site_id', 'item_id', 'fc_2026-10-26', 'fc_2026-11-02', 'supported']], on=['site_id', 'item_id'], how='left')
         .merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id'))
    d = d.fillna({'firm_units': 0, 'prio_units': 0, 'usable_ea': 0, 'fc_2026-10-26': 0, 'fc_2026-11-02': 0, 'supported': False})
    F, Fp, U = d.firm_units, d.prio_units, d.usable_ea
    d['n1'] = (Fp - U).clip(lower=0)
    d['n2'] = (F - U).clip(lower=0) - d.n1
    P = (U - np.maximum(F, np.round(d['fc_2026-10-26']))).clip(lower=0)
    d['proj_stock_needby'] = P
    d['n3'] = (np.round(d['fc_2026-11-02']) - P).clip(lower=0)
    return d.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)


def _lr_split(total, weights, ids):
    """Largest-remainder integer split of `total` proportional to weights (ties by site_id)."""
    w = np.asarray(weights, float)
    if total <= 0 or w.sum() <= 0:
        return np.zeros(len(w), int)
    raw = total * w / w.sum()
    base = np.floor(raw + 1e-9).astype(int)
    left = int(round(total - base.sum()))
    order = np.lexsort((ids, -(raw - base)))
    base[order[:left]] += 1
    return base


def allocate_proposed(need, supply, plan_share=None):
    """need: needs_table rows; supply: DataFrame hub_id,item_id,S. Returns per site-item allocation with tier split."""
    d = need.merge(supply, on=['hub_id', 'item_id'], how='inner')
    if plan_share is not None:
        d = d.merge(plan_share, on=['site_id', 'item_id'], how='left').fillna({'qty_alloc': 0})
    else:
        d['qty_alloc'] = 0
    out = []
    for (h, i), g in d.groupby(['hub_id', 'item_id'], sort=True):
        S = int(g.S.iloc[0]); ids = g.site_id.to_numpy()
        a = {t: np.zeros(len(g), int) for t in (1, 2, 3, 4)}
        for t in (1, 2, 3):
            n = g[f'n{t}'].to_numpy().astype(int)
            if S <= 0:
                break
            if n.sum() <= S:
                a[t] = n; S -= int(n.sum())
            else:
                a[t] = _lr_split(S, n, ids); S = 0
        if S > 0:
            wts = g['fc_2026-11-02'].to_numpy() if g['fc_2026-11-02'].sum() > 0 else g.qty_alloc.to_numpy()
            if wts.sum() > 0:
                a[4] = _lr_split(S, wts, ids); S = 0
        gg = g[['site_id', 'item_id', 'hub_id', 'family_cd']].copy()
        for t in (1, 2, 3, 4):
            gg[f'a{t}'] = a[t]
        gg['units'] = gg[['a1', 'a2', 'a3', 'a4']].sum(1)
        gg['held_at_hub'] = 0
        if S > 0:  # no site carries/needs the item: units stay at hub, recorded on first row only for reconciliation
            gg.iloc[0, gg.columns.get_loc('held_at_hub')] = S
        out.append(gg)
    return pd.concat(out, ignore_index=True)


def allocate_current(plan, supply):
    """Released plan quantities scaled pro rata to arrivals per hub-item (largest remainder)."""
    d = plan[['site_id', 'item_id', 'hub_id', 'qty_alloc']].merge(supply, on=['hub_id', 'item_id'], how='left').fillna({'S': 0})
    d = d.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    units = np.zeros(len(d), int)
    for (_, _), idx in d.groupby(['hub_id', 'item_id']).indices.items():
        units[idx] = _lr_split(int(d.S.iloc[idx[0]]), d.qty_alloc.to_numpy()[idx], d.site_id.to_numpy()[idx])
    d['units'] = units
    return d[['site_id', 'item_id', 'hub_id', 'units']]


def evaluate(need, alloc):
    """Score an allocation against the same needs: firm coverage (priority first), advisory fill, surplus."""
    e = need.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    a = e.units
    c1 = np.minimum(e.n1, a); r = a - c1
    c2 = np.minimum(e.n2, r); r = r - c2
    c3 = np.minimum(e.n3, r); r = r - c3
    F = e.firm_units
    firm_cov = np.minimum(F, e.usable_ea + a)
    prio_cov = np.minimum(e.prio_units, e.usable_ea + a)
    res = {'units_allocated': int(a.sum()), 'firm_units': int(F.sum()), 'firm_covered': int(firm_cov.sum()),
           'firm_coverage': round(float(firm_cov.sum() / F.sum()), 4), 'firm_short': int((F - firm_cov).sum()),
           'priority_units': int(e.prio_units.sum()), 'priority_covered': int(prio_cov.sum()),
           'priority_short': int((e.prio_units - prio_cov).sum()),
           'priority_lines_short_site_items': int(((e.prio_units - prio_cov) > 0).sum()),
           'firm_need_from_supply': int((e.n1 + e.n2).sum()), 'firm_need_met_by_alloc': int((c1 + c2).sum()),
           'advisory_need_units': int(e.n3.sum()), 'advisory_need_met': int(c3.sum()),
           'advisory_fill': round(float(c3.sum() / e.n3.sum()), 4) if e.n3.sum() else None,
           'units_beyond_stated_need': int(r.sum()), 'site_items_with_alloc': int((a > 0).sum())}
    e = e.assign(c_firm=c1 + c2, c_adv=c3, beyond=r, firm_short=F - firm_cov)
    return res, e


def lp_check(need, supply, expedite=None, save_prefix=None):
    """Joint LP over all hub-items (+ optional expedite placement). Returns tier totals per hub-item and e_h."""
    expedite = expedite or {}
    hubs_items = pd.concat([supply[['hub_id', 'item_id']], need.loc[need.family_cd.isin(expedite.keys()), ['hub_id', 'item_id']]]).drop_duplicates()
    hubs_items = hubs_items.merge(supply, how='left', on=['hub_id', 'item_id']).fillna({'S': 0}).sort_values(['hub_id', 'item_id']).reset_index(drop=True)
    hubs_items['row'] = np.arange(len(hubs_items))
    nd = need.merge(hubs_items[['hub_id', 'item_id', 'row']], on=['hub_id', 'item_id'])
    cols_c, ub, rows, colsA, vals, tag = [], [], [], [], [], []
    j = 0
    for t in (1, 2, 3):
        n = nd[f'n{t}'].to_numpy(); m = n > 0
        r = nd.row.to_numpy()[m]; k = np.arange(m.sum()) + j
        rows += r.tolist(); colsA += k.tolist(); vals += [1.0] * len(k)
        cols_c += [-W[t]] * len(k); ub += n[m].tolist(); tag += [('x', t, i) for i in np.flatnonzero(m)]; j += len(k)
    # hold variables
    k = np.arange(len(hubs_items)) + j
    rows += hubs_items.row.tolist(); colsA += k.tolist(); vals += [1.0] * len(k); cols_c += [0.0] * len(k); ub += [None] * len(k)
    tag += [('hold', 0, i) for i in range(len(hubs_items))]; j += len(k)
    fam_rows = []
    ehi = hubs_items.merge(need[['item_id', 'family_cd']].drop_duplicates(), on='item_id', how='left')
    for f, q in expedite.items():
        m = np.flatnonzero(ehi.family_cd.to_numpy() == f)
        k = np.arange(len(m)) + j
        rows += hubs_items.row.to_numpy()[m].tolist(); colsA += k.tolist(); vals += [-1.0] * len(k)
        cols_c += [EXP_EPS] * len(k); ub += [None] * len(k); tag += [('e', f, i) for i in m]
        fam_rows.append((k, q)); j += len(k)
    nv = j
    A_eq = coo_matrix((vals, (rows, colsA)), shape=(len(hubs_items), nv)).tocsr()
    b_eq = hubs_items.S.to_numpy(float)
    if fam_rows:
        ar, ac = [], []
        for r, (k, q) in enumerate(fam_rows):
            ar += [r] * len(k); ac += k.tolist()
        A_ub = coo_matrix(([1.0] * len(ar), (ar, ac)), shape=(len(fam_rows), nv)).tocsr(); b_ub = np.array([q for _, q in fam_rows], float)
    else:
        A_ub, b_ub = None, None
    c = np.array(cols_c); bounds = [(0, u) for u in ub]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    info = {'status': int(res.status), 'message': res.message, 'objective_max': float(-res.fun) if res.x is not None else None,
            'n_vars': nv, 'n_eq': int(A_eq.shape[0]), 'n_ub': 0 if A_ub is None else int(A_ub.shape[0]), 'backend': LP_BACKEND}
    if save_prefix is not None:
        lo = np.zeros(nv); hi = np.array([np.inf if u is None else u for u in ub])
        np.savez_compressed(save_prefix, c=c, A_eq_data=A_eq.data, A_eq_indices=A_eq.indices, A_eq_indptr=A_eq.indptr, A_eq_shape=A_eq.shape, b_eq=b_eq,
                            A_ub_data=np.array([]) if A_ub is None else A_ub.data, A_ub_indices=np.array([]) if A_ub is None else A_ub.indices,
                            A_ub_indptr=np.array([]) if A_ub is None else A_ub.indptr, A_ub_shape=np.array([0, nv]) if A_ub is None else A_ub.shape,
                            b_ub=np.array([]) if b_ub is None else b_ub, lb=lo, ub=hi, integrality=np.zeros(nv, int), sense=np.array(['minimize']))
    if res.status != 0:
        return info, None, None
    x = res.x
    # independent feasibility check
    viol_eq = float(np.abs(A_eq @ x - b_eq).max())
    viol_ub = 0.0 if A_ub is None else float(max(0, (A_ub @ x - b_ub).max()))
    viol_b = float(max(0, max((x[i] - u) for i, u in enumerate(ub) if u is not None), -x.min()))
    info.update({'max_eq_violation': viol_eq, 'max_ub_violation': viol_ub, 'max_bound_violation': viol_b,
                 'fractional_vars': int((np.abs(x - np.round(x)) > 1e-6).sum())})
    tiers = pd.DataFrame({'kind': [t[0] for t in tag], 'tier': [t[1] for t in tag], 'idx': [t[2] for t in tag], 'x': x})
    xt = tiers[tiers.kind == 'x']
    xt = xt.assign(hub_id=nd.hub_id.to_numpy()[xt.idx], item_id=nd.item_id.to_numpy()[xt.idx])
    tier_tot = xt.groupby(['hub_id', 'item_id', 'tier']).x.sum().unstack(fill_value=0).reset_index()
    et = tiers[tiers.kind == 'e']
    e = pd.DataFrame({'hub_id': hubs_items.hub_id.to_numpy()[et.idx.astype(int)], 'item_id': hubs_items.item_id.to_numpy()[et.idx.astype(int)],
                      'family_cd': et.tier.to_numpy(), 'e': np.round(et.x.to_numpy())})
    return info, tier_tot, e[e.e > 0]
