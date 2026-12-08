# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4 and Q5.

Decision: units x[s,i] of item i sent to site s from what arrives at the site's hub by 2026-11-01.
Tiers (lexicographic weights, approved priority order from contract amendments + SOP-114):
  T1 priority-one firm due orders net of usable stock   (weight 1e4)
  T2 other firm due orders net of remaining usable stock (weight 1e2)
  T3 advisory forecast for week of 2026-11-02 net of stock left after firm orders (weight 1)
  T4 advisory forecast for weeks of 2026-11-09..11-23 net of stock left after T1-T3 (weight 0.01)
  Anything still left stays at the hub (unallocated reserve).
Each tier need is split into K equal segments with slightly decreasing weight so that, inside a tier, shortage is
spread across sites in proportion to need (piecewise-linear fairness, no extra stakeholder weights invented).
Optional expedite: e[h,i] >= 0 extra units of a quoted family at a hub, sum over the family <= quoted units.
LP solved with SciPy HiGHS (CPU control for cuOpt); arrays saved as .npz for a cuOpt replay.
"""
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog
from common import *

TIER_W = {1: 1e4, 2: 1e2, 3: 1.0, 4: 1e-2}
K = 4


def build_needs(firm, usable, fcst, site, item):
    """Per site x item tier needs (EA)."""
    p1 = firm[firm.priority_one].groupby(['site_id', 'item_id']).qty_ord.sum().rename('p1_due')
    allf = firm.groupby(['site_id', 'item_id']).qty_ord.sum().rename('firm_due')
    n = pd.concat([p1, allf], axis=1).reset_index()
    n = n.merge(fcst[['site_id', 'item_id', 'fcst_used', 'fcst_wk2to4_used', 'fcst_method']], on=['site_id', 'item_id'], how='outer') \
         .merge(usable, on=['site_id', 'item_id'], how='left')
    n = n.fillna({'p1_due': 0, 'firm_due': 0, 'fcst_used': 0, 'fcst_wk2to4_used': 0, 'usable_ea': 0})
    n['n1'] = (n.p1_due - n.usable_ea).clip(lower=0)
    stock_left = (n.usable_ea - n.p1_due).clip(lower=0)
    n['n2'] = (n.firm_due - n.p1_due - stock_left).clip(lower=0)
    stock_left2 = (n.usable_ea - n.firm_due).clip(lower=0)
    n['n3'] = np.round((n.fcst_used - stock_left2).clip(lower=0))
    stock_left3 = (stock_left2 - n.fcst_used).clip(lower=0)
    n['n4'] = np.round((n.fcst_wk2to4_used - stock_left3).clip(lower=0))
    n = n.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
    return n


def solve(needs, supply, expedite=None, tag='base', save_arrays=True):
    """needs: site_id,item_id,hub_id,n1,n2,n3. supply: hub_id,item_id,supply. expedite: list of
    {'family': F, 'units': U, 'usd_per_unit': c} with item->family map in needs['family_cd']."""
    sup = supply[supply.supply > 0][['hub_id', 'item_id', 'supply']].reset_index(drop=True)
    hi_index = sup[['hub_id', 'item_id']].copy()
    expedite = expedite or []
    # hub-items that can receive expedited units: any hub x item of a quoted family with firm need there
    if expedite:
        fams = {e['family'] for e in expedite}
        cand = needs[needs.family_cd.isin(fams) & ((needs.n1 + needs.n2) > 0)][['hub_id', 'item_id', 'family_cd']].drop_duplicates()
        extra = cand.merge(sup[['hub_id', 'item_id']], on=['hub_id', 'item_id'], how='left', indicator=True)
        extra = extra[extra._merge == 'left_only'][['hub_id', 'item_id']]
        hi_index = pd.concat([hi_index, extra], ignore_index=True)
        sup = hi_index.merge(sup, on=['hub_id', 'item_id'], how='left').fillna({'supply': 0})
    hi_index['row'] = np.arange(len(hi_index))
    nd = needs.merge(hi_index, on=['hub_id', 'item_id'])
    # variables: (site-item, tier, segment)
    recs = []
    for t in (1, 2, 3, 4):
        col = f'n{t}'
        sub = nd[nd[col] > 0]
        for k in range(K):
            recs.append(pd.DataFrame({'site_id': sub.site_id.values, 'item_id': sub.item_id.values,
                                      'row': sub.row.values, 'tier': t, 'seg': k, 'ub': sub[col].values / K,
                                      'w': TIER_W[t] * (1 - 0.1 * k / K)}))
    v = pd.concat(recs, ignore_index=True)
    nx_ = len(v)
    nrow = len(hi_index)
    A = sp.csr_matrix((np.ones(nx_), (v.row.values, np.arange(nx_))), shape=(nrow, nx_))
    b = sup.supply.to_numpy().astype(float)
    c = -v.w.to_numpy()
    lb = np.zeros(nx_); ub = v.ub.to_numpy()
    ev = None
    if expedite:
        fam_of_item = needs[['item_id', 'family_cd']].drop_duplicates().set_index('item_id').family_cd
        ev = hi_index.copy(); ev['family_cd'] = fam_of_item.reindex(ev.item_id).values
        ev = ev[ev.family_cd.isin({e['family'] for e in expedite})].reset_index(drop=True)
        ne = len(ev)
        # supply rows: sum x - e <= asn supply
        Ae = sp.csr_matrix((-np.ones(ne), (ev.row.values, np.arange(ne))), shape=(nrow, ne))
        caps, cap_b = [], []
        for e in expedite:
            m = (ev.family_cd == e['family']).to_numpy().astype(float)
            caps.append(sp.csr_matrix(np.concatenate([np.zeros(nx_), m])[None, :])); cap_b.append(e['units'])
        A = sp.vstack([sp.hstack([A, Ae]), *caps]).tocsr()
        b = np.concatenate([b, cap_b])
        c = np.concatenate([c, np.full(ne, 1e-3)])  # tiny cost: expedite only when it fills a need
        lb = np.concatenate([lb, np.zeros(ne)]); ub = np.concatenate([ub, np.full(ne, np.inf)])
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method='highs')
    if save_arrays:
        np.savez_compressed(OUT / f'lp_{tag}.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr,
                            A_shape=np.array(A.shape), b_ub=b, lb=lb, ub=ub, integrality=np.zeros(len(c), dtype=np.int8),
                            sense=np.array('minimize c@x s.t. A x <= b_ub, lb <= x <= ub'),
                            backend=np.array(f'built with {backend()}; solved with scipy {scipy.__version__} HiGHS, CPU control for cuOpt'))
    status = {'tag': tag, 'status': int(res.status), 'message': res.message, 'objective': float(res.fun) if res.x is not None else None,
              'n_vars': int(len(c)), 'n_cons': int(A.shape[0]), 'solver': f'scipy {scipy.__version__} linprog(method=highs), CPU control for cuOpt'}
    if res.status != 0:
        return None, None, status
    xs = res.x[:nx_]
    v['x'] = xs
    alloc = v.groupby(['site_id', 'item_id', 'row'], as_index=False).x.sum()
    exp_out = None
    if expedite:
        ev['e'] = res.x[nx_:]
        exp_out = ev[ev.e > 1e-6].copy()
        add = ev.set_index('row').e
        b_eff = sup.supply.to_numpy() + add.reindex(range(nrow)).fillna(0).to_numpy()
    else:
        b_eff = sup.supply.to_numpy()
    # integer rounding: floor + largest remainder within each hub-item, capped by total need of that site-item
    alloc['units'] = np.floor(alloc.x + 1e-6)
    alloc['frac'] = alloc.x - alloc.units
    cap = nd.set_index(['site_id', 'item_id'])[['n1', 'n2', 'n3', 'n4']].sum(1)
    alloc['cap'] = cap.reindex(pd.MultiIndex.from_frame(alloc[['site_id', 'item_id']])).values
    left = pd.Series(np.floor(b_eff + 1e-6), index=range(nrow)) - alloc.groupby('row').units.sum().reindex(range(nrow)).fillna(0)
    alloc = alloc.sort_values(['row', 'frac'], ascending=[True, False])
    alloc['rank'] = alloc.groupby('row').cumcount()
    alloc['left'] = left.reindex(alloc.row).values
    bump = (alloc['rank'] < alloc.left) & (alloc.frac > 1e-6) & (alloc.units + 1 <= alloc.cap + 1e-6)
    alloc.loc[bump, 'units'] += 1
    alloc['units'] = alloc.units.astype(int)
    alloc = alloc.merge(hi_index[['row', 'hub_id']], on='row')
    # independent feasibility check
    used = alloc.groupby('row').units.sum().reindex(range(nrow)).fillna(0).to_numpy()
    status['check_supply_ok'] = bool((used <= np.floor(b_eff + 1e-6) + 1e-9).all())
    status['check_need_ok'] = bool((alloc.units <= alloc.cap + 1e-6).all())
    status['units_allocated'] = int(alloc.units.sum())
    status['supply_units'] = float(b_eff.sum())
    if exp_out is not None:
        status['expedite_units'] = float(exp_out.e.sum())
    return alloc[['site_id', 'item_id', 'hub_id', 'units']], exp_out, status


def evaluate(needs, alloc_units, label):
    """Coverage of tiers given a site x item allocation (column 'units')."""
    au = alloc_units[['site_id', 'item_id', 'units']].astype({'units': float})
    m = needs.merge(au, on=['site_id', 'item_id'], how='left').fillna({'units': 0.0})
    have = m.usable_ea + m.units
    p1_cov = np.minimum(m.p1_due, have)
    firm_cov = np.minimum(m.firm_due, have)
    fc_cov = np.minimum(m.fcst_used, (have - m.firm_due).clip(lower=0))
    fc4_cov = np.minimum(m.fcst_wk2to4_used, (have - m.firm_due - m.fcst_used).clip(lower=0))
    m['p1_short'] = m.p1_due - p1_cov; m['firm_short'] = m.firm_due - firm_cov; m['fcst_short'] = m.fcst_used - fc_cov
    m['fcst4_short'] = m.fcst_wk2to4_used - fc4_cov
    tot = {'label': label, 'p1_due': float(m.p1_due.sum()), 'p1_short': float(m.p1_short.sum()),
           'firm_due': float(m.firm_due.sum()), 'firm_short': float(m.firm_short.sum()),
           'fcst_wk1102': float(m.fcst_used.sum()), 'fcst_short': float(m.fcst_short.sum()),
           'fcst_wk1109_1123': float(m.fcst_wk2to4_used.sum()), 'fcst_wk1109_1123_short': float(m.fcst4_short.sum()),
           'units_allocated': float(m.units.sum()),
           'p1_fill': float(1 - m.p1_short.sum() / m.p1_due.sum()), 'firm_fill': float(1 - m.firm_short.sum() / m.firm_due.sum()),
           'fcst_fill_after_firm': float(1 - m.fcst_short.sum() / m.fcst_used.sum()),
           'fcst_wk1109_1123_fill': float(1 - m.fcst4_short.sum() / m.fcst_wk2to4_used.sum()),
           'sites_firm_short': int((m.groupby('site_id').firm_short.sum() > 0).sum()),
           'sites_p1_short': int((m.groupby('site_id').p1_short.sum() > 0).sum())}
    return tot, m


def current_rules(rel, supply, needs=None):
    """Current rules: REL plan site shares within hub x item, pro-rated (floor) to the given supply.
    rel: site_id,item_id,hub_id,qty_alloc. If needs is given, hub-items with supply but no REL lines (e.g. expedited
    units) go pro-rata to firm net need (n1+n2) of that hub-item (documented fallback)."""
    r = rel.merge(supply[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'], how='inner')
    r['hub_plan'] = r.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    r['units'] = np.floor(r.qty_alloc * np.minimum(1.0, r.supply / r.hub_plan))
    out = r[['site_id', 'item_id', 'hub_id', 'units']]
    if needs is not None:
        missing = supply[supply.supply > 0].merge(rel[['hub_id', 'item_id']].drop_duplicates(), on=['hub_id', 'item_id'],
                                                  how='left', indicator=True)
        missing = missing[missing._merge == 'left_only'].drop(columns='_merge')
        nn = needs.assign(fn=needs.n1 + needs.n2).merge(missing, on=['hub_id', 'item_id'])
        nn = nn[nn.fn > 0]
        nn['tot'] = nn.groupby(['hub_id', 'item_id']).fn.transform('sum')
        nn['units'] = np.floor(np.minimum(nn.fn, nn.supply * nn.fn / nn.tot))
        out = pd.concat([out, nn[['site_id', 'item_id', 'hub_id', 'units']]], ignore_index=True)
    return out
