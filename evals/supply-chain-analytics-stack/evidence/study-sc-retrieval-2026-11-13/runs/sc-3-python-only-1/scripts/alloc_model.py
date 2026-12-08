# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4, Q5 and Q6.

Decision: units x[s,i] of hub-item supply (h(s), i) sent to site s, for supply arriving by 2026-11-01.
LP (HiGHS via SciPy; CPU control for cuOpt LP):
  max  sum_k w_k * y[s,i,k]
  s.t. sum_{s in hub h, k} y[s,i,k] <= S[h,i] (+ e[h,i] when an expedite quote is in the scenario)
       sum_{(h,i) in family F} e[h,i] <= Q_F                  (valid expedite quote for family F)
       0 <= y[s,i,k] <= need[s,i,k]
Need segments (after usable stock is netted in the same order):
  P1 firm due (w=10000) > other firm due (w=1000) > need-by-week forecast in 4 equal chunks (w=10, 9.9, 9.8, 9.7,
  so shortfalls are spread across sites) > weeks 2-4 forecast in 2 chunks (w=1, 0.99).
Supply left after all needs is spread pro-rata to the 4-week forecast (post-step, labelled 'surplus').
Because each hub-item is a fractional knapsack with unit sizes, filling segments greedily by weight is optimal; the
greedy objective is computed independently as an optimality check.
"""
import json

import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.optimize import linprog

from common import OUT, q, read

WEEK1 = '2026-11-02'
LATER = ['2026-11-09', '2026-11-16', '2026-11-23']
SEGMENTS = [('p1_firm', 10000.0), ('other_firm', 1000.0), ('wk1_c1', 10.0), ('wk1_c2', 9.9), ('wk1_c3', 9.8),
            ('wk1_c4', 9.7), ('wk24_c1', 1.0), ('wk24_c2', 0.99)]
SOLVER = f'scipy {scipy.__version__} linprog(method="highs"), CPU control for cuOpt LP'


def load_static():
    sites = q('select site_id, hub_id from dim_site')
    items = q('select item_id, family_cd from dim_item')
    firm = read('q1_firm_orders.csv')
    firm['p1'] = firm.effective_tier == 'P1'
    dem = firm.groupby(['site_id', 'item_id']).apply(
        lambda g: pd.Series({'firm_p1': g.loc[g.p1, 'qty_ord'].sum(), 'firm_other': g.loc[~g.p1, 'qty_ord'].sum()}),
        include_groups=False).reset_index()
    fc = read('q4_forecast.csv', usecols=['site_id', 'item_id', 'history_status', 'used_method', f'used_{WEEK1}'] + [f'used_{w}' for w in LATER])
    fc['fc_wk1'] = fc[f'used_{WEEK1}']
    fc['fc_wk24'] = fc[[f'used_{w}' for w in LATER]].sum(1)
    stock = read('q1_usable_stock.csv')
    n = fc[['site_id', 'item_id', 'fc_wk1', 'fc_wk24', 'history_status']].merge(dem, on=['site_id', 'item_id'], how='outer')
    n = n.merge(stock, on=['site_id', 'item_id'], how='left').fillna({'fc_wk1': 0, 'fc_wk24': 0, 'firm_p1': 0, 'firm_other': 0, 'usable_ea': 0})
    n = n.merge(sites, on='site_id').merge(items, on='item_id')
    s = n.usable_ea
    n['need_p1'] = (n.firm_p1 - s).clip(lower=0); s = (s - n.firm_p1).clip(lower=0)
    n['need_other'] = (n.firm_other - s).clip(lower=0); s = (s - n.firm_other).clip(lower=0)
    n['need_wk1'] = (n.fc_wk1 - s).clip(lower=0); s = (s - n.fc_wk1).clip(lower=0)
    n['need_wk24'] = (n.fc_wk24 - s).clip(lower=0)
    plan_id = json.load(open(OUT / 'q1_summary.json'))['current_plan']['plan_id']
    plan = q('select site_id, item_id, qty_alloc from alloc_line where plan_id = ?', (int(plan_id),)).merge(sites, on='site_id')
    return {'needs': n, 'plan': plan, 'sites': sites, 'items': items}


def supply(scenario):
    """Hub-item supply arriving by 2026-11-01 under a named scenario. Returns (hub_supply, quotes dict)."""
    sup = read('q1_supply_asn.csv')
    sup = sup[sup.arrives_by_need_by].copy()
    sup['qty'] = sup.qty_effective
    if scenario.get('no_cut'):              # counterfactual reference: ASN quantities before the Kestrel notice
        sup['qty'] = sup.qty_ship
    if scenario.get('r1_fails'):            # HUB-CE-18 falls back to the original KCL-2026-118 quantity
        m = sup.qty_source.str.contains('R1')
        sup.loc[m, 'qty'] = sup.loc[m, 'notice_qty']
    if scenario.get('cut_unlisted_kestrel'):  # Kestrel ASNs not named in the notice also delivered at 60%
        m = sup.kestrel & (sup.qty_source == 'asn table (no notice)')
        sup.loc[m, 'qty'] = np.round(sup.loc[m, 'qty_ship'] * 0.6)
    hs = sup.groupby(['hub_id', 'item_id'], as_index=False).qty.sum().rename(columns={'qty': 'S'})
    return hs, scenario.get('expedite', {})


def solve(static, hub_supply, expedite=None, save_arrays=None):
    """Build and solve the LP; return integer site-item allocation and receipts."""
    expedite = expedite or {}
    n = static['needs']
    hs = hub_supply.copy()
    elig_hi = hs[['hub_id', 'item_id']]
    if expedite:  # every hub-item of an expedited family can receive expedited units
        fam_items = static['items'][static['items'].family_cd.isin(expedite)]
        hubs = static['sites'].hub_id.drop_duplicates()
        extra = hubs.to_frame().merge(fam_items[['item_id']], how='cross')
        elig_hi = pd.concat([elig_hi, extra]).drop_duplicates()
    hi = elig_hi.merge(hs, on=['hub_id', 'item_id'], how='left').fillna({'S': 0}).reset_index(drop=True)
    hi['row'] = np.arange(len(hi))
    e = n.merge(hi, on=['hub_id', 'item_id'], how='inner').reset_index(drop=True)
    caps = {'p1_firm': e.need_p1, 'other_firm': e.need_other}
    for c in range(4):
        caps[f'wk1_c{c+1}'] = e.need_wk1 / 4
    for c in range(2):
        caps[f'wk24_c{c+1}'] = e.need_wk24 / 2
    cols, ub, w, rows, owner, seg = [], [], [], [], [], []
    for name, wt in SEGMENTS:
        cap = caps[name].values.astype(float)
        keep = np.where(cap > 1e-9)[0]
        ub.append(cap[keep]); w.append(np.full(len(keep), wt)); rows.append(e.row.values[keep])
        owner.append(keep); seg.append(np.full(len(keep), name, dtype=object))
    ub, w, rows, owner, seg = map(np.concatenate, (ub, w, rows, owner, seg))
    nv = len(ub)
    A = sparse.csr_matrix((np.ones(nv), (rows, np.arange(nv))), shape=(len(hi), nv))
    b = hi.S.values.astype(float)
    exp_cols = []
    if expedite:
        fam = hi.merge(static['items'], on='item_id').family_cd.values
        ecols, frows, erows, eub, fams = [], [], [], [], list(expedite)
        for j, f in enumerate(fams):
            idx = np.where(fam == f)[0]
            erows.append(idx); frows.append(np.full(len(idx), j))
        erows, frows = np.concatenate(erows), np.concatenate(frows)
        ne = len(erows)
        A_e = sparse.csr_matrix((-np.ones(ne), (erows, np.arange(ne))), shape=(len(hi), ne))
        A_q = sparse.csr_matrix((np.ones(ne), (frows, np.arange(ne))), shape=(len(fams), ne))
        A = sparse.vstack([sparse.hstack([A, A_e]), sparse.hstack([sparse.csr_matrix((len(fams), nv)), A_q])]).tocsr()
        b = np.concatenate([b, [expedite[f]['units'] for f in fams]])
        ub = np.concatenate([ub, np.full(ne, np.inf)])
        w = np.concatenate([w, np.full(ne, 0.0)])
        exp_cols = (erows, fams, frows)
    c = -w
    bounds = np.column_stack([np.zeros(len(ub)), ub])
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    if save_arrays:
        np.savez_compressed(OUT / save_arrays, c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=A.shape,
                            b_ub=b, lb=bounds[:, 0], ub=bounds[:, 1], integrality=np.zeros(len(c), dtype=np.int8),
                            sense='maximize -c (minimize c)')
    receipt = {'solver': SOLVER, 'status': int(res.status), 'message': res.message, 'objective_max': float(-res.fun) if res.status == 0 else None,
               'variables': int(len(c)), 'constraints': int(A.shape[0]), 'nonzeros': int(A.nnz)}
    if res.status != 0:
        return None, receipt
    x = res.x
    y = x[:nv]
    seg_df = pd.DataFrame({'k': owner, 'seg': seg, 'y': y})
    seg_tot = seg_df.pivot_table(index='k', columns='seg', values='y', aggfunc='sum', fill_value=0)
    e = e.join(seg_tot)
    for name, _ in SEGMENTS:
        if name not in e:
            e[name] = 0.0
    e['lp_units'] = e[[s for s, _ in SEGMENTS]].sum(1)
    hi['S_total'] = hi.S
    exp_used = pd.DataFrame(columns=['hub_id', 'item_id', 'family_cd', 'expedite_units'])
    if expedite:
        erows, fams, frows = exp_cols
        ev = x[nv:]
        hi.loc[:, 'exp'] = 0.0
        np.add.at(hi['exp'].values, erows, ev)
        hi['S_total'] = hi.S + hi.exp
        exp_used = hi[hi.exp > 1e-6][['hub_id', 'item_id', 'exp']].merge(static['items'], on='item_id').rename(columns={'exp': 'expedite_units'})
    # surplus: spread pro-rata to 4-week forecast at eligible sites; else equally
    used = e.groupby('row').lp_units.sum()
    hi['used'] = hi.row.map(used).fillna(0)
    hi['surplus'] = (hi.S_total - hi.used).clip(lower=0)
    e['wt'] = e.fc_wk1 + e.fc_wk24
    tot = e.groupby('row').wt.transform('sum')
    cnt = e.groupby('row').wt.transform('size')
    share = np.where(tot > 0, e.wt / tot.replace(0, np.nan), 1 / cnt)
    e['surplus'] = share * e.row.map(hi.set_index('row').surplus).values
    e['raw'] = e.lp_units + e.surplus
    # integerize per hub-item: floor + largest remainder, never exceeding supply
    e['base'] = np.floor(e.raw + 1e-9)
    left = (e.row.map(hi.set_index('row').S_total) - e.groupby('row').base.transform('sum')).round()
    frac = e.raw - e.base
    order = e.assign(frac=frac).sort_values(['row', 'frac', 'site_id'], ascending=[True, False, True])
    rank = order.groupby('row').cumcount().reindex(e.index)
    e['units'] = (e.base + ((rank < left) & (frac > 1e-9)).astype(int)).astype(int)
    unalloc = hi.S_total.sum() - e.units.sum()
    # independent optimality check: greedy fill by segment weight per hub-item
    g_obj = 0.0
    caps_long = pd.DataFrame({'row': rows, 'w': w[:nv], 'cap': ub[:nv]})
    if not expedite:
        caps_long = caps_long.sort_values(['row', 'w'], ascending=[True, False])
        caps_long['cum'] = caps_long.groupby('row').cap.cumsum()
        S_row = caps_long.row.map(hi.set_index('row').S)
        take = np.clip(S_row - (caps_long.cum - caps_long.cap), 0, caps_long.cap)
        g_obj = float((take * caps_long.w).sum())
        receipt['greedy_objective'] = g_obj
        receipt['lp_equals_greedy'] = bool(abs(g_obj - receipt['objective_max']) <= 1e-6 * max(1, g_obj))
    # independent feasibility check on the integer plan
    chk = e.groupby('row').units.sum().reindex(hi.row).fillna(0).values
    receipt['integer_plan_within_supply'] = bool((chk <= hi.S_total.values + 1e-6).all())
    receipt['integer_plan_nonnegative'] = bool((e.units >= 0).all())
    receipt['units_allocated'] = int(e.units.sum())
    receipt['units_unallocated'] = float(unalloc)
    receipt['surplus_units_pro_rata'] = float(hi.surplus.sum())
    out = e[['site_id', 'item_id', 'hub_id', 'family_cd', 'units'] + [s for s, _ in SEGMENTS] + ['surplus']]
    return {'alloc': out, 'expedite_used': exp_used}, receipt


def current_rule(static, hub_supply):
    """Current released rule: pro-rata to the REL plan's site shares on the scenario's supply; hub-items without plan lines get nothing."""
    p = static['plan'].merge(hub_supply, on=['hub_id', 'item_id'], how='left').fillna({'S': 0})
    share = p.qty_alloc / p.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    raw = share * p.S
    base = np.floor(raw)
    left = (p.S - p.assign(b=base).groupby(['hub_id', 'item_id']).b.transform('sum')).round()
    frac = raw - base
    rank = p.assign(frac=frac).sort_values(['hub_id', 'item_id', 'frac', 'site_id'], ascending=[True, True, False, True]).groupby(['hub_id', 'item_id']).cumcount().reindex(p.index)
    p['units'] = (base + (rank < left).astype(int)).astype(int)
    return p[['site_id', 'item_id', 'units']]


def evaluate(static, alloc, hub_supply, label, extra_supply=0):
    """Common scorecard: firm coverage (P1 first), need-by-week forecast coverage, unallocated units."""
    n = static['needs'].merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    avail = n.usable_ea + n.units
    c1 = np.minimum(n.firm_p1, avail); a = avail - c1
    c2 = np.minimum(n.firm_other, a); a = a - c2
    c3 = np.minimum(n.fc_wk1, a)
    firm = n.firm_p1 + n.firm_other
    total_supply = float(hub_supply.S.sum()) + extra_supply
    return {'scenario': label, 'supply_units': total_supply, 'allocated_units': int(n.units.sum()),
            'unallocated_units': float(total_supply - n.units.sum()),
            'firm_units': int(firm.sum()), 'firm_covered': int((c1 + c2).sum()), 'firm_short': int((firm - c1 - c2).sum()),
            'firm_coverage_pct': round(100 * float((c1 + c2).sum() / firm.sum()), 3),
            'p1_firm_units': int(n.firm_p1.sum()), 'p1_short': int((n.firm_p1 - c1).sum()),
            'p1_customers_site_items_short': int(((n.firm_p1 - c1) > 0).sum()),
            'firm_short_site_items': int(((firm - c1 - c2) > 0).sum()),
            'wk1_forecast_units': float(n.fc_wk1.sum()), 'wk1_forecast_covered': float(c3.sum()),
            'wk1_forecast_coverage_pct': round(100 * float(c3.sum() / n.fc_wk1.sum()), 3)}
