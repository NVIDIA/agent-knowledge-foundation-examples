# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Proposed allocation LP (SciPy HiGHS = CPU control for cuOpt LP). Per hub-item supply split to sites by tiered,
segmented need. Arrays are saved for a cuOpt replay. Integral bounds + one supply row per hub-item (+ optional
expedite pool rows) give integral vertex solutions; integrality is verified, not assumed."""
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, coo_matrix

W = {'firm_contract': 1000.0, 'firm_master_p1': 300.0, 'firm_other': 100.0,
     'adv_q1': 4.0, 'adv_q2': 3.0, 'adv_q3': 2.0, 'adv_q4': 1.0,   # advisory wk1 need split into quartile segments (fair spreading)
     'fwd_cover': 0.5}   # ASSUMPTION: forward cover wk 11-09..11-23 = 3 x model wk1 forecast (no validated wk2-4 model)
SEGS = list(W)


def build_need(firm_by_class, usable, fc, sites):
    """firm_by_class: site_id,item_id,cls,qty ; returns site-item need table with tier segments (EA)."""
    f = firm_by_class.pivot_table(index=['site_id', 'item_id'], columns='cls', values='qty', aggfunc='sum', fill_value=0).reset_index()
    for c in ['contract', 'master_p1', 'other']:
        if c not in f: f[c] = 0
    n = fc[['site_id', 'item_id', 'demand_wk1']].merge(f, on=['site_id', 'item_id'], how='outer').merge(usable, on=['site_id', 'item_id'], how='left')
    n = n.fillna({'demand_wk1': 0, 'contract': 0, 'master_p1': 0, 'other': 0, 'usable_ea': 0})
    st = n.usable_ea.copy()
    for c, seg in [('contract', 'firm_contract'), ('master_p1', 'firm_master_p1'), ('other', 'firm_other')]:
        use = np.minimum(st, n[c]); n[seg] = (n[c] - use).astype(int); st = st - use   # stock serves priority classes first
    adv = np.maximum(0, np.ceil(n.demand_wk1) - st).astype(int)                           # advisory wk1 need net of remaining stock
    n['adv_total'] = adv
    q = adv // 4; r = adv - 4 * q
    for i, seg in enumerate(['adv_q1', 'adv_q2', 'adv_q3', 'adv_q4']):
        n[seg] = q + (r > i)
    st_after = np.maximum(0, st - np.ceil(n.demand_wk1))
    n['fwd_cover'] = np.maximum(0, 3 * np.ceil(n.demand_wk1) - st_after).astype(int)
    n['firm_due'] = n.contract + n.master_p1 + n.other
    return n.merge(sites[['site_id', 'hub_id']], on='site_id')


def solve(need, supply, pools=None):
    """supply: hub_id,item_id,qty ; pools: list of dict(name, family_cd, qty, items_df[hub_id,item_id]) flexible expedite units."""
    pools = pools or []
    hi = supply[['hub_id', 'item_id']].copy()
    for p in pools:
        hi = pd.concat([hi, p['targets'][['hub_id', 'item_id']]])
    hi = hi.drop_duplicates().reset_index(drop=True); hi['row'] = np.arange(len(hi))
    hi = hi.merge(supply, on=['hub_id', 'item_id'], how='left').fillna({'qty': 0})
    v = need.merge(hi[['hub_id', 'item_id', 'row']], on=['hub_id', 'item_id'])
    v = v.melt(id_vars=['site_id', 'item_id', 'hub_id', 'row'], value_vars=SEGS, var_name='seg', value_name='ub')
    v = v[v.ub > 0].sort_values(['row', 'site_id', 'seg']).reset_index(drop=True)
    nx_ = len(v)
    c = -v.seg.map(W).to_numpy()
    ub = v.ub.to_numpy(float)
    rows, cols, vals = list(v.row), list(range(nx_)), [1.0] * nx_
    nrow = len(hi); b = hi.qty.to_numpy(float).tolist()
    ecols = []
    for p in pools:   # expedite: e_{hub,item} >= 0 adds to that row's supply; sum e <= pool qty
        t = p['targets'].merge(hi[['hub_id', 'item_id', 'row']], on=['hub_id', 'item_id'])
        for r in t.itertuples():
            j = nx_ + len(ecols); ecols.append((p['name'], r.hub_id, r.item_id, j))
            rows += [r.row, nrow]; cols += [j, j]; vals += [-1.0, 1.0]
        b.append(float(p['qty'])); nrow += 1
    ntot = nx_ + len(ecols)
    c = np.concatenate([c, np.full(len(ecols), 1e-3)])     # tiny cost: buy only what is used
    ub = np.concatenate([ub, np.full(len(ecols), np.inf)])
    A = csr_matrix(coo_matrix((vals, (rows, cols)), shape=(nrow, ntot)))
    b = np.array(b)
    r = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([np.zeros(ntot), ub]), method='highs')
    assert r.status == 0, r.message
    x = r.x
    integral = bool(np.abs(x - np.round(x)).max() < 1e-6)
    x = np.round(x)
    # independent feasibility check
    assert (A @ x <= b + 1e-6).all() and (x <= ub + 1e-6).all() and (x >= -1e-9).all()
    v['units'] = x[:nx_].astype(int)
    # Equal-weight variables within a (row, segment) are interchangeable: re-split each LP segment total pro rata to
    # need (largest remainder). Segment totals, objective and feasibility are unchanged; this removes arbitrary vertex picks.
    tot = v.groupby(['row', 'seg']).units.transform('sum'); cap = v.groupby(['row', 'seg']).ub.transform('sum')
    raw = tot * v.ub / cap; base = np.floor(raw + 1e-9)
    v['_f'] = raw - base; v['units'] = base.astype(int)
    left = (tot - v.groupby(['row', 'seg']).units.transform('sum')).astype(int)
    v['_r'] = v.sort_values('_f', ascending=False, kind='stable').groupby(['row', 'seg']).cumcount()
    v['units'] += (v._r < left).astype(int)
    assert (v.units <= v.ub).all() and abs(float(-(v.seg.map(W) * v.units).sum()) - float(c[:nx_] @ x[:nx_])) < 1e-3
    v = v.drop(columns=['_f', '_r'])
    alloc = v.groupby(['site_id', 'item_id', 'hub_id'], as_index=False).units.sum()
    alloc = alloc[alloc.units > 0]
    seg_fill = v.groupby('seg').agg(need=('ub', 'sum'), filled=('units', 'sum')).astype(int)
    exp = pd.DataFrame([(n, h, i, int(x[j])) for n, h, i, j in ecols], columns=['pool', 'hub_id', 'item_id', 'units'])
    exp = exp[exp.units > 0] if len(exp) else exp
    meta = {'solver': f'scipy {scipy.__version__} linprog(method=highs), CPU control for cuOpt LP', 'status': int(r.status),
            'message': r.message, 'objective': float(r.fun), 'n_vars': int(ntot), 'n_rows': int(nrow), 'integral_vertex': integral,
            'feasibility_check': 'passed', 'weights': W}
    arrays = dict(c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=np.array(A.shape), b_ub=b,
                  lb=np.zeros(ntot), ub=np.where(np.isinf(ub), 1e30, ub), integrality=np.zeros(ntot, dtype=np.int8))
    return alloc, seg_fill, exp, meta, arrays, hi


def evaluate(need, alloc):
    """Fill metrics for any allocation (proposed or current-rule) on the same need table."""
    m = need.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    rem = m.units.copy(); out = {}
    for seg in SEGS:
        f = np.minimum(rem, m[seg]); rem -= f
        out[seg] = {'need': int(m[seg].sum()), 'filled': int(f.sum())}
    firm_need = sum(out[s]['need'] for s in SEGS[:3]); firm_fill = sum(out[s]['filled'] for s in SEGS[:3])
    adv_need = sum(out[s]['need'] for s in SEGS[3:7]); adv_fill = sum(out[s]['filled'] for s in SEGS[3:7])
    return {'by_segment': out, 'firm_net_need': firm_need, 'firm_net_filled': firm_fill,
            'firm_due_total': int(m.firm_due.sum()), 'firm_short_units': int(firm_need - firm_fill),
            'firm_fill_pct_of_due': round(100 * (m.firm_due.sum() - (firm_need - firm_fill)) / m.firm_due.sum(), 2),
            'advisory_need': adv_need, 'advisory_filled': adv_fill, 'advisory_fill_pct': round(100 * adv_fill / adv_need, 2),
            'forward_cover_need': out['fwd_cover']['need'], 'forward_cover_filled': out['fwd_cover']['filled'],
            'units_beyond_need': int(rem.sum()), 'units_to_sites_outside_need_table': int(alloc.units.sum() - m.units.sum())}
