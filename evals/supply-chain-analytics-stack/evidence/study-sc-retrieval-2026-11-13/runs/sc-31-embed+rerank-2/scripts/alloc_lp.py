# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation LP shared by Q4 (base) and Q5 (scenarios). HiGHS via SciPy = CPU control for cuOpt LP.

Decision: units x[s,i,k] of hub arrivals of item i sent to site s (in that hub) against need tier k.
Tiers (each net of the site's usable stock, stock consumed in tier order):
  T1  contract priority-one firm due (DOC-07345/03383/03824 in force; DOC-06057 not yet)   weight 1e6
  T2  other firm due by 2026-11-02 (SOP-114 firm demand), split in 2 halves                 weights 1.2e4, 1e4
  T3  forecast wk 2026-11-02 beyond firm lines dated that week, 4 quarter-segments           weights 400,300,200,100
  T4  forecast wk 2026-11-09 (next-week cover)                                             weight 1
Supply per hub-item: sum_k,s x <= arrivals (+ expedite e[h,i] if enabled).
Expedite (valid quotes only): sum_{h,i in family} e <= quoted units, objective cost 1000/unit (policy scale:
above every forecast weight, below firm weights => expedite is used only to close firm-order gaps).
Segmenting T2/T3 with decreasing weights spreads short supply across sites (concave utility) instead of
filling a few sites completely; this is a disclosed proposal, not an approved weighting.
"""
import json
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog
from common import *

W = {'T1': 1e6, 'T2a': 1.2e4, 'T2b': 1e4, 'T3a': 400, 'T3b': 300, 'T3c': 200, 'T3d': 100, 'T4': 1}
EXPEDITE_COST = 1000.0


def needs():
    pos = pd.read_csv(OUT / 'q1_site_item_position.csv')[['site_id', 'item_id', 'due_firm', 'due_p1', 'usable_ea']]
    fc = pd.read_csv(OUT / 'q4_forecast.csv')
    # forecast-to-optimization handoff validation
    assert not fc.duplicated(['site_id', 'item_id']).any()
    for c in ('fcst_2026-11-02', 'fcst_2026-11-09'):
        assert np.isfinite(fc[c]).all() and (fc[c] >= 0).all()
    so = firm_due_orders()
    wk = so[so.req_dt >= NEED_BY].groupby(['site_id', 'item_id'], as_index=False).qty_ord.sum().rename(columns={'qty_ord': 'due_in_wk'})
    n = fc[['site_id', 'item_id', 'fcst_2026-11-02', 'fcst_2026-11-09', 'eligible']].merge(pos, on=['site_id', 'item_id'], how='outer')
    n = n.merge(wk, on=['site_id', 'item_id'], how='left')
    n = n.fillna({'fcst_2026-11-02': 0, 'fcst_2026-11-09': 0, 'eligible': False, 'due_firm': 0, 'due_p1': 0, 'usable_ea': 0, 'due_in_wk': 0})
    n['f1'] = np.round(n['fcst_2026-11-02']).astype(int)
    n['f2'] = np.round(n['fcst_2026-11-09']).astype(int)
    st = n.usable_ea.values.astype(float)
    n1 = np.maximum(n.due_p1 - st, 0); st = np.maximum(st - n.due_p1, 0)
    other = n.due_firm - n.due_p1
    n2 = np.maximum(other - st, 0); st = np.maximum(st - other, 0)
    f1x = np.maximum(n.f1 - n.due_in_wk, 0)
    n3 = np.maximum(f1x - st, 0); st = np.maximum(st - f1x, 0)
    n4 = np.maximum(n.f2 - st, 0)
    n['n1'], n['n2'], n['n3'], n['n4'] = n1.astype(int), n2.astype(int), n3.astype(int), n4.astype(int)
    n['req_thru_1102'] = n.due_firm + f1x       # requirement used for coverage metrics
    sites = q('select site_id, hub_id from dim_site')
    items = q('select item_id, family_cd from dim_item')
    return n.merge(sites, on='site_id').merge(items, on='item_id')


def segments(n):
    rows = []
    for col, tiers in (('n1', ['T1']), ('n2', ['T2a', 'T2b']), ('n3', ['T3a', 'T3b', 'T3c', 'T3d']), ('n4', ['T4'])):
        v = n[col].values
        k = len(tiers)
        base = v // k
        for j, t in enumerate(tiers):
            ub = base + ((v % k) > j)  # integer split, sums exactly to v
            m = ub > 0
            rows.append(pd.DataFrame({'site_id': n.site_id.values[m], 'item_id': n.item_id.values[m], 'hub_id': n.hub_id.values[m],
                                      'family_cd': n.family_cd.values[m], 'tier': t, 'ub': ub[m]}))
    return pd.concat(rows, ignore_index=True)


def solve(scenario='base', expedite=False, n=None, tag=None):
    tag = tag or f'{scenario}{"_expedite" if expedite else ""}'
    n = needs() if n is None else n
    asn = arrivals(scenario)
    arr = asn[asn.in_window].groupby(['hub_id', 'item_id'], as_index=False).qty_expected.sum()
    quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
    quotes = quotes[quotes.valid_as_of_2026_10_26] if expedite else quotes.iloc[0:0]
    seg = segments(n)
    # hub-items in scope: arrivals > 0, or (expedite family and firm need)
    hi = arr[arr.qty_expected > 0][['hub_id', 'item_id']]
    if len(quotes):
        fam_need = seg[seg.tier.isin(['T1', 'T2a', 'T2b']) & seg.family_cd.isin(quotes.family)][['hub_id', 'item_id']].drop_duplicates()
        hi = pd.concat([hi, fam_need]).drop_duplicates()
    hi = hi.merge(arr, on=['hub_id', 'item_id'], how='left').fillna({'qty_expected': 0}).sort_values(['hub_id', 'item_id']).reset_index(drop=True)
    hi['row'] = np.arange(len(hi))
    seg = seg.merge(hi[['hub_id', 'item_id', 'row']], on=['hub_id', 'item_id']).sort_values(['hub_id', 'item_id', 'site_id', 'tier']).reset_index(drop=True)
    nx_ = len(seg)
    items = q('select item_id, family_cd from dim_item')
    exp = hi.merge(items, on='item_id')
    exp = exp[exp.family_cd.isin(quotes.family)].reset_index(drop=True) if len(quotes) else exp.iloc[0:0]
    ne = len(exp)
    # objective (minimize): -w*x + cost*e
    c = np.concatenate([-seg.tier.map(W).values, np.full(ne, EXPEDITE_COST)])
    # supply rows: sum x - e <= arrivals
    A1 = sp.csr_matrix((np.ones(nx_), (seg.row.values, np.arange(nx_))), shape=(len(hi), nx_ + ne)).tolil()
    for j, r in enumerate(exp.row.values):
        A1[r, nx_ + j] = -1.0
    A1 = A1.tocsr()
    b1 = hi.qty_expected.values.astype(float)
    blocks, bs = [A1], [b1]
    for qrow in quotes.itertuples():
        idx = np.where(exp.family_cd.values == qrow.family)[0]
        blocks.append(sp.csr_matrix((np.ones(len(idx)), (np.zeros(len(idx)), nx_ + idx)), shape=(1, nx_ + ne)))
        bs.append(np.array([float(qrow.units)]))
    A = sp.vstack(blocks).tocsr()
    b = np.concatenate(bs)
    lb = np.zeros(nx_ + ne)
    ub = np.concatenate([seg.ub.values.astype(float), np.full(ne, np.inf)])
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method='highs')
    np.savez_compressed(OUT / f'lp_{tag}.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=A.shape,
                        b_ub=b, lb=lb, ub=ub, integrality=np.zeros(nx_ + ne, dtype=np.int8),
                        note='minimize c@x s.t. A_ub@x<=b_ub, lb<=x<=ub; continuous (network-like, integral data). cuOpt-ready arrays.')
    assert res.status == 0, res.message
    x = res.x[:nx_]
    e = res.x[nx_:]
    # integerize: floor per site-item, then largest remainder within each hub-item up to its ub and supply
    seg['x'] = x
    si = seg.groupby(['hub_id', 'item_id', 'site_id', 'row'], as_index=False).agg(x=('x', 'sum'), ub=('ub', 'sum'))
    si['units'] = np.floor(si.x + 1e-6).astype(int)
    si['rem'] = si.x - si.units
    exp['e'] = e
    exp['e_int'] = np.floor(exp.e + 1e-6).astype(int)
    supply = hi.set_index('row').qty_expected + exp.groupby('row').e_int.sum().reindex(hi.row, fill_value=0).values
    gap = (supply - si.groupby('row').units.sum().reindex(supply.index, fill_value=0)).clip(lower=0)
    si = si.sort_values(['row', 'rem'], ascending=[True, False])
    si['rk'] = si.groupby('row').cumcount()
    room = (si.ub - si.units) > 0
    add = (si.rk < si.row.map(gap).fillna(0)) & room & (si.rem > 1e-6)
    si.loc[add, 'units'] += 1
    si['lp_units'] = si.units
    # Surplus (arrivals beyond every tier's need in that hub-item): distribute pro rata to the 2-week forecast
    # (f1+f2) of sites in the hub that carry the item; hub-items with no such site stay as hub reserve.
    tot0 = si.groupby('row').units.sum().reindex(supply.index, fill_value=0)
    sur = (supply - tot0).clip(lower=0)
    sur = sur[sur > 0]
    if len(sur):
        w = n[(n.f1 + n.f2) > 0][['hub_id', 'item_id', 'site_id', 'f1', 'f2']]
        w = w.merge(hi[['hub_id', 'item_id', 'row']], on=['hub_id', 'item_id'])
        w = w[w.row.isin(sur.index)].copy()
        w['wt'] = w.f1 + w.f2
        w['raw'] = w.row.map(sur) * w.wt / w.groupby('row').wt.transform('sum')
        w['s'] = np.floor(w.raw).astype(int)
        w['rem'] = w.raw - w.s
        left = (w.row.map(sur) - w.groupby('row').s.transform('sum'))
        w['rk'] = w.sort_values(['row', 'rem', 'site_id'], ascending=[True, False, True]).groupby('row').cumcount()
        w.loc[w.rk < left, 's'] += 1
        si = si.merge(w[['row', 'site_id', 's']], on=['row', 'site_id'], how='outer')
        si = si.fillna({'units': 0, 'lp_units': 0, 's': 0, 'ub': 0, 'x': 0})
        si['hub_id'] = si.row.map(hi.set_index('row').hub_id)
        si['item_id'] = si.row.map(hi.set_index('row').item_id)
        si['units'] = (si.units + si.s).astype(int)
        si['surplus_units'] = si.s.astype(int)
    else:
        si['surplus_units'] = 0
    # verification (independent of solver status)
    tot = si.groupby('row').units.sum().reindex(supply.index, fill_value=0)
    assert (tot <= supply + 1e-9).all(), 'supply violated'
    assert (si.lp_units <= si.ub).all() and (si.units >= 0).all()
    for qrow in quotes.itertuples():
        assert exp.loc[exp.family_cd == qrow.family, 'e_int'].sum() <= qrow.units
    lp = {'tag': tag, 'scenario': scenario, 'expedite': bool(expedite), 'status': int(res.status), 'message': res.message,
          'objective': float(res.fun), 'n_vars': int(nx_ + ne), 'n_cons': int(A.shape[0]), 'nnz': int(A.nnz),
          'fractional_vars': int((np.abs(res.x - np.round(res.x)) > 1e-6).sum()),
          'hub_items': int(len(hi)), 'arrivals_in_scope': int(hi.qty_expected.sum()),
          'units_allocated': int(si.units.sum()), 'units_against_need_tiers': int(si.lp_units.sum()),
          'surplus_units_pro_rata_forecast': int(si.surplus_units.sum()), 'hub_reserve_unallocated': int((supply - tot).sum()),
          'expedite_units_used': {r.family: int(exp.loc[exp.family_cd == r.family, 'e_int'].sum()) for r in quotes.itertuples()},
          'expedite_cost_usd': float(sum(exp.loc[exp.family_cd == r.family, 'e_int'].sum() * r.usd_per_unit for r in quotes.itertuples())),
          'solver': f'SciPy {scipy.__version__} linprog(method=highs), CPU control for cuOpt LP',
          'checks': {'supply_respected': True, 'bounds_respected': True, 'quote_caps_respected': True}}
    alloc = si[si.units > 0][['site_id', 'item_id', 'units', 'lp_units', 'surplus_units']].astype(int).sort_values(['site_id', 'item_id']).reset_index(drop=True)
    reserve = (supply - tot).rename('reserve').reset_index().merge(hi[['row', 'hub_id', 'item_id']], on='row')
    exp_used = exp[exp.e_int > 0][['hub_id', 'item_id', 'family_cd', 'e_int']]
    return alloc, lp, reserve, exp_used, n, arr


def metrics(alloc, n, label):
    """Coverage of firm due and of requirement through wk 11-02, using usable stock + allocation (same for all policies)."""
    m = n.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    have = m.usable_ea + m.units
    cov_p1 = np.minimum(m.due_p1, have)
    cov_firm = np.minimum(m.due_firm, have)
    cov_req = np.minimum(m.req_thru_1102, have)
    m['firm_short'] = m.due_firm - cov_firm
    m['req_short'] = m.req_thru_1102 - cov_req
    kest = m.family_cd.isin(['FRAME', 'SENSOR'])
    out = {'policy': label, 'units_allocated': int(m.units.sum()),
           'p1_due': int(m.due_p1.sum()), 'p1_covered': int(cov_p1.sum()),
           'firm_due': int(m.due_firm.sum()), 'firm_covered': int(cov_firm.sum()), 'firm_fill': float(cov_firm.sum() / m.due_firm.sum()),
           'firm_short_site_items': int((m.firm_short > 0).sum()), 'firm_short_sites': int(m.loc[m.firm_short > 0, 'site_id'].nunique()),
           'req_thru_1102': int(m.req_thru_1102.sum()), 'req_covered': int(cov_req.sum()), 'req_fill': float(cov_req.sum() / m.req_thru_1102.sum()),
           'frame_sensor_req': int(m.loc[kest, 'req_thru_1102'].sum()), 'frame_sensor_req_covered': int(cov_req[kest].sum()),
           'frame_sensor_req_fill': float(cov_req[kest].sum() / m.loc[kest, 'req_thru_1102'].sum()),
           'frame_sensor_firm_fill': float(cov_firm[kest].sum() / m.loc[kest, 'due_firm'].sum())}
    # site-level equity on frame/sensor: distribution of site fill (sites with requirement)
    g = m[kest].assign(c=cov_req[kest]).groupby('site_id')[['c', 'req_thru_1102']].sum()
    g = g[g.req_thru_1102 > 0]
    f = g.c / g.req_thru_1102
    out['frame_sensor_site_fill_p10'] = float(f.quantile(0.1))
    out['frame_sensor_site_fill_min'] = float(f.min())
    out['frame_sensor_sites_below_80pct'] = int((f < 0.8).sum())
    return out, m
