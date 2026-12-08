# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders, allocation policies and coverage metrics (pandas/numpy/SciPy HiGHS; CPU controls).

Run under python3.12 (CPU) or `$GPU_PYTHON -m cudf.pandas` unchanged. The LP arrays are saved for cuOpt.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy import sparse

RUN = Path(__file__).resolve().parents[1]
CSV, OUT = RUN / 'data' / 'csv', RUN / 'outputs'
NEED_BY, CUTOFF = '2026-11-02', '2026-11-01'
# Contract amendments (Commercial Contracts) effective on/before need-by: DOC-04408, DOC-06192, DOC-07223.
# DOC-05282 (Birch Foods 5694) is effective 2026-12-02, after the need-by date -> not priority for this decision.
PRIORITY_CUST = {1151: 'DOC-04408', 3683: 'DOC-06192', 4866: 'DOC-07223'}
PD_BACKEND = f'pandas {pd.__version__}, CPU control for cuDF'
LP_BACKEND = f'SciPy {scipy.__version__} linprog HiGHS, CPU control for cuOpt LP'


def load_base():
    site = pd.read_csv(CSV / 'dim_site.csv')
    item = pd.read_csv(CSV / 'dim_item.csv')
    hub = pd.read_csv(CSV / 'dim_hub.csv')
    usable = pd.read_csv(OUT / 'q1_usable_stock.csv')
    lines = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
    lines['priority'] = lines.cust_id.isin(PRIORITY_CUST)
    firm = lines.pivot_table(index=['site_id', 'item_id'], columns='priority', values='qty_ord', aggfunc='sum', fill_value=0)
    firm = firm.rename(columns={True: 'firm_prio', False: 'firm_other'}).reset_index()
    for c in ('firm_prio', 'firm_other'):
        if c not in firm:
            firm[c] = 0
    fc = pd.read_csv(OUT / 'q4_forecast.csv', usecols=['site_id', 'item_id', 'fcst_used', 'fcst_model', 'history_supported'])
    si = fc.merge(usable, on=['site_id', 'item_id'], how='left').merge(firm, on=['site_id', 'item_id'], how='left')
    si = si.fillna({'usable_ea': 0, 'firm_prio': 0, 'firm_other': 0})
    si = si.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
    assert len(si) == len(fc) and set(map(tuple, firm[['site_id', 'item_id']].values)) <= set(map(tuple, si[['site_id', 'item_id']].values))
    si['firm'] = si.firm_prio + si.firm_other
    # stock serves priority firm orders first, then other firm orders, then advisory forecast
    u = si.usable_ea
    si['need_prio'] = (si.firm_prio - u).clip(lower=0)
    u1 = (u - si.firm_prio).clip(lower=0)
    si['need_firm'] = (si.firm_other - u1).clip(lower=0)
    u2 = (u1 - si.firm_other).clip(lower=0)
    si['need_fcst'] = (np.ceil(si.fcst_used) - u2).clip(lower=0)
    plan = pd.read_csv(CSV / 'alloc_line.csv')
    plan = plan[plan.plan_id == 2][['site_id', 'item_id', 'qty_alloc']]  # highest-version REL plan (SOP-114)
    si = si.merge(plan, on=['site_id', 'item_id'], how='left').fillna({'qty_alloc': 0})
    return si, site, item, hub


def supply(scenario='base'):
    a = pd.read_csv(OUT / 'q1_asn_expected.csv')
    q = a.qty_expected.astype(float).copy()
    k = a.sup_id == 1
    if scenario in ('no_R1', 'stress'):         # correction KCL-2026-118-R1 fails: CE-18 back to notice quantities
        m = a.corr_new.notna(); q[m] = a.notice_new[m]
    if scenario in ('unlisted_cut', 'stress'):  # Kestrel ASNs not listed in the notice also cut at the notice's average rate
        m = k & a.notice_new.isna()
        rate = (a.notice_new[k & a.notice_new.notna()].sum() / a.qty_ship[k & a.notice_new.notna()].sum())
        q[m] = np.floor(a.qty_ship[m] * rate)
    if scenario == 'stress':                    # further 25% loss on every Kestrel arrival
        q[k] = np.floor(q[k] * 0.75)
    a['qty_scn'] = q.astype(int)
    a = a[a.arrives_by_cutoff]
    return a.groupby(['hub_id', 'item_id'], as_index=False).agg(supply=('qty_scn', 'sum'), asn_original=('qty_ship', 'sum'),
                                                                family_cd=('family_cd', 'first'), sup_id=('sup_id', 'first'))


def largest_remainder(df, share_col, total_col, key=('hub_id', 'item_id')):
    """integer split of total over rows proportional to share_col within each key group"""
    d = df.copy()
    gs = d.groupby(list(key))[share_col].transform('sum')
    raw = np.where(gs > 0, d[share_col] / gs.replace(0, 1) * d[total_col], 0.0)
    d['_fl'] = np.floor(raw + 1e-9)
    d['_rem'] = raw - d._fl
    left = (d[total_col] - d.groupby(list(key))._fl.transform('sum')).where(gs > 0, 0).round().astype(int)
    d['_rk'] = d.sort_values('_rem', ascending=False).groupby(list(key)).cumcount()
    d['units'] = (d._fl + (d._rk < left)).astype(int)
    return d.drop(columns=['_fl', '_rem', '_rk'])


def current_rule(si, sup):
    """today's rule: plan 2 shares (equal split over its site set), scaled to what actually arrives"""
    d = si.merge(sup[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'], how='inner')
    d = d[d.qty_alloc > 0]
    d = largest_remainder(d, 'qty_alloc', 'supply')
    return d[['site_id', 'item_id', 'units']]


TIERS = [('need_prio', 10000.0, 9000.0), ('need_firm', 1000.0, 900.0), ('need_fcst', 10.0, 9.0)]


def lp_allocate(si, sup, tag=None):
    """LP: allocate each hub-item's arriving units to its stocking sites, lexicographic tiers
    (priority-contract firm > other firm > advisory forecast), each need split in two halves with a lower
    weight on the second half so shortfalls are spread across sites. Each variable sits in exactly one
    supply row with integer bounds, so vertex solutions are integral."""
    d = si.merge(sup[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'], how='inner').reset_index(drop=True)
    d['g'] = d.groupby(['hub_id', 'item_id']).ngroup()
    G = d.g.max() + 1
    S = d.groupby('g').supply.first().to_numpy()
    cols_ub, cols_c, cols_row, cols_si, cols_tier = [], [], [], [], []
    for name, w1, w2 in TIERS:
        n = d[name].to_numpy()
        h1 = np.floor(n / 2); h2 = n - h1
        for ub, w, t in ((h1, w1, name + '_a'), (h2, w2, name + '_b')):
            m = ub > 0
            cols_ub.append(ub[m]); cols_c.append(np.full(m.sum(), -w)); cols_row.append(d.g.to_numpy()[m])
            cols_si.append(np.nonzero(m)[0]); cols_tier.append(np.full(m.sum(), t))
    ub = np.concatenate(cols_ub); c = np.concatenate(cols_c); row = np.concatenate(cols_row)
    sidx = np.concatenate(cols_si); tier = np.concatenate(cols_tier)
    nv = len(c)
    A = sparse.csr_matrix((np.ones(nv), (row, np.arange(nv))), shape=(G, nv))
    res = linprog(c, A_ub=A, b_ub=S, bounds=np.column_stack([np.zeros(nv), ub]), method='highs')
    assert res.status == 0, res.message
    x = res.x
    if tag:
        np.savez_compressed(OUT / f'lp_{tag}.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=A.shape,
                            b_ub=S, lb=np.zeros(nv), ub=np.where(np.isinf(ub), 1e30, ub), integrality=np.zeros(nv, dtype=np.int8),
                            sense='minimize')
    frac = np.abs(x - np.round(x)).max() if nv else 0
    xi = np.round(x).astype(int)
    alloc = np.bincount(sidx, weights=xi, minlength=len(d)).astype(int)
    d['lp_units'] = alloc
    # units left after every tier is met: spread over the group's stocking sites pro-rata to the model forecast
    d['residual'] = d.supply - d.groupby('g').lp_units.transform('sum')
    assert (d.residual >= 0).all()
    d['fw'] = d.fcst_model + 1e-6
    d = largest_remainder(d, 'fw', 'residual')
    d['units'] = d.lp_units + d.units
    assert (d.groupby('g').units.sum().to_numpy() == S).all()
    info = {'status': int(res.status), 'message': res.message, 'objective': float(res.fun), 'n_vars': int(nv), 'n_rows': int(G),
            'max_fractionality': float(frac), 'units_allocated': int(alloc.sum()), 'supply_with_sites': int(S.sum()),
            'tier_units': {t: int(xi[tier == t].sum()) for t in np.unique(tier)},
            'residual_spread_pro_rata_forecast': int(d.groupby('g').residual.first().sum())}
    return d[['site_id', 'item_id', 'units']], info


def evaluate(si, alloc, sup):
    """coverage of firm due and advisory forecast given usable stock + allocation"""
    d = si.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    avail = d.usable_ea + d.units
    d['cov_prio'] = np.minimum(d.firm_prio, avail)
    rest = avail - d.cov_prio
    d['cov_firm'] = np.minimum(d.firm_other, rest)
    rest = rest - d.cov_firm
    d['cov_fcst'] = np.minimum(np.ceil(d.fcst_used), rest)
    d['short_firm'] = d.firm - d.cov_prio - d.cov_firm
    d['short_prio'] = d.firm_prio - d.cov_prio
    arr = int(sup.supply.sum())
    m = {'firm_due_units': int(d.firm.sum()), 'firm_covered_units': int((d.cov_prio + d.cov_firm).sum()),
         'firm_short_units': int(d.short_firm.sum()), 'firm_fill_rate': float((d.cov_prio + d.cov_firm).sum() / d.firm.sum()),
         'prio_firm_due': int(d.firm_prio.sum()), 'prio_short_units': int(d.short_prio.sum()),
         'site_items_short': int((d.short_firm > 0).sum()), 'sites_short': int(d[d.short_firm > 0].site_id.nunique()),
         'fcst_need_units': int(np.ceil(d.fcst_used).sum()), 'fcst_covered_units': int(d.cov_fcst.sum()),
         'units_arriving': arr, 'units_allocated': int(alloc.units.sum()), 'units_unallocated': arr - int(alloc.units.sum())}
    return d, m
