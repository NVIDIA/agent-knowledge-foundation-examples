# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4 and Q5.

Tiered, fairness-aware LP per hub-item (all hub-items solved in one sparse LP with SciPy/HiGHS, CPU control for cuOpt):
  tiers (lexicographic weights): P = priority-contract firm due net of stock, F = other firm due net of stock,
  A = advisory forecast need for week 2026-10-26 net of stock (beyond firm), B = next-week buffer (forecast week 2026-11-02).
  For each hub-item k and tier t a common fill floor f_kt in [0,1] with x_st >= f_kt * need_st gives proportional fill.
  sum_s,t x_st <= S_k (+ optional expedite e_k, sum e <= quote units).
Remaining units after all tiers follow the current equal-split rule, so every arriving unit at a hub with a carrying site is assigned.
"""
import time
import numpy as np
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog
from common import *

TIERS = ['P', 'F', 'A', 'B']
W = {'P': 1e6, 'F': 1e4, 'A': 1e2, 'B': 1.0}


def load_inputs():
    site = q('select site_id, hub_id from dim_site')
    item = q('select item_id, family_cd from dim_item')
    stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
    firm = pd.read_csv(OUT / 'q1_firm_due_site_item.csv')
    fc = pd.read_csv(OUT / 'q4_forecast.csv', usecols=['site_id', 'item_id', 'fcst_wk_2026_10_26', 'fcst_wk_2026_11_02', 'method_h1'])
    d = fc.merge(site, on='site_id').merge(item, on='item_id')
    d = d.merge(stock, on=['site_id', 'item_id'], how='left').merge(firm, on=['site_id', 'item_id'], how='left')
    d = d.fillna({'usable_ea': 0, 'firm_due': 0, 'priority_due': 0})
    assert not d[['site_id', 'item_id']].duplicated().any()
    assert len(firm.merge(d[['site_id', 'item_id']], on=['site_id', 'item_id'])) == len(firm), 'firm demand outside forecast key'
    st = d.usable_ea
    d['need_P'] = (d.priority_due - st).clip(lower=0)
    d['need_F'] = (d.firm_due - st).clip(lower=0) - d.need_P
    tot = np.maximum(d.firm_due, d.fcst_wk_2026_10_26)
    d['need_A'] = (tot - st).clip(lower=0) - d.need_P - d.need_F
    st_after = (st - tot).clip(lower=0)
    d['need_B'] = (d.fcst_wk_2026_11_02 - st_after).clip(lower=0)
    return d


def supply_table(asn, scenario):
    """Arriving units per hub-item under a named scenario (all derived from q1_asn_expected.csv)."""
    a = asn.copy()
    k = a.sup_id == DISRUPTED_SUP
    q_ = a.qty_expected.copy()
    if scenario.get('no_r1'):
        q_ = np.where(a.qty_r1.notna(), a.qty_notice, q_)
    if scenario.get('kestrel_pct_of_original') is not None:
        q_ = np.where(k, np.floor(a.qty_ship * scenario['kestrel_pct_of_original']), q_)
    a['qty'] = q_
    arrive = a.eta_dt <= RECEIPT_CUTOFF
    if scenario.get('kestrel_slip_from'):
        arrive &= ~(k & (a.eta_dt >= scenario['kestrel_slip_from']))
    return a[arrive].groupby(['hub_id', 'item_id']).qty.sum().astype(int).rename('supply').reset_index()


def equal_split(d, sup):
    """Current rule: equal split across carrying sites in the hub (largest remainder by site_id)."""
    x = d[['hub_id', 'item_id', 'site_id']].merge(sup, on=['hub_id', 'item_id']).sort_values(['hub_id', 'item_id', 'site_id'])
    n = x.groupby(['hub_id', 'item_id']).site_id.transform('size')
    base = x.supply // n; rem = x.supply - base * n
    x['units'] = (base + (x.groupby(['hub_id', 'item_id']).cumcount() < rem)).astype(int)
    return x[['site_id', 'item_id', 'hub_id', 'units']]


def solve_lp(d, sup, expedite=None, save_prefix=None):
    """expedite: dict(family=..., units=..., usd_per_unit=...) -> pooled expedite units placeable on that family's hub-items."""
    t0 = time.time()
    if expedite:  # expedite units can land on any hub-item of the family, including ones with no ASN in the window
        fam_hi = d.loc[d.family_cd == expedite['family'], ['hub_id', 'item_id']].drop_duplicates()
        sup = fam_hi.merge(sup, on=['hub_id', 'item_id'], how='left').fillna({'supply': 0}).pipe(
            lambda z: pd.concat([sup, z[~z.set_index(['hub_id', 'item_id']).index.isin(sup.set_index(['hub_id', 'item_id']).index)]]))
    x = d.merge(sup, on=['hub_id', 'item_id'], how='inner').reset_index(drop=True)
    hk = x[['hub_id', 'item_id']].drop_duplicates().reset_index(drop=True); hk['k'] = np.arange(len(hk))
    x = x.merge(hk, on=['hub_id', 'item_id'])
    S = sup.merge(hk, on=['hub_id', 'item_id']).sort_values('k').supply.values.astype(float)
    n, K = len(x), len(hk)
    var_need, var_row, var_tier = [], [], []
    for ti, t in enumerate(TIERS):
        var_need.append(x['need_' + t].values); var_row.append(np.arange(n)); var_tier.append(np.full(n, ti))
    need = np.concatenate(var_need); row = np.concatenate(var_row); tier = np.concatenate(var_tier)
    keep = need > 0
    need, row, tier = need[keep], row[keep], tier[keep]
    kk = x.k.values[row]
    nx_ = len(need)
    # fill-floor variables per (k, tier) present
    kt = pd.DataFrame({'k': kk, 't': tier, 'need': need}).groupby(['k', 't']).need.sum().reset_index()
    kt['j'] = np.arange(len(kt))
    jmap = pd.DataFrame({'k': kk, 't': tier}).merge(kt[['k', 't', 'j']], on=['k', 't'], how='left').j.values
    nf = len(kt)
    ne = 0; ek = None
    if expedite:
        fam_k = hk.merge(x[['hub_id', 'item_id', 'family_cd']].drop_duplicates(), on=['hub_id', 'item_id'])
        ek = fam_k.loc[fam_k.family_cd == expedite['family'], 'k'].values
        ne = len(ek)
    nv = nx_ + nf + ne
    wt = np.array([W[t] for t in TIERS])
    c = np.concatenate([-wt[tier], -wt[kt.t.values] * kt.need.values, np.full(ne, 1e-3)])
    # supply rows: sum x over k - e_k <= S_k
    A1 = sp.csr_matrix((np.ones(nx_), (kk, np.arange(nx_))), shape=(K, nv)).tolil()
    if ne:
        A1[ek, nx_ + nf + np.arange(ne)] = -1
    A1 = A1.tocsr()
    # fairness rows: -x + need * f <= 0
    A2 = sp.csr_matrix((np.concatenate([-np.ones(nx_), need]), (np.concatenate([np.arange(nx_), np.arange(nx_)]), np.concatenate([np.arange(nx_), nx_ + jmap]))), shape=(nx_, nv))
    blocks, b = [A1, A2], [S, np.zeros(nx_)]
    if ne:
        A3 = sp.csr_matrix((np.ones(ne), (np.zeros(ne, int), nx_ + nf + np.arange(ne))), shape=(1, nv))
        blocks.append(A3); b.append(np.array([expedite['units']], float))
    A = sp.vstack(blocks).tocsr(); bu = np.concatenate(b)
    lb = np.zeros(nv); ub = np.concatenate([need, np.ones(nf), np.full(ne, np.inf)])
    if save_prefix:
        np.savez_compressed(OUT / f'{save_prefix}_lp_arrays.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=A.shape,
                            b_ub=bu, lb=lb, ub=ub, integrality=np.zeros(nv, dtype=np.int8), sense='minimize',
                            var_blocks=np.array([nx_, nf, ne]))
    r = linprog(c, A_ub=A, b_ub=bu, bounds=np.column_stack([lb, ub]), method='highs')
    assert r.status == 0, r.message
    v = r.x
    xs = v[:nx_]
    # independent feasibility checks
    viol = {'supply': float(max(0, (A1 @ v - S).max())), 'bounds': float(max(0, (xs - need).max(), (-xs).max())),
            'fairness': float(max(0, (A2 @ v).max()))}
    x_tot = np.bincount(row, weights=xs, minlength=n)
    x_t = {t: np.bincount(row[tier == i], weights=xs[tier == i], minlength=n) for i, t in enumerate(TIERS)}
    exp_k = np.zeros(K)
    if ne:
        exp_k[ek] = v[nx_ + nf:]
    # integerize: per hub-item, largest remainder of LP totals; supply incl. expedite (rounded down)
    x['lp_units'] = x_tot
    for t in TIERS:
        x['lp_' + t] = x_t[t]
    Sk = S + np.floor(exp_k + 1e-6)
    x['S_k'] = Sk[x.k.values]
    x['fl'] = np.floor(x.lp_units + 1e-6); x['fr'] = x.lp_units - x.fl
    x = x.sort_values(['k', 'fr', 'site_id'], ascending=[True, False, True])
    tgt = np.minimum(np.round(x.groupby('k').lp_units.transform('sum')), x.S_k)
    extra = (tgt - x.groupby('k').fl.transform('sum')).clip(lower=0)
    x['units'] = (x.fl + (x.groupby('k').cumcount() < extra)).astype(int)
    # residual -> current equal-split rule
    x = x.sort_values(['k', 'site_id'])
    resid = (x.S_k - x.groupby('k').units.transform('sum')).astype(int)
    nn = x.groupby('k').site_id.transform('size'); base = resid // nn; rem = resid - base * nn
    x['residual_equal_split'] = (base + (x.groupby('k').cumcount() < rem)).astype(int)
    x['units'] = x.units + x.residual_equal_split
    assert (x.groupby('k').units.sum().values <= Sk[np.sort(x.k.unique())] + 1e-6).all()
    info = {'solver': f'scipy {scipy.__version__} linprog HiGHS', 'status': r.message, 'objective': float(r.fun), 'variables': int(nv),
            'constraints': int(A.shape[0]), 'nnz': int(A.nnz), 'hub_items': int(K), 'seconds': round(time.time() - t0, 2),
            'max_violation': viol, 'expedite_units_used': float(exp_k.sum())}
    exp_tab = None
    if ne:
        exp_tab = hk.assign(expedite=exp_k)[lambda z: z.expedite > 1e-6]
    return x, info, exp_tab


def evaluate(d, alloc, label):
    e = d.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    av = e.usable_ea + e.units
    firm_cov = np.minimum(e.firm_due, av)
    pri_cov = np.minimum(e.priority_due, av)
    fc = e.fcst_wk_2026_10_26
    adv_cov = np.minimum(np.maximum(fc, e.firm_due), av)
    short = e.firm_due - firm_cov
    fam = e.assign(short=short).groupby('family_cd').short.sum().round().astype(int).to_dict()
    return {'policy': label, 'allocated_units': int(e.units.sum()),
            'firm_due_units': int(e.firm_due.sum()), 'firm_covered': int(firm_cov.sum()), 'firm_short': int(short.sum()),
            'firm_coverage_pct': round(100 * firm_cov.sum() / e.firm_due.sum(), 3), 'site_items_firm_short': int((short > 0).sum()),
            'sites_firm_short': int(e.loc[short > 0, 'site_id'].nunique()),
            'priority_due': int(e.priority_due.sum()), 'priority_short': int((e.priority_due - pri_cov).sum()),
            'week_demand_units(max(firm,fcst))': round(float(np.maximum(fc, e.firm_due).sum())),
            'week_demand_covered': round(float(adv_cov.sum())),
            'week_demand_coverage_pct': round(float(100 * adv_cov.sum() / np.maximum(fc, e.firm_due).sum()), 3),
            'firm_short_by_family': fam}
