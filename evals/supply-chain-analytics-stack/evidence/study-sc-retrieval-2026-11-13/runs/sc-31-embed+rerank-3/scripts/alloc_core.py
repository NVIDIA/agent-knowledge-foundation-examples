# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4 and Q5. LP on SciPy/HiGHS = CPU control for cuOpt (arrays saved for cuOpt replay).
Tiers (lexicographic, from contract/SOP authority, not tuned weights):
  1 priority firm net need (P1 tier + contract amendments effective by need-by), 2 other firm net need,
  3 forecast net need for wk 2026-11-02 filled at an equal fill-rate per hub-item (fair share),
  4 any remainder pro rata to forecast (cover buffer).  Usable stock is netted against firm demand first."""
import json
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, save_npz
from common import OUT, sql, largest_remainder

W_PRIO, W_FIRM = 1000.0, 100.0


def load_needs():
    sites = sql('select site_id,hub_id from dim_site')
    items = sql('select item_id,family_cd from dim_item')
    st = pd.read_csv(OUT / 'q1_usable_stock.csv')[['site_id', 'item_id', 'usable_stock']]
    due = pd.read_csv(OUT / 'q1_firm_due.csv')[['site_id', 'item_id', 'firm_due', 'priority_due']]
    fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')[['site_id', 'item_id', 'fcst_wk_2026_11_02', 'base_fcst']]
    n = st.merge(fc, on=['site_id', 'item_id'], how='outer').merge(due, on=['site_id', 'item_id'], how='left')
    n = n.fillna({'usable_stock': 0, 'firm_due': 0, 'priority_due': 0, 'fcst_wk_2026_11_02': 0, 'base_fcst': 0})
    n = n.merge(sites, on='site_id').merge(items, on='item_id')
    n['need_prio'] = np.maximum(0, n.priority_due - n.usable_stock)
    n['need_firm'] = np.maximum(0, n.firm_due - n.usable_stock) - n.need_prio
    n['need_fcst'] = np.round(np.maximum(0, n.firm_due + n.fcst_wk_2026_11_02 - n.usable_stock) - n.need_prio - n.need_firm, 0)
    return n


def supply_from_asn(scale_unconfirmed=1.0, use_r1=True):
    a = pd.read_csv(OUT / 'q1_supply_asn.csv')
    a = a[a.arrives_by_cutoff].copy()
    base = a.qty_planning if use_r1 else a.n_new.fillna(a.qty_planning)
    a['qty'] = np.where(a.kestrel_unconfirmed, np.floor(a.qty_planning * scale_unconfirmed), base)
    return a.groupby(['hub_id', 'item_id', 'family_cd'], as_index=False).qty.sum().rename(columns={'qty': 'arriving'})


def allocate(needs, supply, expedite=None, tag='base', save_arrays=False):
    """expedite: list of {family_cd, units, usd_per_unit, doc}; LP chooses hub-item placement (upper bound: quotes
    do not name items or hubs)."""
    n = needs.merge(supply[['hub_id', 'item_id', 'arriving']], on=['hub_id', 'item_id'], how='left').fillna({'arriving': 0})
    hk = supply.copy(); hk['k'] = np.arange(len(hk))
    n = n.merge(hk[['hub_id', 'item_id', 'k']], on=['hub_id', 'item_id'], how='left')
    firm = n[(n.need_prio + n.need_firm > 0)].reset_index()
    # candidate hub-items for expedite = hub-items (incl. those with no ASN) holding firm need in the quoted family
    need_hk = firm.groupby(['hub_id', 'item_id', 'family_cd'], as_index=False).size()
    need_hk = need_hk.merge(hk[['hub_id', 'item_id', 'k']], on=['hub_id', 'item_id'], how='left')
    missing = need_hk.k.isna()
    extra = need_hk[missing][['hub_id', 'item_id', 'family_cd']].assign(arriving=0.0)
    extra['k'] = len(hk) + np.arange(len(extra))
    hk_all = pd.concat([hk, extra], ignore_index=True)
    firm = firm.drop(columns='k').merge(hk_all[['hub_id', 'item_id', 'k']], on=['hub_id', 'item_id'])
    nv = len(firm)
    # variables: [x_prio (nv), x_firm (nv), e (ne)]
    exp_rows = []
    if expedite:
        for q in expedite:
            cand = hk_all[hk_all.family_cd == q['family_cd']]
            cand = cand[cand.k.isin(firm.k)]
            for k in cand.k: exp_rows.append((q['doc'], int(k), q['usd_per_unit']))
    ne = len(exp_rows)
    c = np.concatenate([-W_PRIO * np.ones(nv), -W_FIRM * np.ones(nv), np.array([r[2] * 1e-3 for r in exp_rows])])
    ub = np.concatenate([firm.need_prio.values, firm.need_firm.values, np.full(ne, np.inf)])
    K = len(hk_all)
    rows = np.concatenate([firm.k.values, firm.k.values, [r[1] for r in exp_rows]]).astype(int)
    cols = np.arange(2 * nv + ne)
    vals = np.concatenate([np.ones(2 * nv), -np.ones(ne)])
    A = coo_matrix((vals, (rows, cols)), shape=(K, 2 * nv + ne))
    b = hk_all.arriving.values.astype(float)
    if expedite:
        docs = [q['doc'] for q in expedite]
        qr, qc = [], []
        for j, r in enumerate(exp_rows): qr.append(docs.index(r[0])); qc.append(2 * nv + j)
        Aq = coo_matrix((np.ones(len(qr)), (qr, qc)), shape=(len(docs), 2 * nv + ne))
        from scipy.sparse import vstack
        A = vstack([A, Aq]); b = np.concatenate([b, [q['units'] for q in expedite]])
    A = A.tocsr()
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([np.zeros(len(c)), ub]), method='highs-ds')
    assert res.status == 0, res.message
    x = res.x
    if save_arrays:
        save_npz(OUT / f'lp_{tag}_A_ub.npz', A.tocoo())
        np.savez(OUT / f'lp_{tag}_vectors.npz', c=c, b_ub=b, lb=np.zeros(len(c)), ub=ub, integrality=np.zeros(len(c)))
        json.dump({'backend': f'SciPy {scipy.__version__} HiGHS dual simplex, CPU control for cuOpt', 'sense': 'minimize c@x s.t. A_ub@x <= b_ub, lb<=x<=ub',
                   'variables': 'x_prio[nv], x_firm[nv], e[ne] (expedite)', 'rows': 'hub-item supply (+ one per quote)', 'status': res.message,
                   'objective': float(res.fun)}, open(OUT / f'lp_{tag}_meta.json', 'w'), indent=1)
    frac = float(np.abs(x - np.round(x)).max())
    x = np.round(x)
    firm['x_prio'], firm['x_firm'] = x[:nv], x[nv:2 * nv]
    e = pd.DataFrame([{'doc': r[0], 'k': r[1], 'e': x[2 * nv + j]} for j, r in enumerate(exp_rows)])
    e = e[e.e > 0] if len(e) else e
    # independent feasibility check
    used = firm.groupby('k')[['x_prio', 'x_firm']].sum().sum(axis=1)
    cap = hk_all.set_index('k').arriving.add(e.groupby('k').e.sum() if len(e) else 0, fill_value=0)
    feas = bool((used <= cap.reindex(used.index) + 1e-6).all() and (firm.x_prio <= firm.need_prio).all() and (firm.x_firm <= firm.need_firm).all())
    # tiers 3-4: equal fill-rate on forecast net need, then pro rata to forecast
    n = n.drop(columns='k').merge(firm[['site_id', 'item_id', 'x_prio', 'x_firm']], on=['site_id', 'item_id'], how='left').fillna({'x_prio': 0, 'x_firm': 0})
    n = n.merge(hk_all[['hub_id', 'item_id', 'k']], on=['hub_id', 'item_id'], how='left')
    exp_k = e.groupby('k').e.sum() if len(e) else pd.Series(dtype=float)
    n['supply_k'] = n.k.map(hk_all.set_index('k').arriving).fillna(0) + n.k.map(exp_k).fillna(0)
    n['rem'] = n.supply_k - n.groupby(['hub_id', 'item_id'])[['x_prio', 'x_firm']].transform('sum').sum(axis=1)
    n['rem'] = n.rem.clip(lower=0)
    tot_fn = n.groupby(['hub_id', 'item_id']).need_fcst.transform('sum')
    n['t3_total'] = np.minimum(n.rem, tot_fn).round()
    n = largest_remainder(n, ['hub_id', 'item_id'], 'need_fcst', 't3_total', 'x_fcst')
    n['t4_total'] = (n.rem - n.groupby(['hub_id', 'item_id']).x_fcst.transform('sum')).clip(lower=0).round()
    n['w4'] = n.fcst_wk_2026_11_02
    n = largest_remainder(n, ['hub_id', 'item_id'], 'w4', 't4_total', 'x_buffer')
    n['units'] = (n.x_prio + n.x_firm + n.x_fcst + n.x_buffer).astype(int)
    exp_df = e.merge(hk_all[['k', 'hub_id', 'item_id', 'family_cd']], on='k') if len(e) else pd.DataFrame()
    unalloc = float(supply.arriving.sum() + (e.e.sum() if len(e) else 0) - n.units.sum())
    diag = {'lp_status': int(res.status), 'lp_message': res.message, 'lp_objective': float(res.fun), 'lp_vars': int(len(c)), 'lp_rows': int(A.shape[0]),
            'max_fractionality_before_round': frac, 'independent_feasibility_check': feas, 'solver': f'SciPy {scipy.__version__} linprog HiGHS dual simplex, CPU control for cuOpt',
            'arriving_units': float(supply.arriving.sum()), 'expedite_units_used': float(e.e.sum()) if len(e) else 0.0,
            'expedite_by_doc': (e.groupby('doc').e.sum().to_dict() if len(e) else {}), 'allocated_units': int(n.units.sum()), 'unallocated_units': unalloc, 'expedite_df': exp_df}
    return n, diag


def evaluate(n, alloc_col='units'):
    """Metrics on identical assumptions: firm/priority coverage after stock + allocation; forecast-need fill."""
    a = n[alloc_col]
    avail = n.usable_stock + a
    prio_cov = np.minimum(n.priority_due, avail)
    firm_cov = np.minimum(n.firm_due, avail)
    fc_cov = np.minimum(n.firm_due + n.fcst_wk_2026_11_02, avail) - firm_cov
    short = n.firm_due - firm_cov
    return {'firm_due': int(n.firm_due.sum()), 'firm_covered': int(firm_cov.sum()), 'firm_coverage_pct': round(100 * firm_cov.sum() / n.firm_due.sum(), 3),
            'firm_short_units': int(short.sum()), 'firm_short_sites': int(n.loc[short > 0, 'site_id'].nunique()),
            'priority_due': int(n.priority_due.sum()), 'priority_short_units': int((n.priority_due - prio_cov).sum()),
            'priority_coverage_pct': round(100 * prio_cov.sum() / n.priority_due.sum(), 3),
            'forecast_wk_units': int(n.fcst_wk_2026_11_02.sum()), 'forecast_covered_after_firm': int(fc_cov.sum()),
            'forecast_fill_pct': round(100 * fc_cov.sum() / n.fcst_wk_2026_11_02.sum(), 3), 'allocated_units': int(a.sum())}


def current_rule(needs, supply):
    """Current rule (plan 2 v3 REL): its site lines, equal split, scaled pro rata to what arrives."""
    al = sql('select a.site_id,a.item_id,a.qty_alloc,s.hub_id from alloc_line a join dim_site s using(site_id) where plan_id=2')
    al = al.merge(supply[['hub_id', 'item_id', 'arriving']], on=['hub_id', 'item_id'], how='left').fillna({'arriving': 0})
    al['tot'] = np.minimum(al.arriving, al.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum'))
    al = largest_remainder(al, ['hub_id', 'item_id'], 'qty_alloc', 'tot', 'cur_units')
    n = needs.merge(al[['site_id', 'item_id', 'cur_units']], on=['site_id', 'item_id'], how='left').fillna({'cur_units': 0})
    return n
