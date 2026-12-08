# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared allocation model (LP, SciPy HiGHS as CPU control for cuOpt) and the current rule, plus a common evaluator.

Tiers per site-item (all in EA, need-by 2026-11-02):
  P  contract-priority firm due net of usable stock                 weight 10000   (hard in spirit: filled first)
  F  other firm due net of stock, split in 2 halves                  weights 1000, 500
  C  advisory forecast need for week 2026-11-02 net of stock left
     after firm orders, split in 4 quarters (fair-share pieces)      weights 10, 8, 6, 4
Each hub-item supply row: sum of all pieces <= arriving units (+ expedited units when offered).
Expedite variables (per hub-item of a quoted family) cost 50 per unit in objective units -> they are only
worth buying to protect firm (P/F) needs, never forecast-only need. Constraint matrix is an interval matrix
(each piece in one supply row), so HiGHS vertices are integral; checked after solve.
Leftover supply is then spread over the hub's forecast sites in proportion to the history forecast (largest remainder)."""
import json

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

from common import OUT, q

W_P, W_F, W_C, W_EXP = 10000.0, (1000.0, 500.0), (10.0, 8.0, 6.0, 4.0), 50.0


def load_inputs():
    sites = q('select site_id, hub_id from dim_site')
    items = q('select item_id, family_cd from dim_item')
    usable = pd.read_csv(OUT / 'q1_usable_stock.csv')
    firm = pd.read_csv(OUT / 'q1_firm_due.csv')
    fc = pd.read_csv(OUT / 'q4_forecast_2026-11-02.csv', usecols=['site_id', 'item_id', 'fc_used', 'fc_hist', 'history_supported'])
    base_fc_sites = q("select site_id, item_id from fcst_weekly where wk_start='2026-11-02'")
    d = fc.merge(firm, on=['site_id', 'item_id'], how='outer').merge(usable, on=['site_id', 'item_id'], how='left')
    d = d.fillna({'fc_used': 0, 'fc_hist': 0, 'firm_due': 0, 'firm_due_priority': 0, 'usable_ea': 0, 'history_supported': False})
    d = d.merge(sites, on='site_id').merge(items, on='item_id')
    stock_after_prio = (d.usable_ea - d.firm_due_priority).clip(lower=0)
    d['need_P'] = (d.firm_due_priority - d.usable_ea).clip(lower=0)
    d['need_F'] = ((d.firm_due - d.firm_due_priority) - stock_after_prio).clip(lower=0)
    d['need_C'] = (d.fc_used - (d.usable_ea - d.firm_due).clip(lower=0)).clip(lower=0)
    return d, base_fc_sites.merge(sites, on='site_id'), items


def split(n, k):
    """Split integer needs n (array) into k nearly equal integer pieces."""
    n = n.astype(np.int64)
    base = n // k
    rem = n - base * k
    return [base + (j < rem) for j in range(k)]


def solve_lp(d, supply, expedite=None, tag='base'):
    """supply: DataFrame hub_id,item_id,qty. expedite: list of dict(family_cd, units) or None."""
    sup = supply[supply.qty > 0].reset_index(drop=True)
    sup['g'] = np.arange(len(sup))
    exp_rows = []
    if expedite:
        fams = {e['family_cd'] for e in expedite}
        cand = d[d.family_cd.isin(fams) & ((d.need_P + d.need_F) > 0)][['hub_id', 'item_id', 'family_cd']].drop_duplicates()
        new = cand.merge(sup[['hub_id', 'item_id']], how='left', indicator=True)
        new = new[new._merge == 'left_only'][['hub_id', 'item_id']].assign(qty=0)
        sup = pd.concat([sup.drop(columns='g'), new], ignore_index=True)
        sup['g'] = np.arange(len(sup))
        exp_rows = cand.merge(sup, on=['hub_id', 'item_id'])[['g', 'hub_id', 'item_id', 'family_cd']].reset_index(drop=True)
    r = d.merge(sup[['hub_id', 'item_id', 'g']], on=['hub_id', 'item_id'])
    r = r[(r.need_P + r.need_F + r.need_C) > 0].reset_index(drop=True)
    pieces = [(r.need_P.values.astype(np.int64), W_P)]
    pieces += list(zip(split(r.need_F.values, 2), W_F))
    pieces += list(zip(split(r.need_C.values, 4), W_C))
    nr, npc = len(r), len(pieces)
    ub = np.concatenate([p for p, _ in pieces]).astype(float)
    c = -np.concatenate([np.full(nr, w) for _, w in pieces])
    rows = np.tile(r.g.values, npc)
    cols = np.arange(nr * npc)
    A = sp.csr_matrix((np.ones(nr * npc), (rows, cols)), shape=(len(sup), nr * npc))
    b = sup.qty.values.astype(float)
    ne = len(exp_rows) if len(exp_rows) else 0
    A_fam = None
    fam_list = []
    if ne:
        Ae = sp.csr_matrix((-np.ones(ne), (exp_rows.g.values, np.arange(ne))), shape=(len(sup), ne))
        A = sp.hstack([A, Ae]).tocsr()
        c = np.concatenate([c, np.full(ne, W_EXP)])
        ub = np.concatenate([ub, np.full(ne, np.inf)])
        fam_list = [e['family_cd'] for e in expedite]
        cap = np.array([e['units'] for e in expedite], dtype=float)
        fr = exp_rows.family_cd.map({f: i for i, f in enumerate(fam_list)}).values
        A_fam = sp.csr_matrix((np.ones(ne), (fr, nr * npc + np.arange(ne))), shape=(len(fam_list), nr * npc + ne))
        A = sp.vstack([A, A_fam]).tocsr()
        b = np.concatenate([b, cap])
    bounds = np.column_stack([np.zeros_like(ub), ub])
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    np.savez_compressed(OUT / f'lp_{tag}.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=A.shape,
                        b_ub=b, lb=bounds[:, 0], ub=bounds[:, 1], integrality=np.zeros(len(c), dtype=np.int8))
    diag = {'tag': tag, 'status': int(res.status), 'message': res.message, 'objective': float(res.fun) if res.x is not None else None,
            'n_vars': len(c), 'n_rows': A.shape[0], 'solver': f'scipy {scipy.__version__} linprog(method=highs)'}
    if res.status != 0:
        return None, diag
    x = res.x
    diag['max_integrality_violation'] = float(np.abs(x - np.round(x)).max())
    x = np.round(x)
    xs = x[:nr * npc].reshape(npc, nr)
    r['alloc_lp'] = xs.sum(0).astype(int)
    exp_used = pd.DataFrame()
    if ne:
        exp_rows['units'] = x[nr * npc:].astype(int)
        exp_used = exp_rows[exp_rows.units > 0]
        sup = sup.merge(exp_rows[['g', 'units']].rename(columns={'units': 'exp'}), on='g', how='left').fillna({'exp': 0})
    else:
        sup['exp'] = 0
    # independent feasibility check
    used = r.groupby('g').alloc_lp.sum().reindex(sup.g, fill_value=0).values
    diag['supply_violation_max'] = float((used - sup.qty.values - sup.exp.values).max())
    diag['bound_violation_max'] = float(max((r.alloc_lp - (r.need_P + r.need_F + r.need_C)).max(), 0))
    if ne:
        diag['expedite_units_by_family'] = exp_used.groupby('family_cd').units.sum().astype(int).to_dict()
    sup['left'] = sup.qty + sup.exp - sup.g.map(r.groupby('g').alloc_lp.sum()).fillna(0)
    return (r, sup, exp_used), diag


def spread_leftover(sup, recips_fc):
    """Spread leftover per hub-item over forecast sites proportional to history forecast (largest remainder)."""
    L = sup[sup.left > 0][['hub_id', 'item_id', 'left']].merge(recips_fc, on=['hub_id', 'item_id'])
    if L.empty:
        return pd.DataFrame(columns=['site_id', 'item_id', 'extra'])
    L['w'] = L.fc_hist.clip(lower=0) + 1e-6
    L['share'] = L.left * L.w / L.groupby(['hub_id', 'item_id']).w.transform('sum')
    L['extra'] = np.floor(L.share).astype(int)
    L['frac'] = L.share - L.extra
    L = L.sort_values(['hub_id', 'item_id', 'frac', 'site_id'], ascending=[True, True, False, True])
    rem = (L.groupby(['hub_id', 'item_id']).left.transform('first') - L.groupby(['hub_id', 'item_id']).extra.transform('sum')).round().astype(int)
    L['extra'] += (L.groupby(['hub_id', 'item_id']).cumcount() < rem).astype(int)
    return L[['site_id', 'item_id', 'extra']]


def proposed(d, base_fc_sites, supply, expedite=None, tag='base'):
    out, diag = solve_lp(d, supply, expedite, tag)
    if out is None:
        return None, diag, None
    r, sup, exp_used = out
    recips = base_fc_sites.merge(d[['site_id', 'item_id', 'fc_hist']], on=['site_id', 'item_id'], how='left').fillna({'fc_hist': 0})
    extra = spread_leftover(sup, recips)
    a = r[['site_id', 'item_id', 'alloc_lp']].merge(extra, on=['site_id', 'item_id'], how='outer').fillna(0)
    a['units'] = (a.alloc_lp + a.extra).astype(int)
    a = a[a.units > 0][['site_id', 'item_id', 'units', 'alloc_lp', 'extra']]
    held = sup.merge(a.merge(d[['site_id', 'item_id', 'hub_id']], on=['site_id', 'item_id']).groupby(['hub_id', 'item_id']).units.sum().rename('alloc').reset_index(),
                     on=['hub_id', 'item_id'], how='left').fillna({'alloc': 0})
    held['held'] = held.qty + held.exp - held.alloc
    diag['held_at_hub_units'] = int(held.held.sum())
    diag['held_at_hub_rows'] = int((held.held > 0).sum())
    diag['negative_held'] = int((held.held < 0).sum())
    return a, diag, exp_used


def current_rule(supply, base_fc_sites):
    """Today's rule: equal split (largest remainder by site_id) across hub sites with a BASE forecast row."""
    rr = base_fc_sites.merge(supply, on=['hub_id', 'item_id']).sort_values(['hub_id', 'item_id', 'site_id'])
    n = rr.groupby(['hub_id', 'item_id']).site_id.transform('size')
    base = rr.qty // n
    rank = rr.groupby(['hub_id', 'item_id']).cumcount()
    rr['units'] = (base + (rank < (rr.qty - base * n)).astype(int)).astype(int)
    return rr[rr.units > 0][['site_id', 'item_id', 'units']]


def evaluate(d, alloc, label):
    e = d.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    pos = e.usable_ea + e.units
    prio_cov = np.minimum(e.firm_due_priority, pos)
    firm_cov = np.minimum(e.firm_due, pos)
    adv_cov = np.minimum(e.fc_used, (pos - e.firm_due).clip(lower=0))
    m = {'scenario': label, 'allocated_units': int(e.units.sum()),
         'firm_due_units': int(e.firm_due.sum()), 'firm_covered': int(firm_cov.sum()),
         'firm_short': int((e.firm_due - firm_cov).sum()), 'firm_coverage_pct': round(100 * firm_cov.sum() / e.firm_due.sum(), 3),
         'priority_firm_due': int(e.firm_due_priority.sum()), 'priority_short': int((e.firm_due_priority - prio_cov).sum()),
         'sites_with_firm_short': int(e.loc[(e.firm_due - firm_cov) > 0, 'site_id'].nunique()),
         'advisory_fc_units': int(e.fc_used.sum()), 'advisory_fc_covered': int(adv_cov.sum()),
         'advisory_fc_coverage_pct': round(100 * adv_cov.sum() / max(e.fc_used.sum(), 1), 3)}
    for fam in ('FRAME', 'SENSOR'):
        f = e.family_cd == fam
        m[f'{fam.lower()}_firm_short'] = int((e.firm_due - firm_cov)[f].sum())
        m[f'{fam.lower()}_advisory_coverage_pct'] = round(100 * adv_cov[f].sum() / max(e.fc_used[f].sum(), 1), 3)
    return m, e.assign(firm_cov=firm_cov, adv_cov=adv_cov, prio_cov=prio_cov)
