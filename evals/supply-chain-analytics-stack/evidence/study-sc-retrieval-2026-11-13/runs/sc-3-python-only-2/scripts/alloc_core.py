# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4 (proposal) and Q5 (scenarios).
LP (HiGHS via SciPy = CPU control for cuOpt LP): per hub-item, split expected arrivals across that hub's sites in
strict tiers: (1) priority-customer firm due net of stock, (2) other firm due net of stock, (3) advisory forecast
need for week 2026-11-02 net of stock, with a max-min fill-ratio term inside each tier; then (4) any residual
follows the REL plan's site shares (current rule). Integer units by largest remainder; independently checked
against a closed-form water-fill."""
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog
from common import *

W_TIER = {1: 1e4, 2: 1e2, 3: 1.0}
EPS_FAIR = 1e-3


def build_needs(d, fcst):
    n = site_item_needs(d, fcst[['site_id', 'item_id', 'qty_fcst']])
    n = n.merge(d['site'][['site_id', 'hub_id', 'hub_cd']], on='site_id')
    s = n.usable_ea
    n['N1'] = (n.firm_priority - s).clip(lower=0)
    n['N2'] = (n.firm_priority + n.firm_other - s).clip(lower=0) - n.N1
    n['N3'] = (n.firm_priority + n.firm_other + n.qty_fcst - s).clip(lower=0) - n.N1 - n.N2
    n[['N1', 'N2', 'N3']] = np.ceil(n[['N1', 'N2', 'N3']] - 1e-9)  # whole units of need
    return n


def solve_lp(needs, supply, save_prefix=None):
    """needs: site_id,item_id,hub_id,N1..N3 ; supply: hub_id,item_id,S. Returns tier fills (float) per site-item."""
    nd = needs.merge(supply[['hub_id', 'item_id']], on=['hub_id', 'item_id'])
    long = nd.melt(id_vars=['site_id', 'item_id', 'hub_id'], value_vars=['N1', 'N2', 'N3'], var_name='tier', value_name='N')
    long['tier'] = long.tier.str[1].astype(int)
    long = long[long.N > 0].sort_values(['hub_id', 'item_id', 'tier', 'site_id']).reset_index(drop=True)
    hi = supply[['hub_id', 'item_id', 'S']].reset_index(drop=True).reset_index().rename(columns={'index': 'h'})
    long = long.merge(hi[['hub_id', 'item_id', 'h']], on=['hub_id', 'item_id'])
    ht = long[['h', 'tier']].drop_duplicates().reset_index(drop=True).reset_index().rename(columns={'index': 'g'})
    long = long.merge(ht, on=['h', 'tier'])
    ny, nr = len(long), len(ht)
    # objective (minimise): -w_tier*y - eps*r
    c = np.concatenate([-long.tier.map(W_TIER).to_numpy(), -EPS_FAIR * np.ones(nr)])
    # supply rows: sum_y over hub-item <= S
    A1 = sp.csr_matrix((np.ones(ny), (long.h.to_numpy(), np.arange(ny))), shape=(len(hi), ny + nr))
    b1 = hi.S.to_numpy(float)
    # fairness rows: r_g * N - y <= 0
    A2 = sp.csr_matrix((np.concatenate([long.N.to_numpy(float), -np.ones(ny)]),
                        (np.concatenate([np.arange(ny), np.arange(ny)]), np.concatenate([ny + long.g.to_numpy(), np.arange(ny)]))),
                       shape=(ny, ny + nr))
    A = sp.vstack([A1, A2]).tocsr(); b = np.concatenate([b1, np.zeros(ny)])
    lb = np.zeros(ny + nr); ub = np.concatenate([long.N.to_numpy(float), np.ones(nr)])
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method='highs')
    if save_prefix:
        np.savez_compressed(OUT / f'{save_prefix}_lp_arrays.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr,
                            A_shape=np.array(A.shape), b_ub=b, lb=lb, ub=ub, integrality=np.zeros(ny + nr, dtype=np.int8),
                            sense=np.array('minimize c@x s.t. A_ub@x<=b_ub, lb<=x<=ub; x=[y(site,item,tier) per keys csv, r(hub,item,tier) fairness]'),
                            backend=np.array(f'{backend()}; solver scipy {scipy.__version__} HiGHS, CPU control for cuOpt'))
        long[['site_id', 'item_id', 'hub_id', 'tier', 'N']].assign(backend=backend()).to_csv(OUT / f'{save_prefix}_lp_variable_keys.csv', index=False)
    assert res.status == 0, res.message
    long['y'] = res.x[:ny]
    # primal feasibility check, independent of solver status
    sup_used = long.groupby('h').y.sum().reindex(hi.h, fill_value=0).to_numpy()
    feas = bool((sup_used <= b1 + 1e-6).all() and (long.y >= -1e-6).all() and (long.y <= long.N + 1e-6).all())
    diag = {'solver': f'scipy {scipy.__version__} linprog(method=highs), CPU control for cuOpt LP', 'status': int(res.status),
            'message': res.message, 'objective': float(res.fun), 'variables': int(ny + nr), 'constraints': int(A.shape[0]),
            'nnz': int(A.nnz), 'primal_feasible_check': feas}
    return long, hi, diag


def waterfill(needs, supply):
    """Closed-form oracle: strict tiers, equal fill ratio inside a tier."""
    nd = needs.merge(supply, on=['hub_id', 'item_id'])
    out = []
    rem = nd.groupby(['hub_id', 'item_id']).S.first()
    for t in (1, 2, 3):
        tot = nd.groupby(['hub_id', 'item_id'])[f'N{t}'].sum()
        ratio = (rem / tot.where(tot > 0)).clip(upper=1).fillna(0)
        nd[f'f{t}'] = nd[f'N{t}'] * nd.set_index(['hub_id', 'item_id']).index.map(ratio).to_numpy()
        rem = rem - nd.groupby(['hub_id', 'item_id'])[f'f{t}'].sum()
    return nd


def integerize(long, hi, needs, rel_lines, supply):
    """Turn LP tier fills into integer units per site-item; distribute the residual by REL shares (or forecast share)."""
    long = long.copy()
    tier_tot = long.groupby(['hub_id', 'item_id', 'tier']).y.sum().round().astype(int).rename('T').reset_index()
    long = long.merge(tier_tot, on=['hub_id', 'item_id', 'tier'])
    long['units'] = 0
    long['units'] = largest_remainder(long, ['hub_id', 'item_id', 'tier'], 'y', 'T')
    a = long.groupby(['site_id', 'item_id', 'hub_id'], as_index=False).units.sum()
    used = a.groupby(['hub_id', 'item_id']).units.sum().rename('used')
    sup = supply.set_index(['hub_id', 'item_id']).S
    resid = (sup - used.reindex(sup.index, fill_value=0)).rename('R').reset_index()
    assert (resid.R >= 0).all()
    # residual weights: REL as-written share; fallback forecast share for hub-items with no REL line
    w = needs[['site_id', 'item_id', 'hub_id', 'qty_fcst']].merge(rel_lines[['site_id', 'item_id', 'qty_alloc']], on=['site_id', 'item_id'], how='outer')
    w = w.merge(resid[resid.R > 0], on=['item_id', 'hub_id'])
    has_rel = w.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum') > 0
    w['wt'] = np.where(has_rel, w.qty_alloc.fillna(0), w.qty_fcst.fillna(0))
    no_w = w.groupby(['hub_id', 'item_id']).wt.transform('sum') == 0
    w.loc[no_w, 'wt'] = 1.0
    w['resid_units'] = largest_remainder(w, ['hub_id', 'item_id'], 'wt', 'R')
    w['residual_rule'] = np.where(has_rel, 'REL v3 share', 'forecast share (no REL line)')
    out = a.merge(w[['site_id', 'item_id', 'hub_id', 'resid_units']], on=['site_id', 'item_id', 'hub_id'], how='outer').fillna(0)
    out['units_need'] = out.units
    out['units'] = (out.units + out.resid_units).astype(int)
    tiers = long.pivot_table(index=['site_id', 'item_id'], columns='tier', values='units', aggfunc='sum', fill_value=0)
    tiers.columns = [f'tier{c}_units' for c in tiers.columns]
    out = out.merge(tiers.reset_index(), on=['site_id', 'item_id'], how='left').fillna(0)
    chk = out.groupby(['hub_id', 'item_id']).units.sum().reindex(sup.index, fill_value=0)
    held = (sup - chk).rename('held_at_hub').reset_index()
    # units are conserved: everything is either allocated to a site or held because no site in the hub carries the item
    no_site = ~held.set_index(['hub_id', 'item_id']).index.isin(needs.set_index(['hub_id', 'item_id']).index)
    assert ((held.held_at_hub == 0) | no_site).all() and (held.held_at_hub >= 0).all(), 'allocation does not conserve arriving units'
    return out, held[held.held_at_hub > 0]


def evaluate(needs, alloc_col_df, col='units'):
    """Firm and advisory coverage of an allocation (site-item units) against the same needs table."""
    n = needs.merge(alloc_col_df[['site_id', 'item_id', col]], on=['site_id', 'item_id'], how='left')
    n[col] = n[col].astype(float).fillna(0)
    avail = n.usable_ea + n[col]
    cp = avail.clip(upper=n.firm_priority); co = (avail - cp).clip(lower=0, upper=n.firm_other)
    cf = (avail - cp - co).clip(lower=0, upper=n.qty_fcst)
    n['short_priority'] = n.firm_priority - cp; n['short_other'] = n.firm_other - co; n['fcst_gap'] = n.qty_fcst - cf
    return n


def kpis(n):
    fp, fo, fc = n.firm_priority.sum(), n.firm_other.sum(), n.qty_fcst.sum()
    return {'priority_firm_units': float(fp), 'priority_short_units': float(n.short_priority.sum()),
            'priority_fill': float(1 - n.short_priority.sum() / fp),
            'other_firm_units': float(fo), 'other_short_units': float(n.short_other.sum()),
            'firm_fill': float(1 - (n.short_priority.sum() + n.short_other.sum()) / (fp + fo)),
            'site_items_firm_short': int(((n.short_priority + n.short_other) > 0).sum()),
            'sites_priority_short': int(n[n.short_priority > 0].site_id.nunique()),
            'advisory_fcst_units': float(fc), 'advisory_fcst_gap_units': float(n.fcst_gap.sum()),
            'advisory_fcst_cover': float(1 - n.fcst_gap.sum() / fc)}
