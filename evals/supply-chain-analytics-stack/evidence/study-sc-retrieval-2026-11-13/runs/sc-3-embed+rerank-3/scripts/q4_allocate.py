# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of the units that will actually arrive (revised ASNs, ETA <= 2026-11-01).

Policy in alloc_lib.proposed (P1 firm -> other firm -> forecast-cover water-fill). The same problem is written as
an LP (SciPy HiGHS, CPU control for cuOpt) and solved as an independent certificate that the tiered allocation
attains the LP optimum of the lexicographic objective; LP arrays are saved for a cuOpt replay.
"""
import json
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog
from common import OUT, q, dump, backend
from alloc_lib import proposed, equal_split, evaluate


def build_inputs():
    site = q('select site_id,hub_id from dim_site')
    fc = pd.read_parquet(OUT / 'q4_forecast.parquet')
    fc = fc[fc.target_week == '2026-11-02'][['site_id', 'item_id', 'fcst', 'method']].rename(columns={'fcst': 'F'})
    stock = pd.read_parquet(OUT / 'q1_stock_by_status.parquet')[['site_id', 'item_id', 'usable']].rename(columns={'usable': 'U'})
    dem = pd.read_parquet(OUT / 'q1_firm_demand.parquet').rename(columns={'firm_due': 'D', 'firm_due_p1': 'D1'})
    base = fc.merge(site, on='site_id').merge(stock, on=['site_id', 'item_id'], how='left').merge(dem, on=['site_id', 'item_id'], how='left')
    base[['U', 'D', 'D1']] = base[['U', 'D', 'D1']].fillna(0).astype(int)
    assert len(dem.merge(fc, on=['site_id', 'item_id'])) == len(dem), 'firm demand at non-carrying site-items'
    return base


def supply_from(asn):
    return asn[asn.arrives].groupby(['hub_id', 'item_id']).qty_expected.sum().rename('S').reset_index()


def lp_certificate(d, tag):
    """max 1e6*sum c1 + 1e3*sum c2 + sum_h t_h  s.t. sum_s x = S_h; c1+c2 <= x; t_h F_s - x + c1 + c2 <= free_s."""
    n = len(d); g = d.groupby(['hub_id', 'item_id']).ngroup().values; G = g.max() + 1
    Fg = np.bincount(g, d.F.values, G); has_t = Fg > 0
    tidx = -np.ones(G, int); tidx[has_t] = np.arange(has_t.sum()); nt = int(has_t.sum())
    nv = 3 * n + nt  # [x | c1 | c2 | t]
    c = np.concatenate([np.zeros(n), -1e6 * np.ones(n), -1e3 * np.ones(n), -np.ones(nt)])
    r = np.arange(n)
    A1 = sp.csr_matrix((np.concatenate([-np.ones(n), np.ones(n), np.ones(n)]),
                        (np.tile(r, 3), np.concatenate([r, n + r, 2 * n + r]))), shape=(n, nv))
    m = (d.F.values > 0) & has_t[g]; rm = r[m]; k = len(rm); rr = np.arange(k)
    A2 = sp.csr_matrix((np.concatenate([d.F.values[m], -np.ones(k), np.ones(k), np.ones(k)]),
                        (np.tile(rr, 4), np.concatenate([3 * n + tidx[g[m]], rm, n + rm, 2 * n + rm]))), shape=(k, nv))
    A_ub = sp.vstack([A1, A2]).tocsr(); b_ub = np.concatenate([np.zeros(n), d.free.values[m].astype(float)])
    A_eq = sp.csr_matrix((np.ones(n), (g, r)), shape=(G, nv)); b_eq = np.bincount(g, None, G) * 0.0
    b_eq = d.groupby(['hub_id', 'item_id']).S.first().values.astype(float)
    lb = np.zeros(nv); ub = np.concatenate([np.full(n, np.inf), d.n1.values, d.n2.values, np.full(nt, np.inf)])
    np.savez_compressed(OUT / f'{tag}_lp_arrays.npz', c=c, A_ub_data=A_ub.data, A_ub_indices=A_ub.indices, A_ub_indptr=A_ub.indptr,
                        A_ub_shape=A_ub.shape, b_ub=b_ub, A_eq_data=A_eq.data, A_eq_indices=A_eq.indices, A_eq_indptr=A_eq.indptr,
                        A_eq_shape=A_eq.shape, b_eq=b_eq, lb=lb, ub=ub, integrality=np.zeros(nv, int),
                        var_layout=np.array(['x[n]', 'c1[n]', 'c2[n]', 't[nt]']), n=n, nt=nt)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=np.column_stack([lb, ub]), method='highs')
    out = {'status': int(res.status), 'message': res.message, 'n_vars': nv, 'n_ub': A_ub.shape[0], 'n_eq': A_eq.shape[0]}
    if res.status == 0:
        x = res.x
        out.update({'lp_p1_units': float(x[n:2 * n].sum()), 'lp_firm_other_units': float(x[2 * n:3 * n].sum()),
                    'lp_sum_t': float(x[3 * n:].sum()), 'objective': float(res.fun)})
        tt = d.groupby(['hub_id', 'item_id']).t.first().values[has_t]
        out['heuristic_sum_t'] = float(np.nansum(tt))
        out['heuristic_p1_units'] = float(d.x1.sum()); out['heuristic_firm_other_units'] = float(d.x2.sum())
        out['max_abs_t_gap'] = float(np.nanmax(np.abs(np.nan_to_num(tt, nan=0) - x[3 * n:])))
    return out


if __name__ == '__main__':
    base = build_inputs()
    asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
    S = supply_from(asn)
    d = proposed(base, S)
    # independent feasibility checks
    chk = d.groupby(['hub_id', 'item_id']).agg(u=('units', 'sum'), S=('S', 'first'))
    assert (chk.u == chk.S).all() and (d.units >= 0).all()
    unalloc = S.merge(base[['hub_id', 'item_id']].drop_duplicates(), how='left', indicator=True).query('_merge=="left_only"')
    cert = lp_certificate(d, 'q4')
    alloc = d[d.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
    alloc.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
    d.to_parquet(OUT / 'q4_proposed_detail.parquet')
    cur = equal_split(base[['site_id', 'hub_id', 'item_id']], S)
    ev = [evaluate(base, cur, 'current_rule_equal_split'), evaluate(base, d, 'proposed_tiered')]
    item = q('select item_id,family_cd from dim_item'); hub = q('select hub_id,hub_cd from dim_hub')
    hf = d.merge(item, on='item_id').merge(hub, on='hub_id').pivot_table(index='hub_cd', columns='family_cd', values='units', aggfunc='sum', fill_value=0)
    hf.to_csv(OUT / 'q4_alloc_by_hub_family.csv')
    tiers = {'p1_units': int(d.x1.sum().round()), 'firm_other_units': int(d.x2.sum().round()), 'forecast_cover_units': int(d.x3.sum().round())}
    dump('q4_allocation_summary.json', {
        'backend': f'{backend()}; LP certificate SciPy {scipy.__version__} HiGHS (linprog), CPU control for cuOpt',
        'allocation_file': 'outputs/q4_proposed_allocation.csv', 'rows': len(alloc), 'units_allocated': int(alloc.units.sum()),
        'units_arriving': int(S.S.sum()), 'unallocatable_hub_items_no_carrying_site': len(unalloc),
        'unallocatable_units_held_at_hub': int(unalloc.S.sum()), 'tiers': tiers, 'lp_certificate': cert,
        'evaluation_same_inputs': ev, 'forecast_used': 'outputs/q4_forecast.parquet target_week 2026-11-02 (HGB / SNG fallback)',
        'assumptions': ['no stock transfers between sites; stock netted against firm due first',
                        'P1 lines are filled first from site stock and allocation (site fulfilment instruction)',
                        'forecast cover is advisory; firm orders are hard priority']})
    print(json.dumps(cert, indent=1)); print(pd.DataFrame(ev).T); print(tiers, len(unalloc), int(unalloc.S.sum()))
