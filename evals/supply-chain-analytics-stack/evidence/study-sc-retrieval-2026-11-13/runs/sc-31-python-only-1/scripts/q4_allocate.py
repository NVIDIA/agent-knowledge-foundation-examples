# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of the units that actually arrive by 2026-11-01 (revised per KCL-2026-118 / -R1).
Tiered waterfall (P1 firm > other firm > forecast net need > p80 buffer > overflow by forecast share), pro rata within tier.
Verified against an LP with the same tier weights solved by SciPy HiGHS (CPU control for cuOpt); LP arrays saved for cuOpt."""
import json
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from common import (sql, OUT, BACKEND, write_json, write_csv, firm_lines, fill_lines, coverage_summary,
                    waterfall_allocate, build_needs, TIERS)

LP_BACKEND = f'scipy {scipy.__version__} linprog(method=highs), CPU control for cuOpt'


def load_candidates(forecast_col='forecast', p80_col='forecast_p80'):
    site = sql('select site_id, hub_id from dim_site')
    item = sql('select item_id, family_cd from dim_item')
    fc = pd.read_csv(OUT / 'q4_forecast_wk20261102.csv')[['site_id', 'item_id', forecast_col, p80_col, 'history_class', 'base_fcst']]
    fc = fc.rename(columns={forecast_col: 'forecast', p80_col: 'forecast_p80'})
    fl = firm_lines()
    f = fl.assign(p1=fl.qty_ord.where(fl.priority, 0), oth=fl.qty_ord.where(~fl.priority, 0)).groupby(['site_id', 'item_id']).agg(
        firm_p1=('p1', 'sum'), firm_other=('oth', 'sum')).reset_index()
    pos = pd.read_csv(OUT / 'q1_site_item_position.csv')[['site_id', 'item_id', 'usable_ea']]
    c = fc.merge(f, on=['site_id', 'item_id'], how='outer').merge(pos, on=['site_id', 'item_id'], how='left')
    c = c.fillna({'forecast': 0, 'forecast_p80': 0, 'firm_p1': 0, 'firm_other': 0, 'usable_ea': 0, 'history_class': 'no_history'})
    c = c.merge(site, on='site_id').merge(item, on='item_id')
    return c, fl


def arrivals(qty_col='revised_qty', cutoff=True):
    sup = pd.read_csv(OUT / 'q1_asn_supply.csv')
    if cutoff:
        sup = sup[sup.arrives_by_cutoff]
    return sup.groupby(['hub_id', 'item_id'])[qty_col].sum()


def lp_check(cand, supply, tag):
    """Same tiers as LP: max sum w_t x_t, x_t <= need_t, sum_{site,t} x <= supply(hub,item). Overflow omitted (any split optimal)."""
    c = build_needs(cand)
    c = c[c.set_index(['hub_id', 'item_id']).index.isin(supply.index)].reset_index(drop=True)
    var = []
    for t, w in TIERS[:4]:
        v = c[['hub_id', 'item_id', 'site_id']].copy(); v['tier'] = t; v['ub'] = c[t]; v['w'] = w
        var.append(v[v.ub > 0])
    v = pd.concat(var, ignore_index=True)
    g = v.groupby(['hub_id', 'item_id']).ngroup().to_numpy()
    keys = v[['hub_id', 'item_id']].drop_duplicates().sort_values(['hub_id', 'item_id']).reset_index(drop=True)
    # ngroup is sorted by keys -> row r of keys
    A = csr_matrix((np.ones(len(v)), (g, np.arange(len(v)))), shape=(len(keys), len(v)))
    b = supply.reindex(pd.MultiIndex.from_frame(keys)).to_numpy(dtype=float)
    cvec = -v.w.to_numpy()
    bounds = np.column_stack([np.zeros(len(v)), v.ub.to_numpy()])
    Acoo = A.tocoo()
    np.savez(OUT / f'{tag}_lp_arrays.npz', c=cvec, A_ub_row=Acoo.row, A_ub_col=Acoo.col, A_ub_data=Acoo.data, A_ub_shape=np.array(A.shape),
             b_ub=b, lb=bounds[:, 0], ub=bounds[:, 1], integrality=np.zeros(len(v)), sense=np.array('maximize -c (c is negated for minimisation)'),
             backend=np.array(LP_BACKEND + '; arrays written for cuOpt, cuOpt did not run'))
    write_csv(f'{tag}_lp_variables.csv', v[['hub_id', 'item_id', 'site_id', 'tier', 'ub', 'w']], backend=LP_BACKEND + ' (arrays for cuOpt)')
    res = linprog(cvec, A_ub=A, b_ub=b, bounds=bounds, method='highs')
    v['x'] = res.x
    return res, v


if __name__ == '__main__':
    cand, fl = load_candidates()
    supply = arrivals()
    alloc, held = waterfall_allocate(cand, supply)
    out = alloc[alloc.units > 0][['site_id', 'item_id', 'units']].copy()
    out['units'] = out.units.astype(int)
    out = out.sort_values(['site_id', 'item_id'])
    write_csv('q4_proposed_allocation.csv', out)
    detail_cols = ['site_id', 'item_id', 'hub_id', 'family_cd', 'usable_ea', 'firm_p1', 'firm_other', 'forecast', 'forecast_p80', 'history_class',
                   'stock_after_firm'] + [t for t, _ in TIERS[:4]] + ['a_' + t for t, _ in TIERS] + ['units']
    write_csv('q4_allocation_detail.csv', alloc[alloc.units > 0][detail_cols])

    # validation
    site = sql('select site_id, hub_id from dim_site')
    chk = out.merge(site, on='site_id').groupby(['hub_id', 'item_id']).units.sum()
    over = (chk - supply.reindex(chk.index)).max()
    tot_supply = int(supply.sum()); tot_alloc = int(out.units.sum()); held_units = int(held.sum())

    # LP verification of tier totals
    res, v = lp_check(cand, supply, 'q4')
    lp_tier = v.groupby('tier').x.sum()
    wf_tier = {t: float(alloc['a_' + t].sum()) for t, _ in TIERS}

    # coverage vs current plan (scaled)
    stock = cand.set_index(['site_id', 'item_id']).usable_ea
    prop_fill = fill_lines(fl, stock.add(out.set_index(['site_id', 'item_id']).units, fill_value=0))
    write_csv('q4_firm_line_fill_proposed.csv', prop_fill)
    cur = pd.read_csv(OUT / 'q2_current_plan_scaled_to_arrivals.csv').set_index(['site_id', 'item_id']).units
    cur_fill = fill_lines(fl, stock.add(cur, fill_value=0))

    def fcst_cov(a):
        c = build_needs(cand).set_index(['site_id', 'item_id'])
        got = a.reindex(c.index).fillna(0)
        # units allocated beyond firm need count toward forecast
        firm_need = c.t1_p1_firm + c.t2_other_firm
        to_fc = (got - firm_need).clip(lower=0)
        covered = np.minimum(c.stock_after_firm + to_fc, c.forecast)
        return {'forecast_units': float(c.forecast.sum()), 'covered_units': float(covered.sum()),
                'coverage_pct': round(100 * covered.sum() / c.forecast.sum(), 2)}
    pa = out.set_index(['site_id', 'item_id']).units
    by_hub_family = out.merge(site, on='site_id').merge(sql('select item_id, family_cd from dim_item'), on='item_id').groupby(['hub_id', 'family_cd']).units.sum()
    hubs = sql('select hub_id, hub_cd from dim_hub').set_index('hub_id').hub_cd
    bhf = {}
    for (h, f), u in by_hub_family.items():
        bhf.setdefault(hubs[h], {})[f] = int(u)
    write_json('q4_allocation_summary.json', {
        'lp_backend': LP_BACKEND, 'allocation_file': 'outputs/q4_proposed_allocation.csv',
        'supply_units_arriving_by_cutoff': tot_supply, 'allocated_units': tot_alloc, 'held_at_hub_no_candidate_units': held_units,
        'held_hub_items': int(len(held)), 'max_over_allocation_vs_supply': float(over), 'rows': len(out), 'sites': int(out.site_id.nunique()),
        'tier_totals_waterfall': wf_tier, 'tier_totals_lp': lp_tier.to_dict(),
        'lp': {'status': int(res.status), 'message': res.message, 'objective': float(-res.fun), 'n_vars': len(v), 'n_constraints': int(len(supply)),
               'arrays': ['outputs/q4_lp_arrays.npz', 'outputs/q4_lp_variables.csv'],
               'waterfall_objective_tiers1_4': float(sum(wf_tier[t] * w for t, w in TIERS[:4]))},
        'firm_coverage_proposed': coverage_summary(prop_fill), 'firm_coverage_current_scaled': coverage_summary(cur_fill),
        'forecast_coverage_proposed': fcst_cov(pa), 'forecast_coverage_current_scaled': fcst_cov(cur),
        'by_family': out.merge(sql('select item_id, family_cd from dim_item'), on='item_id').groupby('family_cd').units.sum().to_dict(),
        'by_hub_family': bhf,
    })
    d = json.load(open(OUT / 'q4_allocation_summary.json'))
    print(json.dumps({k: d[k] for k in d if k != 'by_hub_family'}, indent=1))
