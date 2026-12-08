# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive (expected in-time ASN units after supplier notices).

Policy (proposal, for review): within each hub-item, fill (1) priority-account firm orders, (2) all other firm
orders, (3) the advisory forecast for week 2026-11-02, each net of usable stock; within a tier, ration in proportion
to each site's gap; any remainder goes in proportion to firm+forecast. The tier totals are certified against the
lexicographic LP (HiGHS, CPU control for cuOpt) on identical inputs.
"""
import json

import numpy as np
import pandas as pd

from alloc_eval import coverage, equal_split, load_position, plan_sites, summarize, waterfall
from common import OUT, pandas_backend, write_csv, write_json
from lp_alloc import objective, solve

BACKEND = pandas_backend()


def build_req(pos, fc_col='fcst_used'):
    fc = pd.read_csv(OUT / 'q4_forecast_2026-11-02.csv')[['site_id', 'item_id', fc_col]]
    req = pos.merge(fc, how='left').fillna({fc_col: 0})
    req['L1'] = req.firm_due_priority
    req['L2'] = req.firm_due
    req['L3'] = req.firm_due + np.round(req[fc_col]).astype(int)
    return req


def current_rule(supply, pos, sites):
    """Equal split over the plan's sites; hub-items the plan never listed are split over all sites stocking the
    item at that hub (generous reading: the actual v3 plan leaves those units unallocated)."""
    a = equal_split(supply, sites)
    missing = supply.merge(a[['hub_id', 'item_id']].drop_duplicates(), how='left', indicator=True)
    missing = missing[missing._merge == 'left_only'].drop(columns='_merge')
    b = equal_split(missing, pos[['site_id', 'hub_id', 'item_id']])
    return pd.concat([a, b], ignore_index=True)


def main():
    pos = load_position()
    req = build_req(pos)
    sup = pd.read_csv(OUT / 'q1_hub_item_supply.csv').rename(columns={'supply_expected': 'units_in'})
    sites = plan_sites(2)

    info, xlp, _ = solve(req, sup, tag='q4_base')
    assert info['status'] == 0, info
    prop = waterfall(sup, req, ['L1', 'L2', 'L3'])
    lvl = req[['site_id', 'item_id', 'L1', 'L2', 'L3']]
    cov_p = coverage(prop, pos)
    obj_wf = objective(cov_p[['site_id', 'item_id', 'stock', 'units']], lvl)
    lp_full = req[['site_id', 'item_id', 'stock']].merge(xlp.rename(columns={'units_lp': 'units'})[['site_id', 'item_id', 'units']], how='left').fillna({'units': 0})
    obj_lp = objective(lp_full, lvl)
    gap = {l: round(obj_wf[l] - obj_lp[l], 3) for l in obj_lp}

    cur = current_rule(sup, pos, sites)
    cov_c = coverage(cur, pos)
    obj_cur = objective(cov_c[['site_id', 'item_id', 'stock', 'units']], lvl)

    # conservation: every arriving unit allocated where a site exists for the hub-item
    chk = prop.groupby(['hub_id', 'item_id']).units.sum().rename('alloc').reset_index().merge(sup, how='right').fillna({'alloc': 0})
    stranded = chk[chk.alloc != chk.units_in]

    alloc = prop[prop.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
    write_csv(alloc, 'q4_proposed_allocation.csv', BACKEND)
    write_csv(cur[cur.units > 0][['site_id', 'item_id', 'units']], 'q4_current_rule_allocation.csv', BACKEND)

    fam = prop.merge(pos[['site_id', 'item_id', 'family_cd']], how='left')
    by_hf = fam.groupby(['hub_id', 'family_cd']).units.sum().unstack(fill_value=0)
    lv = req.assign(fc=req.L3 - req.L2)

    def tier_cov(c):
        d = c.merge(lv[['site_id', 'item_id', 'L3']], how='left')
        avail = d.stock + d.units
        return {'firm_plus_fcst_req': int(d.L3.sum()), 'covered': int(np.minimum(d.L3, avail).sum()),
                'pct': round(100 * np.minimum(d.L3, avail).sum() / d.L3.sum(), 2)}

    cmp_sites = cov_p[['site_id', 'item_id', 'short_firm', 'short_priority']].merge(
        cov_c[['site_id', 'item_id', 'short_firm', 'short_priority']], on=['site_id', 'item_id'], suffixes=('_prop', '_cur'))
    def fam_cov(c):
        d = c.merge(lv[['site_id', 'item_id', 'L3']], how='left')
        d['cov3'] = np.minimum(d.L3, d.stock + d.units)
        g = d.groupby('family_cd')[['firm_due', 'cov_firm', 'L3', 'cov3', 'units']].sum()
        g['firm_cov_pct'] = (100 * g.cov_firm / g.firm_due).round(2)
        g['firm_plus_fcst_cov_pct'] = (100 * g.cov3 / g.L3).round(2)
        return g.reset_index().to_dict('records')

    res = {
        'by_family': {'proposed': fam_cov(cov_p), 'current_rule_same_supply': fam_cov(cov_c)},
        'backend': BACKEND + '; ' + info['solver'],
        'inputs': {'supply': 'outputs/q1_hub_item_supply.csv supply_expected (ASN eta <= 2026-11-01, KCL-2026-118 + R1 applied)',
                   'stock_and_firm': 'outputs/q1_site_item_position.csv', 'forecast': 'outputs/q4_forecast_2026-11-02.csv fcst_used (RF where supported, else 0)',
                   'evidence_classes': {'L1/L2': 'firm orders (observed)', 'L3 - L2': 'advisory model forecast (estimate)', 'stock': 'observed snapshot 2026-10-26'}},
        'lp': info,
        'objective_shortfall_units': {'proposed_waterfall': obj_wf, 'lp_relaxation': obj_lp, 'waterfall_minus_lp': gap,
                                      'current_rule_same_supply': obj_cur},
        'lp_certifies_waterfall_tiers': all(abs(v) < 1.0 + 1e-6 * max(1, obj_lp[k]) for k, v in gap.items() if k != 'L3') and abs(gap['L3']) <= 0.001 * obj_lp['L3'] + len(sup),
        'proposed': summarize(cov_p) | {'firm_plus_fcst': tier_cov(cov_p)},
        'current_rule_same_supply': summarize(cov_c) | {'firm_plus_fcst': tier_cov(cov_c)},
        'site_items_better_firm': int((cmp_sites.short_firm_prop < cmp_sites.short_firm_cur).sum()),
        'site_items_worse_firm': int((cmp_sites.short_firm_prop > cmp_sites.short_firm_cur).sum()),
        'allocated_units': int(prop.units.sum()), 'arriving_units': int(sup.units_in.sum()),
        'stranded_hub_items(no site stocks the item)': {'n': int(len(stranded)), 'units': int((stranded.units_in - stranded.alloc).sum())},
        'allocation_rows': int(len(alloc)), 'allocation_file': 'outputs/q4_proposed_allocation.csv',
        'by_hub_family_units': {int(h): {f: int(v) for f, v in row.items() if v} for h, row in by_hf.iterrows()},
    }
    write_json('q4_allocation.json', res)
    print(json.dumps({k: res[k] for k in ['objective_shortfall_units', 'lp_certifies_waterfall_tiers', 'proposed', 'current_rule_same_supply',
                                          'site_items_better_firm', 'site_items_worse_firm', 'allocated_units', 'arriving_units',
                                          'stranded_hub_items(no site stocks the item)']}, indent=1, default=str))
    print({k: info[k] for k in ['status', 'n_vars', 'n_rows', 'max_constraint_violation']})


if __name__ == '__main__':
    main()
