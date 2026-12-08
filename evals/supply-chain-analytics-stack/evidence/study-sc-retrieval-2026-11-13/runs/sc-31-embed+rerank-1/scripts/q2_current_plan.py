# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do?

Current plan per SOP-114 = highest version with status REL in alloc_plan (plan_id 2, v3, created 2026-10-23,
i.e. before the supplier notice of 2026-10-24). Coverage is projected two ways:
  A. plan as written (assumes every allocated unit arrives, i.e. the stale ASN quantities)
  B. plan's rule re-applied to what will actually arrive (equal split per hub-item over the plan's sites, using
     q1 expected quantities)
"""
import pandas as pd

from alloc_eval import coverage, equal_split, load_position, plan_sites, summarize
from common import OUT, pandas_backend, read, write_csv, write_json

BACKEND = pandas_backend()


def main():
    plans = read('alloc_plan')
    rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
    pid = int(rel.plan_id)
    pos = load_position()
    al = plan_sites(pid)
    item = read('dim_item')[['item_id', 'family_cd']]

    # rule identification: is the plan an equal split per hub-item?
    g = al.groupby(['hub_id', 'item_id']).qty_alloc
    rule_equal = bool(((g.transform('max') - g.transform('min')) <= 1).all())

    asn = pd.read_csv(OUT / 'q1_asn_expected.csv')
    ai = asn[asn.arrives_in_time].groupby(['hub_id', 'item_id'], as_index=False).agg(
        asn_units=('qty_ship', 'sum'), expected_units=('qty_expected', 'sum'))
    hp = al.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum().merge(ai, how='outer', indicator=True)
    plan_eq_asn = bool((hp.loc[hp._merge == 'both', 'qty_alloc'] == hp.loc[hp._merge == 'both', 'asn_units']).all())
    unalloc = hp[hp._merge == 'right_only']
    over = hp[hp._merge == 'both'].copy()
    over['over_allocated'] = over.qty_alloc - over.expected_units

    # A: as written
    a = al.rename(columns={'qty_alloc': 'units'})
    cA = coverage(a, pos)
    # B: current rule on what arrives
    sup = ai.rename(columns={'expected_units': 'units_in'})
    b = equal_split(sup, al)
    cB = coverage(b, pos)
    write_csv(b[['site_id', 'item_id', 'units']], 'q2_current_rule_on_arrivals.csv', BACKEND)

    def fam(c):
        f = c.groupby('family_cd')[['firm_due', 'cov_firm', 'firm_due_priority', 'cov_priority', 'units']].sum()
        f['firm_cov_pct'] = (100 * f.cov_firm / f.firm_due).round(2)
        return f.reset_index().to_dict('records')

    # firm-due site-items that the plan cannot reach at all
    fd = pos[pos.firm_due > 0].merge(al[['site_id', 'item_id']].assign(in_plan=True), how='left')
    fd = fd.merge(ai[['hub_id', 'item_id']].assign(asn_in_time=True), how='left')
    reach = {
        'site_items_with_firm_due': int(len(fd)),
        'in_plan': int(fd.in_plan.fillna(False).sum()),
        'not_in_plan_but_hub_item_has_in_time_asn': int((fd.in_plan.isna() & fd.asn_in_time.fillna(False)).sum()),
        'no_in_time_asn_for_hub_item': int(fd.asn_in_time.isna().sum()),
        'firm_units_no_in_time_asn': int(fd.loc[fd.asn_in_time.isna(), 'firm_due'].sum()),
        'net_need_units_no_in_time_asn': int(fd.loc[fd.asn_in_time.isna(), 'net_need'].sum()),
    }
    by_site = al.groupby('site_id').qty_alloc.sum()
    out = {
        'backend': BACKEND,
        'current_plan': {'plan_id': pid, 'version': int(rel.version), 'status': rel.status_cd, 'created': rel.created_ts,
                         'why': 'SOP-114 (DOC-07120): current plan = highest version with status REL; plan 3 v4 is WIP draft, plan 1 v2 ARC archived'},
        'other_plans_units': read('alloc_line').groupby('plan_id').qty_alloc.sum().astype(int).to_dict(),
        'plan_lines': int(len(al)), 'plan_sites': int(al.site_id.nunique()), 'plan_hub_items': int(len(hp[hp._merge != 'right_only'])),
        'plan_units': int(al.qty_alloc.sum()),
        'rule_identified': 'equal split of each hub-item ASN quantity across the plan sites (max-min <= 1 unit)' if rule_equal else 'not equal split',
        'plan_equals_pre_notice_asn_quantities': plan_eq_asn,
        'in_time_hub_items_with_no_plan_lines': {'hub_items': int(len(unalloc)), 'asn_units': int(unalloc.asn_units.sum()),
                                                 'expected_units': int(unalloc.expected_units.sum())},
        'over_allocation_vs_expected_arrivals': {'hub_items_over': int((over.over_allocated > 0).sum()),
                                                 'units_over': int(over.over_allocated.clip(lower=0).sum())},
        'site_alloc_units_distribution': by_site.describe().round(1).to_dict(),
        'A_plan_as_written': summarize(cA),
        'A_by_family': fam(cA),
        'B_current_rule_on_actual_arrivals': summarize(cB),
        'B_by_family': fam(cB),
        'reachability_of_firm_due': reach,
        'note': 'Coverage = min(firm due, usable stock + allocated receipts) per site-item, stock netted to priority-account orders first. Firm due = R/STD lines req_dt <= 2026-11-02.',
    }
    write_json('q2_current_plan.json', out)
    for k in ['A_plan_as_written', 'B_current_rule_on_actual_arrivals', 'reachability_of_firm_due',
              'in_time_hub_items_with_no_plan_lines', 'over_allocation_vs_expected_arrivals']:
        print(k, out[k])
    print(out['rule_identified'], plan_eq_asn)


if __name__ == '__main__':
    main()
