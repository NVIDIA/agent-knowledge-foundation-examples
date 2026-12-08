# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what today's plan does. Current plan = highest-version REL plan (plan_id 2, v3; SOP-114).
Coverage of firm due orders (by 2026-11-02) from usable stock + plan allocation, evaluated two ways:
  as_written: plan quantities as released (they assume original ASN quantities, i.e. ignore the Kestrel cut);
  realized:   plan shares applied to what actually arrives (KCL-2026-118 + R1), largest-remainder rounding.
"""
import json
import pandas as pd
from common import load_base, supply, current_rule, evaluate, OUT, CSV, PD_BACKEND

si, site, item, hub = load_base()
sup = supply('base')
plans = pd.read_csv(CSV / 'alloc_plan.csv')
plan_alloc = si[si.qty_alloc > 0][['site_id', 'item_id', 'qty_alloc']].rename(columns={'qty_alloc': 'units'})
d_w, m_w = evaluate(si, plan_alloc, sup.assign(supply=sup.asn_original))
real = current_rule(si, sup)
d_r, m_r = evaluate(si, real, sup)
real.to_csv(OUT / 'q2_current_rule_realized_alloc.csv', index=False)

# plan vs arriving at hub-item level
pl = plan_alloc.merge(site[['site_id', 'hub_id']], on='site_id').groupby(['hub_id', 'item_id'], as_index=False).units.sum()
x = sup.merge(pl, on=['hub_id', 'item_id'], how='outer').fillna(0)
over = x[x.units > x.supply]
fam = x.groupby('family_cd').agg(plan_units=('units', 'sum'), asn_original=('asn_original', 'sum'), arriving=('supply', 'sum'))
fam['plan_minus_arriving'] = fam.plan_units - fam.arriving

def by(d, key):
    g = d.groupby(key).agg(firm_due=('firm', 'sum'), covered=('cov_prio', 'sum'), cov_o=('cov_firm', 'sum'), short=('short_firm', 'sum'))
    g['covered'] = g.covered + g.cov_o
    g['fill_rate'] = (g.covered / g.firm_due).round(4)
    return g.drop(columns='cov_o')

for name, d in (('as_written', d_w), ('realized', d_r)):
    d.merge(hub[['hub_id', 'hub_cd']], on='hub_id')[['site_id', 'hub_cd', 'item_id', 'family_cd', 'usable_ea', 'firm_prio', 'firm_other',
                                                     'units', 'cov_prio', 'cov_firm', 'short_firm']].to_csv(OUT / f'q2_coverage_{name}.csv', index=False)
fam_cov = pd.concat({'as_written': by(d_w, 'family_cd'), 'realized': by(d_r, 'family_cd')}, axis=1)
fam_cov.to_csv(OUT / 'q2_coverage_by_family.csv')
res = {'backend': PD_BACKEND, 'plans': plans.to_dict('records'), 'current_plan': 'plan_id 2 (version 3, REL, 2026-10-23T16:30)',
       'not_used': {'plan_id 3': 'v4 WIP draft (SOP-114: drafts are not current)', 'plan_id 1': 'v2 ARC archived'},
       'plan_lines': int(len(plan_alloc)), 'plan_units': int(plan_alloc.units.sum()),
       'plan_rule_observed': 'each hub-item ASN quantity (original, pre-cut) split near-equally across a stocking subset of the hub sites',
       'plan_hub_items': int(len(pl)), 'arriving_hub_items_without_plan_lines': int(((x.units == 0) & (x.supply > 0)).sum()),
       'arriving_units_without_plan_lines': int(x[(x.units == 0)].supply.sum()),
       'hub_items_plan_exceeds_arrival': int(len(over)), 'units_plan_exceeds_arrival': int((over.units - over.supply).sum()),
       'family_plan_vs_arrival': fam.reset_index().to_dict('records'),
       'coverage_as_written': m_w, 'coverage_realized': m_r,
       'firm_site_items_without_plan_line': int(((si.firm > 0) & (si.qty_alloc == 0)).sum()),
       'firm_site_items_short_before_alloc': int(((si.need_prio + si.need_firm) > 0).sum()),
       'firm_units_short_before_alloc': int((si.need_prio + si.need_firm).sum())}
json.dump(res, open(OUT / 'q2_current_plan.json', 'w'), indent=1)
print(json.dumps(res, indent=1)); print(fam_cov)
