# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current (REL) allocation by site/item and projected firm-due coverage."""
import pandas as pd

from common import (OUT, arriving_by_hub_item, arriving_supply, backend, coverage_table, current_plan,
                    current_rule_alloc, load, write_csv, write_json)

site = load('dim_site')
item = load('dim_item')
plans = load('alloc_plan')
cur, lines = current_plan()
lines = lines.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')

# What the REL plan assumed vs what arrives (ASN original vs formal notices)
asn_o = arriving_supply('original')
asn_b = arriving_supply('base')
hub_item = (lines.groupby(['hub_id', 'item_id', 'family_cd'], as_index=False).qty_alloc.sum()
            .merge(asn_o[['hub_id', 'item_id', 'asn_id', 'sup_id', 'qty_asn', 'eta_dt']], on=['hub_id', 'item_id'],
                   how='left')
            .merge(asn_b[['asn_id', 'qty_plan', 'qty_source', 'arrives_by_cutoff']], on='asn_id', how='left'))
hub_item['overcommit_vs_revised'] = hub_item.qty_alloc - hub_item.qty_plan
write_csv(hub_item, 'q2_plan_vs_supply_hub_item.csv')

arr = arriving_by_hub_item('base')
unplanned = arr.merge(lines[['hub_id', 'item_id']].drop_duplicates(), how='left', indicator=True)
unplanned = unplanned[unplanned._merge == 'left_only'].drop(columns='_merge').merge(item[['item_id', 'family_cd']])
write_csv(unplanned, 'q2_arriving_not_in_plan.csv')

# Coverage (a) plan on paper (original ASN quantities); (b) current rule on the units that actually arrive
paper = lines.rename(columns={'qty_alloc': 'units'})[['site_id', 'item_id', 'units']]
real, held = current_rule_alloc(arr)
cov_paper = coverage_table(paper)
cov_real = coverage_table(real)
for c, name in [(cov_paper, 'q2_coverage_plan_as_written.csv'), (cov_real, 'q2_coverage_plan_on_revised_supply.csv')]:
    c2 = c.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
    write_csv(c2, name)


def summ(c):
    c = c.merge(site[['site_id', 'hub_id']], on='site_id')
    return {'firm_due': int(c.firm_due.sum()), 'covered': int(c.firm_covered.sum()), 'short': int(c.firm_short.sum()),
            'coverage_pct': round(100 * c.firm_covered.sum() / c.firm_due.sum(), 2),
            'priority_due': int(c.prio_units.sum()), 'priority_short': int(c.prio_short.sum()),
            'lines_short': int((c.firm_short > 0).sum()),
            'covered_by_stock_alone': int(c[['firm_due', 'usable']].min(axis=1).sum()),
            'short_by_site': c.groupby('site_id').firm_short.sum().astype(int).to_dict(),
            'short_by_hub': c.groupby('hub_id').firm_short.sum().astype(int).to_dict()}


real_site = real.merge(site[['site_id', 'hub_id']]).merge(item[['item_id', 'family_cd']])
out = {
    'backend': backend(),
    'plans': plans.to_dict(orient='records'),
    'current_plan': {'plan_id': int(cur.plan_id), 'version': int(cur.version), 'status': cur.status_cd,
                     'created_ts': cur.created_ts, 'rule': 'highest version with status REL (SOP-114, DOC-00046)'},
    'plan_lines': int(len(lines)), 'plan_units': int(lines.qty_alloc.sum()),
    'plan_units_by_hub_family': lines.groupby(['hub_id', 'family_cd']).qty_alloc.sum().unstack().fillna(0)
    .astype(int).to_dict(orient='index'),
    'plan_units_by_site': lines.groupby('site_id').qty_alloc.sum().astype(int).to_dict(),
    'plan_hub_items': int(len(hub_item)),
    'plan_equals_original_asn_qty_on_all_hub_items': bool((hub_item.qty_alloc == hub_item.qty_asn).all()),
    'plan_overcommit_kestrel_units_vs_revised': int(hub_item.loc[hub_item.sup_id == 1, 'overcommit_vs_revised'].sum()),
    'plan_overcommit_by_hub_family': hub_item[hub_item.overcommit_vs_revised > 0].groupby(['hub_id', 'family_cd'])
    .overcommit_vs_revised.sum().unstack().fillna(0).astype(int).to_dict(orient='index'),
    'arriving_hub_items_not_in_plan': unplanned.to_dict(orient='records'),
    'arriving_units_not_in_plan': int(unplanned.arriving.sum()),
    'coverage_plan_as_written_original_asn': summ(cov_paper),
    'coverage_current_rule_on_revised_supply': summ(cov_real),
    'current_rule_on_revised_supply_units_by_hub_family': real_site.groupby(['hub_id', 'family_cd']).units.sum()
    .unstack().fillna(0).astype(int).to_dict(orient='index'),
    'note': 'Coverage = min(firm due, usable stock + allocated units) per site-item, priority lines first; '
            'ratio of totals. No lateral transfers between sites assumed.',
}
write_json(OUT / 'q2_summary.json', out)
print({k: v for k, v in out.items() if k.startswith('coverage') or 'overcommit' in k or 'not_in_plan' in k})
