# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: What does today's plan do? Current plan = highest-version REL plan (SOP-114). Coverage of firm due orders,
as written (original ASN quantities) and under the current pro-rata rule applied to the revised arrivals."""
import pandas as pd

from common import OUT, backend, coverage, prorata_scale, sql, write_json

BK = backend()
plans = sql('select * from alloc_plan')
rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
plan_id = int(rel.plan_id)
plan = sql('select l.site_id, l.item_id, l.qty_alloc, s.hub_id, i.family_cd from alloc_line l '
           'join dim_site s using(site_id) join dim_item i using(item_id) where plan_id = ?', (plan_id,))

asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
arr = asn[asn.arrives_by_cutoff]
sup = arr.groupby(['hub_id', 'item_id'], as_index=False).agg(asn_qty=('qty_ship', 'sum'),
                                                             supply=('qty_effective', 'sum'))
firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
stock = pd.read_parquet(OUT / 'q1_stock_usable.parquet')

# reconcile plan totals with ASN quantities
rec = plan.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum().merge(sup, on=['hub_id', 'item_id'],
                                                                                 how='outer', indicator=True)
recon = {'hub_items_in_plan': int((rec._merge != 'right_only').sum()),
         'hub_items_with_arrivals': int((rec._merge != 'left_only').sum()),
         'plan_equals_original_asn': int((rec.qty_alloc == rec.asn_qty).sum()),
         'plan_exceeds_revised_supply': int((rec.qty_alloc > rec.supply).sum()),
         'over_commit_units': int((rec.qty_alloc - rec.supply).clip(lower=0).sum())}

# as written
plan['units'] = plan.qty_alloc
cov_written = coverage(plan, firm, stock)
# current rule on revised supply
scaled = prorata_scale(plan.drop(columns='units'), sup)
scaled[['site_id', 'item_id', 'hub_id', 'family_cd', 'qty_alloc', 'units']].to_parquet(
    OUT / 'q2_current_rule_on_revised_supply.parquet', index=False)
cov_scaled = coverage(scaled, firm, stock)
cov_stock = coverage(plan.assign(units=0), firm, stock)


def summ(c):
    return {'firm_units': int(c.firm_units.sum()), 'covered': int(c.covered.sum()), 'short': int(c.short.sum()),
            'fill_rate': round(c.covered.sum() / c.firm_units.sum(), 4),
            'priority_units': int(c.prio_units.sum()), 'priority_short': int(c.prio_short.sum()),
            'site_items_short': int((c.short > 0).sum()), 'sites_short': int(c.loc[c.short > 0, 'site_id'].nunique())}


sites = sql('select site_id, hub_id from dim_site')
items = sql('select item_id, family_cd from dim_item')
by_family = []
for name, c in [('stock_only', cov_stock), ('plan_as_written', cov_written), ('current_rule_revised', cov_scaled)]:
    g = c.merge(items, on='item_id').groupby('family_cd')[['firm_units', 'covered', 'short', 'prio_short']].sum()
    g['case'] = name
    by_family.append(g.reset_index())
by_family = pd.concat(by_family)
by_family.to_csv(OUT / 'q2_coverage_by_family.csv', index=False)
site_item = cov_scaled.merge(cov_written[['site_id', 'item_id', 'covered']], on=['site_id', 'item_id'],
                             suffixes=('', '_as_written'))
site_item.to_parquet(OUT / 'q2_coverage_site_item.parquet', index=False)
plan_by_hub_family = plan.groupby(['hub_id', 'family_cd']).qty_alloc.sum().unstack(fill_value=0)
plan_by_hub_family.to_csv(OUT / 'q2_plan_by_hub_family.csv')

out = {'backend': BK, 'current_plan': rel.to_dict(),
       'other_plans': plans[plans.plan_id != plan_id].to_dict('records'),
       'plan_lines': len(plan), 'plan_units': int(plan.qty_alloc.sum()),
       'plan_units_by_family': plan.groupby('family_cd').qty_alloc.sum().astype(int).to_dict(),
       'reconciliation_vs_asn': recon,
       'coverage': {'stock_only': summ(cov_stock), 'plan_as_written_original_asn': summ(cov_written),
                    'current_rule_on_revised_supply': summ(cov_scaled)},
       'assumptions': ['usable stock (status 10) at the site serves firm due orders first',
                       'allocated arrivals reach the site by the need-by date (no hub-to-site lead times in data)',
                       'current rule under a cut = pro-rata scaling of the released plan per hub-item']}
write_json('q2_summary.json', out)
print(pd.Series(recon)); print(pd.DataFrame(out['coverage']).T); print(by_family)
