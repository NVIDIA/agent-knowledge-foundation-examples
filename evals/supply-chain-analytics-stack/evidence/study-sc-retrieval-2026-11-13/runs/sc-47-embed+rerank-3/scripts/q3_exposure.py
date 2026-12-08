# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's plan (executable on revised supply), why, and Kestrel dependence.

Short = firm due units not covered by usable stock + executable current-plan allocation (q2).
Cause per short site x item (hub-level test, deterministic):
  no_arrival        - no ASN for that hub x item arrives by the receipt cutoff
  hub_supply_short  - revised hub arrivals < hub's total firm net need (no allocation rule could cover all)
  plan_misdirected  - hub arrivals would cover hub firm net need, but the plan sent units elsewhere
Kestrel dependence = share of a site's (or hub's) planned inbound units sourced from Kestrel (sup_id 1),
plus revised-vs-original cut. Outputs: outputs/q3_site_exposure.csv, q3_hub_family.csv, q3_summary.json
"""
import numpy as np
from common import *

cov = pd.read_csv(OUT / 'q2_plan_coverage.csv')
sup = pd.read_csv(OUT / 'q1_supply.csv')
sup = sup[sup.arrives_by_cutoff]
site, hub, cust = table('dim_site'), table('dim_hub'), table('dim_customer')
firm_lines = pd.read_csv(OUT / 'q1_firm_lines.csv')

cov['short'] = cov.firm_qty - cov.cov_executable
cov['net_need'] = (cov.firm_qty - cov.usable_ea).clip(lower=0)
hub_need = cov.groupby(['hub_id', 'item_id']).net_need.sum().rename('hub_net_need')
hs = sup.groupby(['hub_id', 'item_id']).agg(rev=('revised_qty', 'sum'), orig=('qty_ship', 'sum'),
                                            kestrel=('sup_id', lambda s: bool((s == DISRUPTED_SUP).any()))).reset_index()
cov = cov.merge(hub_need.reset_index(), on=['hub_id', 'item_id']).merge(hs, on=['hub_id', 'item_id'], how='left')
cov['rev'] = cov.rev.fillna(0)
cov['kestrel'] = cov.kestrel.astype('boolean').fillna(False).astype(bool)
cov['short_k'] = (cov.firm_qty - cov.cov_executable).where(cov.kestrel, 0)
short = cov.short > 1e-6
cov['cause'] = None
allsup = pd.read_csv(OUT / 'q1_supply.csv')
late = allsup[~allsup.arrives_by_cutoff][['hub_id', 'item_id']].drop_duplicates().assign(late_asn=True)
cov = cov.merge(late, on=['hub_id', 'item_id'], how='left')
cov['late_asn'] = cov.late_asn.astype('boolean').fillna(False).astype(bool)
cov.loc[short & (cov.rev == 0) & cov.late_asn, 'cause'] = 'only_late_asn(after cutoff)'
cov.loc[short & (cov.rev == 0) & ~cov.late_asn, 'cause'] = 'no_asn_open'
cov.loc[short & (cov.rev > 0) & (cov.rev < cov.hub_net_need), 'cause'] = 'hub_supply_short'
cov.loc[short & (cov.rev > 0) & (cov.rev >= cov.hub_net_need), 'cause'] = 'plan_misdirected'
cov.to_csv(OUT / 'q3_site_item_short.csv', index=False)

# priority customers' firm lines (table tier P1 + contract amendments in force by need-by)
pc = pd.read_csv(OUT / 'q1_priority_customers.csv')
prio_ids = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(pc.loc[pc.in_force_by_need_by, 'cust_id'])
firm_lines['priority'] = firm_lines.cust_id.isin(prio_ids)
pr = firm_lines.groupby(['site_id', 'item_id']).apply(lambda g: g.loc[g.priority, 'qty_ord'].sum(), include_groups=False).rename('priority_firm')
cov = cov.merge(pr.reset_index(), on=['site_id', 'item_id'], how='left')

# Kestrel dependence by site: share of planned inbound (current plan, original basis) from Kestrel hub-items
al = table('alloc_line')
al = al[al.plan_id == 2].merge(site[['site_id', 'hub_id']], on='site_id').merge(hs, on=['hub_id', 'item_id'], how='left')
al['kestrel_units'] = al.qty_alloc.where(al.kestrel.astype('boolean').fillna(False).astype(bool), 0)
al['exec_units'] = al.qty_alloc * (al.rev / al.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')).clip(upper=1).fillna(0)
dep = al.groupby('site_id').agg(plan_units=('qty_alloc', 'sum'), kestrel_plan_units=('kestrel_units', 'sum'),
                                exec_units=('exec_units', 'sum'))
dep['kestrel_share'] = dep.kestrel_plan_units / dep.plan_units
dep['inbound_cut_units'] = dep.plan_units - dep.exec_units
s = cov.groupby('site_id').agg(firm_units=('firm_qty', 'sum'), short_units=('short', 'sum'),
                               short_kestrel_items=('short_k', 'sum'),
                               priority_firm=('priority_firm', 'sum'))
site_exp = site[['site_id', 'site_cd', 'site_nm', 'region_cd', 'hub_id']].merge(s.reset_index(), on='site_id', how='left') \
    .merge(dep.reset_index(), on='site_id', how='left').merge(hub[['hub_id', 'hub_cd']], on='hub_id').fillna(0)
site_exp['fill'] = 1 - site_exp.short_units / site_exp.firm_units.replace(0, np.nan)
site_exp['kestrel_hub_revised'] = site_exp.hub_id <= 18
site_exp = site_exp.sort_values('short_units', ascending=False)
site_exp.to_csv(OUT / 'q3_site_exposure.csv', index=False)

hf = cov.groupby(['hub_id', 'family_cd']).agg(firm=('firm_qty', 'sum'), short=('short', 'sum')).reset_index()
hf = hf.merge(hub[['hub_id', 'hub_cd']], on='hub_id')
cut = sup.groupby(['hub_id', 'family_cd'])[['qty_ship', 'revised_qty']].sum().reset_index()
hf = hf.merge(cut, on=['hub_id', 'family_cd'], how='left')
hf['fill'] = 1 - hf.short / hf.firm
hf.to_csv(OUT / 'q3_hub_family.csv', index=False)

causes = cov[short].groupby('cause').short.agg(['size', 'sum']).rename(columns={'size': 'site_items', 'sum': 'units'})
fam = cov.groupby('family_cd').agg(firm=('firm_qty', 'sum'), short=('short', 'sum'))
fam['fill'] = 1 - fam.short / fam.firm
hubs = cov.assign(revised_hub=cov.hub_id <= 18).groupby('revised_hub').agg(firm=('firm_qty', 'sum'), short=('short', 'sum'))
hubs['fill'] = 1 - hubs.short / hubs.firm
summary = {
    'backend': backend(),
    'short_units_total': round(float(cov.short.sum()), 1),
    'sites_with_shortfall': int((site_exp.short_units > 1e-6).sum()),
    'sites_with_firm_due': int((site_exp.firm_units > 0).sum()),
    'causes': causes.round(1).to_dict('index'),
    'by_family': fam.round(4).to_dict('index'),
    'kestrel_revised_hubs_1_18_vs_others': hubs.round(4).rename(index={True: 'hubs_1_18', False: 'hubs_19_30'}).to_dict('index'),
    'priority_firm_units': int(cov.priority_firm.sum()),
    'priority_short_units': round(float(np.minimum(cov.priority_firm.fillna(0), cov.short).sum()), 1),
    'n_priority_customers': len(prio_ids),
    'top_sites': site_exp.head(10)[['site_id', 'site_cd', 'hub_cd', 'firm_units', 'short_units', 'fill', 'kestrel_share', 'inbound_cut_units']].round(3).to_dict('records'),
    'worst_hub_family': hf.sort_values('short', ascending=False).head(10).round(3).to_dict('records'),
    'mean_kestrel_share_sites_hubs_1_18': round(float(site_exp[site_exp.hub_id <= 18].kestrel_share.mean()), 4),
    'mean_kestrel_share_sites_hubs_19_30': round(float(site_exp[site_exp.hub_id > 18].kestrel_share.mean()), 4),
    'kestrel_inbound_cut_units': round(float(dep.inbound_cut_units.sum()), 1),
}
write_json('q3_summary.json', summary)
print(json.dumps(summary, indent=1, default=str))
