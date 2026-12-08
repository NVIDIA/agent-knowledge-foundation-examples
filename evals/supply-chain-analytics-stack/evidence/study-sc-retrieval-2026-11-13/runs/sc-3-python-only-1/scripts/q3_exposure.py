# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, and why? Exposure by site, hub and family; dependence on Kestrel (sup_id 1).

Shortfall = firm due units not covered by usable stock + current-rule allocation of what actually arrives (Q2 as_arrives).
Each short site-item gets one root cause. The supplier->hub->site network is built with networkx
(CPU control for cuGraph) to measure structural dependence on the disrupted supplier.
"""
import networkx as nx
import numpy as np
import pandas as pd

from common import OUT, backend, q, read, write_json

sites = q('select site_id, site_nm, region_cd, hub_id from dim_site')
hubs = q('select hub_id, hub_cd from dim_hub')
sourcing = q('select * from sourcing')
cov = read('q2_firm_coverage_site_item.csv')
cw, ca = cov[cov.scenario == 'as_written'], cov[cov.scenario == 'as_arrives']
sup = read('q1_supply_asn.csv')
arr = sup[sup.arrives_by_need_by]
plan_rule = read('q2_current_rule_as_arrives.csv')
plan_hub_items = plan_rule.merge(sites[['site_id', 'hub_id']], on='site_id')[['hub_id', 'item_id']].drop_duplicates()
plan_hub_items['hub_item_in_plan'] = True
hub_sup = arr.groupby(['hub_id', 'item_id']).agg(eff_qty=('qty_effective', 'sum'), asn_qty=('qty_ship', 'sum'),
                                                 kestrel=('kestrel', 'max')).reset_index()

d = ca.merge(cw[['site_id', 'item_id', 'short']].rename(columns={'short': 'short_as_written'}), on=['site_id', 'item_id'])
d = d.merge(hub_sup, on=['hub_id', 'item_id'], how='left').merge(plan_hub_items, on=['hub_id', 'item_id'], how='left')
d = d.merge(plan_rule.rename(columns={'units': 'rule_units'}), on=['site_id', 'item_id'], how='left')
d['has_line'] = d.rule_units.notna()
d = d.fillna({'eff_qty': 0, 'asn_qty': 0, 'hub_item_in_plan': False})
d['hub_item_in_plan'] = d.hub_item_in_plan.astype(bool)
d['net_need'] = (d.firm - d.usable_ea).clip(lower=0)
hub_need = d.groupby(['hub_id', 'item_id']).net_need.transform('sum')
d['cause'] = np.select(
    [d.short <= 0, d.eff_qty == 0, ~d.hub_item_in_plan, ~d.has_line, d.eff_qty < hub_need],
    ['covered', 'no_inbound_item_at_hub', 'inbound_exists_but_not_in_plan', 'site_has_no_plan_line', 'hub_supply_below_firm_need'],
    'equal_split_ignores_need')
d['kestrel_cut_units'] = (d.short - d.short_as_written).clip(lower=0)
d.to_csv(OUT / 'q3_shortfall_site_item.csv', index=False)

short = d[d.short > 0]
cause = short.groupby('cause').agg(site_items=('short', 'size'), short_units=('short', 'sum'),
                                   p1_short_units=('short_p1', 'sum')).reset_index()
fixable = short[short.cause.isin(['inbound_exists_but_not_in_plan', 'site_has_no_plan_line', 'equal_split_ignores_need'])]

# ---------- network: supplier -> hub (per family) -> site ----------
G = nx.DiGraph()
for r in sourcing.itertuples():
    G.add_edge(f'sup:{r.sup_id}', f'hub:{r.hub_id}:{r.family_cd}', share=r.share_pct / 100)
for r in sites.itertuples():
    for fam in sourcing.family_cd.unique():
        G.add_edge(f'hub:{r.hub_id}:{fam}', f'site:{r.site_id}', family=fam)
reach = {n for n in nx.descendants(G, 'sup:1') if n.startswith('site:')}
kest_hubfam = {n for n in G.successors('sup:1')}
single_source = all(G.in_degree(n) == 1 for n in kest_hubfam)
graph_receipt = {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
                 'kestrel_hub_family_nodes': len(kest_hubfam), 'kestrel_single_source_everywhere': single_source,
                 'sites_reachable_from_kestrel': len(reach), 'sites_total': len(sites),
                 'library': f'networkx {nx.__version__}, CPU control for cuGraph'}

# unit dependence: share of each site's arriving allocation (current rule, original vs revised) that is Kestrel product
items = q('select item_id, family_cd from dim_item')
plan_w = q("select site_id, item_id, qty_alloc from alloc_line where plan_id = (select plan_id from alloc_plan where status_cd='REL' order by version desc limit 1)")
pw = plan_w.merge(items, on='item_id').merge(sites[['site_id', 'hub_id']], on='site_id')
pw = pw.merge(plan_rule.rename(columns={'units': 'rule_units'}), on=['site_id', 'item_id'], how='left')
pw['kestrel'] = pw.family_cd.isin(['FRAME', 'SENSOR'])
site_dep = pw.groupby('site_id').apply(lambda g: pd.Series({
    'planned_units': g.qty_alloc.sum(), 'kestrel_planned_units': g.loc[g.kestrel, 'qty_alloc'].sum(),
    'arriving_units_current_rule': g.rule_units.sum(), 'units_lost_to_cut': (g.qty_alloc - g.rule_units).sum()}),
    include_groups=False).reset_index()
site_dep['kestrel_share_planned'] = site_dep.kestrel_planned_units / site_dep.planned_units

by_site = short.groupby('site_id').agg(short_units=('short', 'sum'), p1_short_units=('short_p1', 'sum'),
                                       short_site_items=('short', 'size'), kestrel_cut_units=('kestrel_cut_units', 'sum'),
                                       fixable_units=('short', lambda s: s[short.loc[s.index, 'cause'].isin(fixable.cause.unique())].sum()))
by_site = by_site.reset_index().merge(sites, on='site_id').merge(hubs, on='hub_id').merge(site_dep, on='site_id', how='left')
firm_site = d.groupby('site_id').firm.sum().rename('firm_units')
by_site = by_site.merge(firm_site, on='site_id')
by_site['coverage_pct'] = (100 * (1 - by_site.short_units / by_site.firm_units)).round(2)
by_site = by_site.sort_values(['p1_short_units', 'short_units'], ascending=False)
by_site.to_csv(OUT / 'q3_shortfall_by_site.csv', index=False)

by_hub = d.groupby('hub_id').agg(firm=('firm', 'sum'), short=('short', 'sum'), p1_short=('short_p1', 'sum'),
                                 kestrel_cut=('kestrel_cut_units', 'sum')).reset_index().merge(hubs, on='hub_id')
lost = pw.groupby('hub_id').apply(lambda g: (g.qty_alloc - g.rule_units).sum(), include_groups=False).rename('units_lost_to_cut')
by_hub = by_hub.merge(lost.reset_index(), on='hub_id')
by_hub['coverage_pct'] = (100 * (1 - by_hub.short / by_hub.firm)).round(2)
by_hub.sort_values('short', ascending=False).to_csv(OUT / 'q3_shortfall_by_hub.csv', index=False)
by_fam = d.groupby('family_cd').agg(firm=('firm', 'sum'), short=('short', 'sum'), p1_short=('short_p1', 'sum'),
                                    kestrel_cut=('kestrel_cut_units', 'sum')).reset_index()
by_fam['kestrel_sourced'] = by_fam.family_cd.isin(sourcing[sourcing.sup_id == 1].family_cd)
by_fam['coverage_pct'] = (100 * (1 - by_fam.short / by_fam.firm)).round(2)
by_fam.to_csv(OUT / 'q3_shortfall_by_family.csv', index=False)
by_hub_fam = d.groupby(['hub_id', 'family_cd']).agg(firm=('firm', 'sum'), short=('short', 'sum')).reset_index()
by_hub_fam.to_csv(OUT / 'q3_shortfall_by_hub_family.csv', index=False)
cause_fam = short.pivot_table(index='family_cd', columns='cause', values='short', aggfunc='sum', fill_value=0)

write_json('q3_summary.json', {
    'backend': backend(), 'graph': graph_receipt,
    'short_units_total': int(short.short.sum()), 'p1_short_units': int(short.short_p1.sum()),
    'sites_short': int(short.site_id.nunique()), 'site_items_short': len(short),
    'by_cause': cause.to_dict('records'), 'cause_by_family': cause_fam.reset_index().to_dict('records'),
    'fixable_by_reallocation_units': int(fixable.short.sum()),
    'kestrel_cut_added_short_units': int(d.kestrel_cut_units.sum()),
    'kestrel_units_lost_hub_level': int((arr.loc[arr.kestrel, 'qty_ship'] - arr.loc[arr.kestrel, 'qty_effective']).sum()),
    'by_family': by_fam.to_dict('records'),
    'top_hubs': by_hub.sort_values('short', ascending=False).head(10).to_dict('records'),
    'top_sites': by_site.head(15).to_dict('records'),
    'site_kestrel_share_planned': site_dep.kestrel_share_planned.describe().to_dict(),
})
print(cause, '\n', by_fam, '\n', graph_receipt)
