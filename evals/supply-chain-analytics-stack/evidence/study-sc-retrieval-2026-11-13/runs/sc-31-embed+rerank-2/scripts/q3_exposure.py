# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's plan (executed against expected arrivals), and why.

Shortfall = firm due - min(due, usable + executed current-plan allocation), per site-item.
Root cause per short site-item (hub-item context, base expected arrivals):
  no_inbound_by_cutoff     : nothing for this item arrives at the site's hub by 2026-11-01
  plan_misallocation       : hub arrivals >= hub net firm need, but the plan sends units elsewhere
  hub_supply_short_kestrel : hub arrivals < hub net firm need and the item is Kestrel-sourced (cut)
  hub_supply_short_other   : hub arrivals < hub net firm need, non-Kestrel item
Supplier dependence: directed graph supplier -> (hub,family) -> site (networkx; CPU analog of cuGraph).
"""
import json
import networkx as nx
import numpy as np
import pandas as pd
from common import *

cov = pd.read_csv(OUT / 'q2_current_plan_coverage.csv')
asn = pd.read_csv(OUT / 'q1_asn_expected_base.csv')
win = asn[asn.in_window]
hubs = q('select hub_id, hub_cd from dim_hub')
src = q('select * from sourcing')
sites = q('select site_id, hub_id from dim_site')
sup = q('select sup_id, sup_nm from dim_supplier')

cov['short_exec'] = cov.due_firm - cov.covered_exec
cov['short_written'] = cov.due_firm - cov.covered_written
cov['net_need'] = np.maximum(cov.due_firm - cov.usable_ea, 0)
hub_need = cov.groupby(['hub_id', 'item_id']).net_need.sum().rename('hub_net_need')
hub_arr = win.groupby(['hub_id', 'item_id']).agg(hub_arrival=('qty_expected', 'sum'), hub_asn=('qty_ship', 'sum'), sup_id=('sup_id', 'first'))
c = cov.join(hub_need, on=['hub_id', 'item_id']).join(hub_arr, on=['hub_id', 'item_id'])
c = c.fillna({'hub_arrival': 0, 'hub_asn': 0})
c = c.merge(src[['hub_id', 'family_cd', 'sup_id']].rename(columns={'sup_id': 'source_sup'}), on=['hub_id', 'family_cd'], how='left')
c['kestrel_item'] = c.source_sup == DISRUPTED_SUPPLIER
short = c[c.short_exec > 0].copy()
short['cause'] = np.select(
    [short.hub_arrival == 0, short.hub_arrival >= short.hub_net_need, short.kestrel_item],
    ['no_inbound_by_cutoff', 'plan_misallocation', 'hub_supply_short_kestrel'], 'hub_supply_short_other')
short.to_csv(OUT / 'q3_short_site_items.csv', index=False)
c.to_csv(OUT / 'q3_site_item_context.csv', index=False)

# graph dependence
G = nx.DiGraph()
for r in src.itertuples():
    G.add_edge(('sup', r.sup_id), ('hubfam', r.hub_id, r.family_cd))
for r in c[c.due_firm > 0][['site_id', 'hub_id', 'family_cd']].drop_duplicates().itertuples():
    G.add_edge(('hubfam', r.hub_id, r.family_cd), ('site', r.site_id))
k_desc = nx.descendants(G, ('sup', DISRUPTED_SUPPLIER))
k_sites = {n[1] for n in k_desc if n[0] == 'site'}
site_dep = c[c.due_firm > 0].groupby('site_id').apply(lambda g: pd.Series({
    'due_firm': g.due_firm.sum(), 'due_kestrel': g.loc[g.kestrel_item, 'due_firm'].sum(),
    'short_exec': g.short_exec.sum(), 'short_kestrel': g.loc[g.kestrel_item, 'short_exec'].sum()}), include_groups=False)
site_dep['kestrel_share_of_due'] = site_dep.due_kestrel / site_dep.due_firm
site_dep['reachable_from_kestrel_in_graph'] = site_dep.index.isin(k_sites)
site_dep = site_dep.join(sites.set_index('site_id')).reset_index().merge(hubs, on='hub_id')
site_dep.sort_values('short_exec', ascending=False).to_csv(OUT / 'q3_site_exposure.csv', index=False)

by_cause = short.groupby('cause').agg(site_items=('short_exec', 'size'), short_units=('short_exec', 'sum')).reset_index()
by_hub_fam = c[c.due_firm > 0].groupby(['hub_id', 'family_cd']).agg(due=('due_firm', 'sum'), short=('short_exec', 'sum')).reset_index().merge(hubs, on='hub_id')
by_hub = by_hub_fam.groupby('hub_cd')[['due', 'short']].sum()
by_hub['fill'] = 1 - by_hub.short / by_hub.due
by_fam = by_hub_fam.groupby('family_cd')[['due', 'short']].sum()
by_fam['fill'] = 1 - by_fam.short / by_fam.due
pivot = by_hub_fam.pivot(index='hub_cd', columns='family_cd', values='short')
pivot.to_csv(OUT / 'q3_short_by_hub_family.csv')
# Kestrel-cut sensitivity: how much do Kestrel items lose vs original ASN at the same plan
kest_cut = win[win.sup_id == DISRUPTED_SUPPLIER]
res = {
    'backend': backend() + '; networkx ' + nx.__version__ + ', CPU control for cuGraph',
    'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
              'sites_with_firm_due_reachable_from_kestrel': len(k_sites),
              'sites_with_firm_due': int((site_dep.due_firm > 0).sum())},
    'short_total_exec': int(short.short_exec.sum()), 'short_site_items': len(short),
    'short_sites': int(short.site_id.nunique()),
    'by_cause': by_cause.to_dict('records'),
    'by_cause_family': short.groupby(['family_cd', 'cause']).short_exec.sum().unstack(fill_value=0).astype(int).to_dict('index'),
    'by_family': by_fam.reset_index().to_dict('records'),
    'by_hub': by_hub.reset_index().to_dict('records'),
    'kestrel_cut_units_in_window': int((kest_cut.qty_ship - kest_cut.qty_expected).sum()),
    'kestrel_hub_items_where_arrival_lt_hub_net_need': int(((c.kestrel_item) & (c.hub_arrival < c.hub_net_need)).groupby([c.hub_id, c.item_id]).any().sum()),
    'top_sites': site_dep.sort_values('short_exec', ascending=False).head(15).to_dict('records'),
    'kestrel_share_of_firm_due_units': float(site_dep.due_kestrel.sum() / site_dep.due_firm.sum()),
}
json.dump(res, open(OUT / 'q3_summary.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k not in ('by_hub', 'top_sites')}, indent=1, default=float))
print(by_hub.sort_values('fill').head(8))
print(site_dep.sort_values('short_exec', ascending=False).head(10).to_string())
