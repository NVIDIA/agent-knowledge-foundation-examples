# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short and why? Exposure by site, hub, family under the current rule on revised supply,
root-cause decomposition, and dependence on the disrupted supplier via a supplier->hub->site graph."""
import networkx as nx
import numpy as np
import pandas as pd

from common import DISRUPTED_SUP, OUT, backend, q, write_json

BACKEND = backend('networkx')
sites = q('select site_id, site_cd, hub_id from dim_site')
hubs = q('select hub_id, hub_cd from dim_hub')
items = q('select item_id, family_cd from dim_item')
src = q('select * from sourcing')
asn = pd.read_csv(OUT / 'q1_asn_effective.csv')
arr = asn[asn.arrives_by_need_by].groupby(['hub_id', 'item_id'], as_index=False)[['qty_ship', 'qty_effective']].sum()
cov = pd.read_csv(OUT / 'q2_coverage_site_item.csv')
rev = cov[cov.scenario == 'current rule on revised supply'].drop(columns='scenario')
orig = cov[cov.scenario.str.startswith('REL')][['site_id', 'item_id', 'short']].rename(columns={'short': 'short_plan_as_written'})
d = rev.merge(orig, on=['site_id', 'item_id']).merge(sites, on='site_id').merge(items, on='item_id').merge(hubs, on='hub_id')
d = d.merge(arr, on=['hub_id', 'item_id'], how='left').fillna({'qty_ship': 0, 'qty_effective': 0})
later = asn[~asn.arrives_by_need_by][['hub_id', 'item_id']].drop_duplicates().assign(has_later_asn=True)
d = d.merge(later, on=['hub_id', 'item_id'], how='left').fillna({'has_later_asn': False})
d['net_need'] = (d.firm_due - d.usable_ea).clip(lower=0)
d['kestrel_family'] = d.family_cd.isin(src.loc[src.sup_id == DISRUPTED_SUP, 'family_cd'].unique())
hub_need = d.groupby(['hub_id', 'item_id']).net_need.transform('sum')
d['hub_item_supply_ge_need'] = d.qty_effective >= hub_need


def cause(r):
    if r.short <= 0:
        return 'covered'
    if r.qty_effective == 0:
        return ('ASN exists but ETA after 2026-11-01' if r.has_later_asn else 'no ASN for item at hub')
    if r.alloc == 0:
        return 'supply arrives at hub but current rule gives site nothing (no forecast row)'
    if r.hub_item_supply_ge_need:
        return 'supply sufficient at hub but equal split under-serves site'
    return 'hub supply below hub firm net need (true scarcity)'


d['cause'] = d.apply(cause, axis=1)
d['short_due_to_kestrel_cut'] = (d.short - d.short_plan_as_written).clip(lower=0)
d.to_csv(OUT / 'q3_site_item_exposure.csv', index=False)

causes = d[d.short > 0].groupby('cause').agg(site_items=('short', 'size'), short_units=('short', 'sum')).reset_index()
by_family = d.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), kestrel_cut_short=('short_due_to_kestrel_cut', 'sum'),
                                       site_items_short=('short', lambda s: int((s > 0).sum()))).reset_index()
by_hub = d.groupby('hub_cd').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), kestrel_cut_short=('short_due_to_kestrel_cut', 'sum'),
                                 sites_short=('site_id', lambda s: int(s[d.loc[s.index, 'short'] > 0].nunique()))).reset_index()
by_hub['coverage_pct'] = (100 * (1 - by_hub.short / by_hub.firm_due)).round(2)
by_hub_family = d.pivot_table(index='hub_cd', columns='family_cd', values='short', aggfunc='sum', fill_value=0)
by_site = d.groupby(['site_id', 'site_cd', 'hub_cd']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'),
                                                         priority_firm_due=('firm_due_priority', 'sum'),
                                                         kestrel_family_firm_due=('firm_due', lambda s: int(s[d.loc[s.index, 'kestrel_family']].sum())),
                                                         kestrel_cut_short=('short_due_to_kestrel_cut', 'sum')).reset_index()
by_site['coverage_pct'] = (100 * (1 - by_site.short / by_site.firm_due)).round(2)

# ---- graph: supplier -> hub (per family, weight = arriving units) -> site (weight = firm due units) ----
G = nx.DiGraph()
arrf = asn[asn.arrives_by_need_by].groupby(['sup_id', 'hub_id', 'family_cd'], as_index=False)[['qty_ship', 'qty_effective']].sum()
for r in arrf.itertuples():
    G.add_edge(f'SUP{r.sup_id}', f'HUB{r.hub_id}|{r.family_cd}', orig=r.qty_ship, eff=r.qty_effective)
fs = d.groupby(['hub_id', 'family_cd', 'site_id'], as_index=False).firm_due.sum()
for r in fs.itertuples():
    G.add_edge(f'HUB{r.hub_id}|{r.family_cd}', f'SITE{r.site_id}', firm_due=r.firm_due)
reach = nx.descendants(G, f'SUP{DISRUPTED_SUP}')
kes_sites = {int(n[4:]) for n in reach if n.startswith('SITE')}
# cut ratio on each hub-family node fed by Kestrel
cutnode = {v: G[f'SUP{DISRUPTED_SUP}'][v]['eff'] / G[f'SUP{DISRUPTED_SUP}'][v]['orig'] for v in G.successors(f'SUP{DISRUPTED_SUP}')}
dep = []
for s in by_site.site_id:
    node = f'SITE{s}'
    if node not in G:
        continue
    tot = sum(G[u][node]['firm_due'] for u in G.predecessors(node))
    kd = sum(G[u][node]['firm_due'] for u in G.predecessors(node) if u in cutnode)
    cutd = sum(G[u][node]['firm_due'] for u in G.predecessors(node) if u in cutnode and cutnode[u] < 0.999)
    dep.append((s, kd / tot if tot else np.nan, cutd / tot if tot else np.nan))
dep = pd.DataFrame(dep, columns=['site_id', 'kestrel_dependence_share', 'cut_lane_dependence_share'])
by_site = by_site.merge(dep, on='site_id', how='left')
by_site.sort_values('short', ascending=False).to_csv(OUT / 'q3_by_site.csv', index=False)
by_hub.to_csv(OUT / 'q3_by_hub.csv', index=False)
by_hub_family.to_csv(OUT / 'q3_short_by_hub_family.csv')
cut_hubs = sorted({n.split('|')[0] for n, r in cutnode.items() if r < 0.999})

out = {'backend': BACKEND, 'scenario': 'current rule (equal split over forecast-row sites) on revised supply',
       'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
                 'construction': 'SUP->HUB|family edges from ASN arriving by 2026-11-01 (orig/effective units); HUB|family->SITE edges from firm-due units',
                 'sites_reachable_from_kestrel': len(kes_sites), 'kestrel_hub_family_nodes_cut': int(sum(r < 0.999 for r in cutnode.values())),
                 'kestrel_cut_hubs': cut_hubs, 'cut_ratio_by_hub_family': {k: round(v, 3) for k, v in cutnode.items()}},
       'totals': {'firm_due': int(d.firm_due.sum()), 'short': int(d.short.sum()), 'short_due_to_kestrel_cut': int(d.short_due_to_kestrel_cut.sum()),
                  'sites_short': int(by_site.loc[by_site.short > 0].shape[0]), 'sites_with_firm_due': len(by_site),
                  'hub_items_where_supply_below_hub_net_need': int(d.loc[~d.hub_item_supply_ge_need, ['hub_id', 'item_id']].drop_duplicates().shape[0]),
                  'short_units_at_hub_items_with_enough_supply': int(d.loc[d.hub_item_supply_ge_need, 'short'].sum())},
       'causes': causes.to_dict(orient='records'), 'by_family': by_family.to_dict(orient='records'),
       'by_hub': by_hub.to_dict(orient='records'),
       'top_sites': by_site.sort_values('short', ascending=False).head(15).to_dict(orient='records'),
       'dependence_summary': {'mean_kestrel_dependence_share': round(float(dep.kestrel_dependence_share.mean()), 4),
                              'sites_on_cut_lanes': int((dep.cut_lane_dependence_share > 0).sum()),
                              'short_units_kestrel_families': int(d.loc[d.kestrel_family, 'short'].sum()),
                              'short_units_other_families': int(d.loc[~d.kestrel_family, 'short'].sum())}}
write_json('q3_exposure.json', out)
print(causes.to_string()); print(by_family.to_string()); print(out['totals']); print(out['dependence_summary'])
print(by_hub.sort_values('short', ascending=False).head(10).to_string())
