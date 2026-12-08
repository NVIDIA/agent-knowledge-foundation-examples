# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under the current (REL) plan executed on revised arrivals, and why.
Supplier -> hub -> site network built with networkx (CPU control for cuGraph) to measure Kestrel dependence."""
import networkx as nx
import pandas as pd
from common import sql, write_csv, write_json, OUT, BACKEND

NX_BACKEND = f'networkx {nx.__version__}, CPU control for cuGraph'
site = sql('select site_id, site_cd, hub_id from dim_site')
hub = sql('select hub_id, hub_cd from dim_hub')
item = sql('select item_id, family_cd from dim_item')
sup = pd.read_csv(OUT / 'q1_asn_supply.csv')
arr = sup[sup.arrives_by_cutoff]
hub_arr = arr.groupby(['hub_id', 'item_id']).agg(sup_id=('sup_id', 'first'), asn_orig=('qty_ship', 'sum'), revised=('revised_qty', 'sum')).reset_index()
fl = pd.read_csv(OUT / 'q2_firm_line_fill_current.csv')
scaled = pd.read_csv(OUT / 'q2_current_plan_scaled_to_arrivals.csv')
pos = pd.read_csv(OUT / 'q1_site_item_position.csv')

# --- short site-items and root cause ---
si = fl.groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum'), filled=('filled', 'sum'),
                                            p1_due=('qty_ord', lambda s: s[fl.loc[s.index, 'priority']].sum()),
                                            p1_filled=('filled', lambda s: s[fl.loc[s.index, 'priority']].sum())).reset_index()
si = si.merge(site, on='site_id').merge(item, on='item_id').merge(pos[['site_id', 'item_id', 'usable_ea']], on=['site_id', 'item_id'], how='left')
si = si.merge(scaled[['site_id', 'item_id', 'qty_alloc', 'units']], on=['site_id', 'item_id'], how='left').fillna({'qty_alloc': 0, 'units': 0})
si = si.merge(hub_arr, on=['hub_id', 'item_id'], how='left')
si['short'] = si.firm_due - si.filled
si['p1_short'] = si.p1_due - si.p1_filled
short = si[si.short > 0].copy()

def cause(r):
    if pd.isna(r.revised):
        return 'no_inbound_to_hub_by_cutoff'
    if r.qty_alloc == 0:
        return 'inbound_exists_plan_gave_site_nothing'
    if r.sup_id == 1 and r.units < r.qty_alloc and r.usable_ea + r.qty_alloc >= r.firm_due:
        return 'kestrel_cut_removed_planned_cover'
    return 'plan_allocation_below_firm_need'
short['cause'] = short.apply(cause, axis=1)
short['family_kestrel'] = short.family_cd.isin(['FRAME', 'SENSOR'])
write_csv('q3_short_site_items_current.csv', short)

# could the arriving hub supply cover the firm shortfall? (hub-level headroom)
hub_short = short.groupby(['hub_id', 'item_id']).short.sum().rename('firm_short').reset_index().merge(hub_arr, on=['hub_id', 'item_id'], how='left')
coverable = int(hub_short[hub_short.revised.notna()].apply(lambda r: min(r.firm_short, r.revised), axis=1).sum())

# --- exposure by site / hub / family ---
by_site = short.groupby(['site_id', 'site_cd', 'hub_id']).agg(short_units=('short', 'sum'), p1_short=('p1_short', 'sum'), items_short=('item_id', 'size')).reset_index()
due_site = si.groupby('site_id').firm_due.sum()
by_site['firm_due'] = by_site.site_id.map(due_site)
by_site['short_pct'] = (100 * by_site.short_units / by_site.firm_due).round(1)
by_site = by_site.sort_values('short_units', ascending=False)
by_hf = si.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), p1_short=('p1_short', 'sum')).reset_index().merge(hub, on='hub_id')
by_hf['short_pct'] = (100 * by_hf.short / by_hf.firm_due).round(1)
by_fam = si.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), p1_short=('p1_short', 'sum')).reset_index()
by_fam['short_pct'] = (100 * by_fam.short / by_fam.firm_due).round(1)
by_hub = si.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), p1_short=('p1_short', 'sum')).reset_index().merge(hub, on='hub_id')
by_hub['short_pct'] = (100 * by_hub.short / by_hub.firm_due).round(1)
write_csv('q3_exposure_by_site.csv', by_site)
write_csv('q3_exposure_by_hub_family.csv', by_hf)

# --- supplier -> hub -> site graph: Kestrel dependence ---
G = nx.DiGraph()
for r in arr.groupby(['sup_id', 'hub_id']).agg(o=('qty_ship', 'sum'), v=('revised_qty', 'sum')).reset_index().itertuples():
    G.add_edge(f'S{r.sup_id}', f'H{r.hub_id}', orig=r.o, rev=r.v)
sc = scaled.merge(hub_arr[['hub_id', 'item_id', 'sup_id']], on=['hub_id', 'item_id'])
for r in sc.groupby(['hub_id', 'site_id']).agg(o=('qty_alloc', 'sum'), v=('units', 'sum')).reset_index().itertuples():
    G.add_edge(f'H{r.hub_id}', f'T{r.site_id}', orig=r.o, rev=r.v)
# Kestrel share of each hub's inbound (graph in-edge weights), propagated to sites by plan flow
hub_k = {}
for h in [n for n in G if n.startswith('H')]:
    ins = G.in_edges(h, data=True)
    tot = sum(d['orig'] for _, _, d in ins)
    hub_k[h] = sum(d['orig'] for u, _, d in ins if u == 'S1') / tot if tot else 0
k_site = sc.assign(k=sc.sup_id == 1).groupby('site_id').apply(
    lambda d: pd.Series({'plan_units_orig': d.qty_alloc.sum(), 'kestrel_units_orig': d.qty_alloc[d.k].sum(),
                         'plan_units_rev': d.units.sum(), 'kestrel_units_rev': d.units[d.k].sum()}), include_groups=False).reset_index()
k_site['kestrel_share_orig'] = (k_site.kestrel_units_orig / k_site.plan_units_orig).round(3)
k_site['units_lost_to_cut'] = k_site.plan_units_orig - k_site.plan_units_rev
reach = nx.descendants(G, 'S1')
k_site = k_site.merge(by_site[['site_id', 'short_units', 'p1_short']], on='site_id', how='left').fillna({'short_units': 0, 'p1_short': 0})
write_csv('q3_kestrel_dependence_by_site.csv', k_site, backend=NX_BACKEND)
src = sql('select sup_id, family_cd, count(distinct hub_id) hubs, avg(share_pct) share from sourcing group by 1,2')

write_json('q3_summary.json', {
    'graph_backend': NX_BACKEND,
    'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
              'sites_reachable_from_kestrel': sum(1 for n in reach if n.startswith('T')), 'hubs_fed_by_kestrel': sum(1 for n in reach if n.startswith('H')),
              'hub_kestrel_inbound_share_min_max': [round(min(hub_k.values()), 3), round(max(hub_k.values()), 3)]},
    'sourcing_single_source': src.to_dict('records'),
    'short_site_items': len(short), 'short_units': int(short.short.sum()), 'p1_short_units': int(short.p1_short.sum()),
    'sites_with_shortfall': int(by_site.site_id.nunique()), 'sites_with_p1_shortfall': int((by_site.p1_short > 0).sum()),
    'cause_breakdown': short.groupby('cause').agg(site_items=('short', 'size'), units=('short', 'sum'), p1_units=('p1_short', 'sum')).reset_index().to_dict('records'),
    'cause_by_kestrel_family': short.groupby(['family_kestrel', 'cause']).short.sum().reset_index().to_dict('records'),
    'shortfall_coverable_from_same_hub_arrivals_units': coverable,
    'by_family': by_fam.to_dict('records'), 'by_hub_top10': by_hub.sort_values('short', ascending=False).head(10).to_dict('records'),
    'top_sites': by_site.head(15).to_dict('records'),
    'kestrel_units_lost_to_cut_planned': int(k_site.units_lost_to_cut.sum()),
    'sites_with_kestrel_share_ge_50pct': int((k_site.kestrel_share_orig >= 0.5).sum()), 'sites_in_plan': len(k_site),
})
print(open(OUT / 'q3_summary.json').read()[:5000])
