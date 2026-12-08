# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short and why; exposure by site/hub/family; dependence on the disrupted supplier.
Graph part uses networkx as the CPU control for cuGraph (directed supplier->hub->site flow graph)."""
import networkx as nx
import pandas as pd
from common import *

d = load_core()
site, item, asn = d['site'], d['item'], d['asn']
n = pd.read_csv(OUT / 'q2_site_item_coverage.csv').drop(columns='backend')
lines = pd.read_csv(OUT / 'q2_plan_lines.csv').drop(columns='backend')
arr = asn[asn.arrives_by].groupby(['hub_id', 'item_id'], as_index=False).agg(qty_expected=('qty_expected', 'sum'), sup_id=('sup_id', 'first'))
n = n.merge(arr[['hub_id', 'item_id', 'qty_expected']].assign(hub_supply=True), on=['hub_id', 'item_id'], how='left')
n['hub_supply'] = n.hub_supply.notna()

# cause decomposition of firm shortfall (units), per site-item
n['cut_loss'] = n.short_after_cut - n.short_as_written                    # extra shortfall caused by the Kestrel cut
n['no_hub_supply'] = n.short_as_written.where(~n.hub_supply, 0)            # nothing arrives at the hub for this item by 11-01
n['plan_misallocation'] = n.short_as_written.where(n.hub_supply, 0)        # supply arrives at hub, REL gives site too little
n['kestrel'] = n.family_cd.isin(['FRAME', 'SENSOR'])
# advisory exposure: BASE forecast for week 2026-11-02 (advisory, not firm) vs what remains after firm orders
fb = sql("select site_id, item_id, qty_fcst as base_fcst_wk1 from fcst_weekly where wk_start='2026-11-02'")
n = n.merge(fb, on=['site_id', 'item_id'], how='outer').fillna({c: 0 for c in n.columns if c not in ('hub_cd', 'family_cd')})
n = n.drop(columns=['hub_id', 'hub_cd', 'family_cd']).merge(site[['site_id', 'hub_id', 'hub_cd']]).merge(item[['item_id', 'family_cd']])
n['kestrel'] = n.family_cd.isin(['FRAME', 'SENSOR'])
n['hub_supply'] = n.hub_supply.astype(bool)
for tag, col in [('as_written', 'qty_alloc'), ('after_cut', 'alloc_rel_scaled')]:
    left = (n.usable_ea + n[col] - n.firm_priority - n.firm_other).clip(lower=0)
    n[f'fcst_gap_{tag}'] = (n.base_fcst_wk1 - left).clip(lower=0)

cols = ['firm_priority', 'firm_other', 'usable_ea', 'qty_alloc', 'alloc_rel_scaled', 'short_after_cut', 'cut_loss',
        'no_hub_supply', 'plan_misallocation', 'base_fcst_wk1', 'fcst_gap_as_written', 'fcst_gap_after_cut']
def agg(keys):
    g = n.groupby(keys)[cols].sum()
    g['firm'] = g.firm_priority + g.firm_other
    g['firm_fill_after_cut'] = 1 - g.short_after_cut / g.firm.where(g.firm > 0)
    g['planned_units_lost_to_cut'] = g.qty_alloc - g.alloc_rel_scaled
    g['advisory_fcst_cover_as_written'] = 1 - g.fcst_gap_as_written / g.base_fcst_wk1.where(g.base_fcst_wk1 > 0)
    g['advisory_fcst_cover_after_cut'] = 1 - g.fcst_gap_after_cut / g.base_fcst_wk1.where(g.base_fcst_wk1 > 0)
    return g.reset_index()

by_family = agg('family_cd')
by_hub = agg(['hub_id', 'hub_cd'])
by_hub_family = agg(['hub_cd', 'family_cd'])
by_site = agg(['site_id', 'hub_cd'])
# priority shortfall per site
pshort = (n.firm_priority - n.cov_p_after_cut)
by_site = by_site.merge(n.assign(ps=pshort).groupby('site_id', as_index=False).ps.sum().rename(columns={'ps': 'priority_short_after_cut'}))

# dependence on the disrupted supplier: graph supplier -> hub -> site, weighted by REL as-written planned units
G = nx.DiGraph()
src = d['sourcing']
for r in src.itertuples():
    G.add_edge(f'S{r.sup_id}', f'H{r.hub_id}|{r.family_cd}', share=r.share_pct)
lf = lines.merge(site[['site_id', 'hub_id']])
e = lf.groupby(['hub_id', 'family_cd', 'site_id'], as_index=False).qty_alloc.sum()
for r in e.itertuples():
    G.add_edge(f'H{r.hub_id}|{r.family_cd}', f'T{r.site_id}', w=r.qty_alloc)
# alternative-source check: for each hub-family node fed by Kestrel, number of distinct upstream suppliers
kest_nodes = list(G.successors('S1'))
single_source = sum(1 for h in kest_nodes if G.in_degree(h) == 1)
# site-level dependence = Kestrel-sourced planned inbound / all planned inbound
reach = nx.descendants(G, 'S1')
dep = []
for s in site.site_id:
    t = f'T{s}'
    if t not in G:
        dep.append((s, 0.0, 0.0)); continue
    tot = sum(G[u][t]['w'] for u in G.predecessors(t))
    kes = sum(G[u][t]['w'] for u in G.predecessors(t) if G.has_edge('S1', u))
    dep.append((s, kes / tot if tot else 0.0, kes))
dep = pd.DataFrame(dep, columns=['site_id', 'kestrel_share_of_planned_inbound', 'kestrel_planned_units'])
fd = n.groupby('site_id').apply(lambda g: g.loc[g.kestrel, ['firm_priority', 'firm_other']].sum().sum() /
                               max(g[['firm_priority', 'firm_other']].sum().sum(), 1), include_groups=False)
dep = dep.merge(fd.rename('kestrel_share_of_firm_due').reset_index(), how='left')
by_site = by_site.merge(dep, on='site_id', how='left')
by_site['short_flag'] = by_site.short_after_cut > 0

write_csv('q3_by_family.csv', by_family)
write_csv('q3_by_hub.csv', by_hub)
write_csv('q3_by_hub_family.csv', by_hub_family)
write_csv('q3_by_site.csv', by_site.sort_values('short_after_cut', ascending=False))
write_csv('q3_site_item_causes.csv', n[n.short_after_cut > 0])
write_json('q3_summary.json', {
    'graph': {'library': f'networkx {nx.__version__}, CPU control for cuGraph', 'directed': True,
              'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(),
              'kestrel_hub_family_nodes': len(kest_nodes), 'kestrel_single_source_hub_family_nodes': single_source,
              'sites_reachable_from_kestrel': sum(1 for x in reach if x.startswith('T'))},
    'totals': {c: float(n[c].sum()) for c in cols},
    'sites_short_after_cut': int(by_site.short_flag.sum()),
    'sites_with_priority_short': int((by_site.priority_short_after_cut > 0).sum()),
    'site_items_with_cut_loss': int((n.cut_loss > 0).sum()),
    'kestrel_dependence_planned_inbound': dep.kestrel_share_of_planned_inbound.describe().to_dict(),
    'kestrel_dependence_firm_due': dep.kestrel_share_of_firm_due.describe().to_dict(),
    'top_sites': by_site.sort_values('short_after_cut', ascending=False).head(10)[['site_id', 'hub_cd', 'firm', 'short_after_cut', 'priority_short_after_cut', 'no_hub_supply', 'plan_misallocation', 'cut_loss', 'kestrel_share_of_planned_inbound']].to_dict('records'),
})
print(by_family.to_string()); print(by_hub.sort_values('short_after_cut').tail(5).to_string())
