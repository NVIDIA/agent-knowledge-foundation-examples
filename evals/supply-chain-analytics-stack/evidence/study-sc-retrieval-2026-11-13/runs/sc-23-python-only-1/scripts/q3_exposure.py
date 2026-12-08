# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short and why; exposure by site/hub/family; dependence on Kestrel (graph analysis)."""
import json
import networkx as nx
import pandas as pd
from common import sql, OUT, backend, write_json

site = sql('select site_id, site_cd, site_nm, hub_id from dim_site'); hub = sql('select hub_id, hub_cd from dim_hub')
item = sql('select item_id, family_cd from dim_item'); src = sql('select s.*, d.sup_nm from sourcing s join dim_supplier d using(sup_id)')
asn = pd.read_parquet(OUT / 'q1_asn_expected.parquet'); arr = asn[asn.arrives_by_cutoff]
ev = pd.read_parquet(OUT / 'q2_firm_coverage_site_item.parquet')
pid = json.load(open(OUT / 'q2_summary.json'))['current_plan_id']
paper = sql('select site_id, item_id, qty_alloc paper from alloc_line where plan_id=?', (pid,))
scaled = pd.read_parquet(OUT / 'q2_current_rules_on_arrivals.parquet').rename(columns={'units': 'scaled'})
pl = paper.merge(scaled, on=['site_id', 'item_id']).merge(site[['site_id', 'hub_id']], on='site_id').merge(item, on='item_id')
pl['cut'] = pl.paper - pl.scaled

# --- graph: supplier -> hub (family supply edges, arriving expected units) -> site (planned flows) ---
G = nx.DiGraph()
hf = arr.groupby(['sup_nm', 'hub_id', 'family_cd']).agg(asn=('qty_ship', 'sum'), exp=('qty_expected', 'sum')).reset_index()
for r in hf.itertuples():
    u, v = f'SUP:{r.sup_nm}', f'HUB:{r.hub_id}'
    if G.has_edge(u, v):
        G[u][v]['exp'] += r.exp; G[u][v]['asn'] += r.asn
    else:
        G.add_edge(u, v, exp=r.exp, asn=r.asn)
sf = pl.groupby(['hub_id', 'site_id', 'family_cd']).agg(paper=('paper', 'sum'), scaled=('scaled', 'sum')).reset_index()
for (h, s), g in sf.groupby(['hub_id', 'site_id']):
    G.add_edge(f'HUB:{h}', f'SITE:{s}', paper=int(g.paper.sum()), scaled=int(g.scaled.sum()))
kest = 'SUP:Kestrel Components Ltd'
reach = nx.descendants(G, kest)
graph_stats = dict(nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                   hubs_reached_by_kestrel=sum(1 for n in reach if n.startswith('HUB:')),
                   sites_reached_by_kestrel=sum(1 for n in reach if n.startswith('SITE:')),
                   sites_total=int(site.shape[0]),
                   kestrel_out_degree=G.out_degree(kest),
                   kestrel_betweenness_note='single supplier per hub-family in sourcing (share_pct=100): no alternate qualified source for FRAME/SENSOR')
# --- dependence: share of each site's planned inbound from Kestrel families ---
sf['kestrel'] = sf.family_cd.isin(['FRAME', 'SENSOR'])
dep = sf.groupby('site_id').apply(lambda g: pd.Series(dict(
    planned_inbound=g.paper.sum(), kestrel_planned=g.loc[g.kestrel, 'paper'].sum(), cut_units=(g.paper - g.scaled).sum())), include_groups=False).reset_index()
dep['kestrel_share_pct'] = (100 * dep.kestrel_planned / dep.planned_inbound).round(1)
dep['cut_pct_of_inbound'] = (100 * dep.cut_units / dep.planned_inbound).round(1)

# --- firm shortfall causes per site-item ---
ev['short'] = ev.short_prio + ev.short_firm
ev = ev.merge(arr[['hub_id', 'item_id', 'qty_ship', 'qty_expected', 'sup_nm']], on=['hub_id', 'item_id'], how='left')
pe = ev.merge(paper, on=['site_id', 'item_id'], how='left').fillna({'paper': 0})
pe['paper_short'] = ((pe.need_prio + pe.need_firm) - pe.paper).clip(lower=0)
def cause(r):
    if r.short <= 0: return 'covered'
    if pd.isna(r.qty_ship): return 'no arriving supply of item at hub by 2026-11-01'
    if r.paper_short < r.short: return 'supplier cut (plan covered it on ASN qty)'
    return 'allocation: plan share below net need'
pe['cause'] = pe.apply(cause, axis=1)
pe['kestrel_item'] = pe.family_cd.isin(['FRAME', 'SENSOR'])
causes = pe[pe.short > 0].groupby(['cause', 'kestrel_item']).agg(site_items=('short', 'size'), units=('short', 'sum')).reset_index()
pe.merge(hub, on='hub_id').to_parquet(OUT / 'q3_firm_short_site_item.parquet', index=False)

by_site = pe.groupby(['site_id', 'hub_id']).agg(firm_due=('firm_prio', 'sum'), firm_other=('firm_other', 'sum'), short=('short', 'sum'),
                                               short_prio=('short_prio', 'sum'), short_kestrel=('short', lambda s: s[pe.loc[s.index, 'kestrel_item']].sum())).reset_index()
by_site['firm_due'] += by_site.pop('firm_other')
by_site = by_site.merge(dep, on='site_id', how='left').merge(site[['site_id', 'site_cd', 'site_nm']], on='site_id').merge(hub, on='hub_id')
by_site['fill_pct'] = (100 * (1 - by_site.short / by_site.firm_due)).round(1)
by_site.sort_values('short', ascending=False).to_csv(OUT / 'q3_exposure_by_site.csv', index=False)
by_hub = pe.merge(hub, on='hub_id').groupby('hub_cd').agg(firm_due=('qty_ord_dummy', 'size') if False else ('firm_other', 'sum'), prio=('firm_prio', 'sum'), short=('short', 'sum'), sites_short=('site_id', lambda s: s[pe.loc[s.index, 'short'] > 0].nunique())).reset_index()
by_hub['firm_due'] += by_hub.pop('prio')
cuts_hub = pl.merge(hub, on='hub_id').groupby('hub_cd').agg(plan_units=('paper', 'sum'), arriving_units=('scaled', 'sum'), cut_units=('cut', 'sum')).reset_index()
by_hub = by_hub.merge(cuts_hub, on='hub_cd'); by_hub['fill_pct'] = (100 * (1 - by_hub.short / by_hub.firm_due)).round(2)
by_hub['cut_pct'] = (100 * by_hub.cut_units / by_hub.plan_units).round(1)
by_hub.sort_values('cut_pct', ascending=False).to_csv(OUT / 'q3_exposure_by_hub.csv', index=False)
by_fam = pe.groupby('family_cd').agg(firm_other=('firm_other', 'sum'), prio=('firm_prio', 'sum'), short=('short', 'sum')).reset_index()
by_fam['firm_due'] = by_fam.pop('firm_other') + by_fam.pop('prio')
by_fam = by_fam.merge(pl.groupby('family_cd').agg(plan_units=('paper', 'sum'), arriving=('scaled', 'sum'), cut=('cut', 'sum')).reset_index(), on='family_cd')
by_fam['cut_pct'] = (100 * by_fam.cut / by_fam.plan_units).round(1)
by_fam.to_csv(OUT / 'q3_exposure_by_family.csv', index=False)
hubfam_cut = pl.merge(hub, on='hub_id').pivot_table(index='hub_cd', columns='family_cd', values='cut', aggfunc='sum', fill_value=0)
hubfam_cut.to_csv(OUT / 'q3_cut_units_by_hub_family.csv')
prio = pe[pe.priority_lines if 'priority_lines' in pe else pe.firm_prio > 0][['site_id', 'item_id', 'hub_id', 'family_cd', 'firm_prio', 'usable_ea', 'need_prio', 'got_prio', 'short_prio', 'paper', 'qty_expected', 'cause']]
out = dict(backend=backend('cuDF') + '; ' + backend('cuGraph'), graph=graph_stats, short_causes=causes.to_dict('records'),
           by_family=by_fam.to_dict('records'), hubs_by_cut_pct_top5=by_hub.sort_values('cut_pct', ascending=False).head(5).to_dict('records'),
           hubs_by_firm_short_top5=by_hub.sort_values('short', ascending=False).head(5).to_dict('records'),
           sites_top10=by_site.sort_values('short', ascending=False).head(10)[['site_cd', 'site_nm', 'hub_cd', 'firm_due', 'short', 'short_kestrel', 'fill_pct', 'kestrel_share_pct', 'cut_pct_of_inbound']].to_dict('records'),
           sites_with_firm_short=int((by_site.short > 0).sum()),
           kestrel_dependence=dict(median_site_kestrel_share_pct=float(dep.kestrel_share_pct.median()), max=float(dep.kestrel_share_pct.max()),
                                   sites_over_75pct=int((dep.kestrel_share_pct > 75).sum()), median_cut_pct_of_inbound=float(dep.cut_pct_of_inbound.median())),
           priority_lines=prio.to_dict('records'))
write_json('q3_summary.json', out)
print(json.dumps(out, indent=1, default=str)[:7000])
