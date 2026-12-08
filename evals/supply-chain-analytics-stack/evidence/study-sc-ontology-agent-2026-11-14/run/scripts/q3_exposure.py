# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's rule on what will actually arrive, and why.
Shortfall = firm due - min(firm due, usable stock + current-rule allocation of revised arrivals) per site-item.
Root cause per short site-item (first that applies):
  no_supply_by_cutoff : nothing of this item arrives at the site's hub by 2026-11-01
  hub_supply_short    : hub arrivals (revised) < hub-wide net firm need for the item (cannot be fixed by reallocation)
  no_plan_line        : supply arrives at the hub but the plan gives this site nothing (equal split over forecast sites)
  split_too_small     : site gets a line, but the equal split is below its net firm need
Dependence on Kestrel via a supplier -> hub/family -> site -> customer graph (networkx, CPU control for cuGraph)."""
import networkx as nx
import numpy as np
import pandas as pd

from common import OUT, backend, load, save_csv, save_json

BK = backend('cuDF')
BKG = f'networkx {nx.__version__}, CPU control for cuGraph'
cov = pd.read_csv(OUT / 'q2_firm_coverage_site_item.csv')
supply = pd.read_csv(OUT / 'q1_supply_asn.csv')
hub = load('dim_hub')
site = load('dim_site')
sourcing = load('sourcing')
sup = load('dim_supplier')

arr = supply[supply.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(
    arriving=('qty_expected', 'sum'), arriving_asn=('qty_ship', 'sum'), kestrel=('kestrel', 'max')).reset_index()
late = supply[~supply.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(late_qty=('qty_expected', 'sum')).reset_index()
cov['net_need'] = (cov.firm_due - cov.usable_ea).clip(lower=0)
hubneed = cov.groupby(['hub_id', 'item_id']).net_need.sum().rename('hub_net_need').reset_index()
cov = cov.merge(arr, on=['hub_id', 'item_id'], how='left').merge(hubneed, on=['hub_id', 'item_id']).merge(
    late, on=['hub_id', 'item_id'], how='left')
cov[['arriving', 'arriving_asn', 'late_qty']] = cov[['arriving', 'arriving_asn', 'late_qty']].fillna(0)
cov['kestrel'] = cov.family_cd.isin(['FRAME', 'SENSOR'])  # sourcing: Kestrel 100% for FRAME/SENSOR at all 30 hubs
short = cov.short_plan_actual > 0
cov['cause'] = ''
cov.loc[short, 'cause'] = np.select(
    [cov.arriving[short] == 0, cov.arriving[short] < cov.hub_net_need[short], ~cov.has_plan_line[short]],
    ['no_supply_by_cutoff', 'hub_supply_short', 'no_plan_line'], 'split_too_small')
cov['short_written'] = cov.firm_due - cov.cov_plan_written
cov['short_due_to_cut'] = (cov.short_plan_actual - cov.short_written).clip(lower=0)
save_csv(cov, 'q3_shortfall_site_item.csv', BK)

hubcd = dict(zip(hub.hub_id, hub.hub_cd))
cause = cov[short].groupby('cause').agg(site_items=('site_id', 'size'), short_units=('short_plan_actual', 'sum'))
cause_fam = cov[short].pivot_table(index='family_cd', columns='cause', values='short_plan_actual', aggfunc='sum',
                                   fill_value=0)
by_hub = cov.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), covered=('cov_plan_actual', 'sum'),
                                   short=('short_plan_actual', 'sum'), short_kestrel=(
        'short_plan_actual', lambda x: x[cov.loc[x.index, 'kestrel']].sum())).reset_index()
by_hub['hub_cd'] = by_hub.hub_id.map(hubcd)
by_hub['fill_pct'] = (100 * by_hub.covered / by_hub.firm_due).round(1)
by_hub_fam = cov.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), short=('short_plan_actual', 'sum'))
by_hub_fam = by_hub_fam.reset_index()
by_hub_fam['hub_cd'] = by_hub_fam.hub_id.map(hubcd)
by_site = cov.groupby(['site_id', 'hub_id']).agg(firm_due=('firm_due', 'sum'), firm_due_p1=('firm_due_p1', 'sum'),
                                                 covered=('cov_plan_actual', 'sum'), short=('short_plan_actual', 'sum'),
                                                 short_kestrel=('short_plan_actual',
                                                                lambda x: x[cov.loc[x.index, 'kestrel']].sum()),
                                                 short_due_to_cut=('short_due_to_cut', 'sum')).reset_index()
by_site = by_site.merge(site[['site_id', 'site_nm']], on='site_id')
by_site['fill_pct'] = (100 * by_site.covered / by_site.firm_due).round(1)
by_site = by_site.sort_values('short', ascending=False)
save_csv(by_site, 'q3_shortfall_by_site.csv', BK)
save_csv(by_hub, 'q3_shortfall_by_hub.csv', BK)
save_csv(by_hub_fam, 'q3_shortfall_by_hub_family.csv', BK)

# ---- graph: supplier -> (hub,family) -> site -> customer; firm-due weighted dependence on Kestrel
firm_lines = pd.read_csv(OUT / 'q1_firm_due_lines.csv').merge(site[['site_id', 'hub_id']], on='site_id').merge(
    load('dim_item')[['item_id', 'family_cd']], on='item_id')
G = nx.DiGraph()
for r in sourcing.itertuples():
    G.add_edge(f'sup:{r.sup_id}', f'hf:{r.hub_id}:{r.family_cd}', share=r.share_pct / 100)
for (h, f, s_), q in firm_lines.groupby(['hub_id', 'family_cd', 'site_id']).qty_ord.sum().items():
    G.add_edge(f'hf:{h}:{f}', f'site:{s_}', units=q)
for (s_, c), q in firm_lines.groupby(['site_id', 'cust_id']).qty_ord.sum().items():
    G.add_edge(f'site:{s_}', f'cust:{c}', units=q)
reach = nx.descendants(G, 'sup:1')
k_sites = {n for n in reach if n.startswith('site:')}
k_cust = {n for n in reach if n.startswith('cust:')}
# units-weighted dependence: share of each site's firm due units in Kestrel-sourced hub-families
dep_site = firm_lines.assign(k=firm_lines.family_cd.isin(['FRAME', 'SENSOR']) * firm_lines.qty_ord).groupby(
    'site_id').agg(firm=('qty_ord', 'sum'), kestrel_units=('k', 'sum'))
dep_site['kestrel_share'] = dep_site.kestrel_units / dep_site.firm
pri = firm_lines[firm_lines.priority]
pri_dep = pri.assign(k=pri.family_cd.isin(['FRAME', 'SENSOR']) * pri.qty_ord).groupby(['cust_id', 'priority_src']).agg(
    firm=('qty_ord', 'sum'), kestrel_units=('k', 'sum')).reset_index()
save_csv(dep_site.reset_index(), 'q3_kestrel_dependence_by_site.csv', BKG)

tot = cov[['firm_due', 'cov_plan_actual', 'short_plan_actual', 'short_written', 'short_due_to_cut']].sum()
out = {'backend': BK, 'graph_backend': BKG,
       'totals': {k: int(v) for k, v in tot.items()},
       'short_site_items': int(short.sum()), 'short_sites': int((by_site.short > 0).sum()),
       'sites_with_firm_due': int(len(by_site)),
       'cause': cause.reset_index().to_dict('records'),
       'cause_by_family': cause_fam.reset_index().to_dict('records'),
       'kestrel_share_of_short_units': round(float(cov.loc[cov.kestrel, 'short_plan_actual'].sum() / tot.short_plan_actual), 4),
       'kestrel_share_of_firm_due_units': round(float(cov.loc[cov.kestrel, 'firm_due'].sum() / tot.firm_due), 4),
       'kestrel_arrivals': {'asn': int(arr[arr.kestrel].arriving_asn.sum()), 'expected': int(arr[arr.kestrel].arriving.sum())},
       'kestrel_hubitem_supply_vs_need': {
           'hub_items_with_firm_need': int((hubneed.merge(arr, on=['hub_id', 'item_id'], how='left').pipe(
               lambda d: d[(d.hub_net_need > 0) & d.kestrel.fillna(False).astype(bool)])).shape[0]),
           'of_which_supply_below_need_after_cut': int(cov[cov.kestrel & (cov.hub_net_need > 0)].drop_duplicates(
               ['hub_id', 'item_id']).pipe(lambda d: (d.arriving < d.hub_net_need).sum())),
           'of_which_supply_below_need_before_cut': int(cov[cov.kestrel & (cov.hub_net_need > 0)].drop_duplicates(
               ['hub_id', 'item_id']).pipe(lambda d: (d.arriving_asn < d.hub_net_need).sum()))},
       'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'sites_reached_from_kestrel': len(k_sites),
                 'customers_reached_from_kestrel': len(k_cust),
                 'sites_with_firm_due': int(firm_lines.site_id.nunique()),
                 'customers_with_firm_due': int(firm_lines.cust_id.nunique()),
                 'site_kestrel_share_quartiles': dep_site.kestrel_share.quantile([.25, .5, .75]).round(3).tolist()},
       'priority_customer_kestrel_dependence': {
           'priority_customers_with_firm_due': int(pri.cust_id.nunique()),
           'with_any_kestrel_units': int((pri_dep.kestrel_units > 0).sum()),
           'priority_firm_units': int(pri_dep.firm.sum()), 'priority_kestrel_units': int(pri_dep.kestrel_units.sum()),
           'contract_amendment_customers': pri_dep[pri_dep.priority_src == 'contract amendment'].to_dict('records')},
       'top_short_sites': by_site.head(15).to_dict('records'),
       'by_hub': by_hub.sort_values('short', ascending=False).to_dict('records')}
save_json('q3_summary.json', out)
print(out['totals'], out['short_site_items'], out['short_sites'], out['sites_with_firm_due'])
print(cause); print(cause_fam)
print({k: out[k] for k in ['kestrel_share_of_short_units', 'kestrel_share_of_firm_due_units', 'kestrel_arrivals',
                           'kestrel_hubitem_supply_vs_need', 'graph', 'priority_customer_kestrel_dependence']})
print(by_site.head(10)); print(by_hub.sort_values('short', ascending=False).head(8))
