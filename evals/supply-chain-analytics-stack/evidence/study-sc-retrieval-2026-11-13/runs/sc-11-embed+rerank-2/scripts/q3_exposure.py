# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: firm-due shortfall under today's rule on revised supply, by site / hub / family, with root cause and
dependence on Kestrel (sup 1). Supplier->hub->site->customer reachability uses networkx (CPU control for cuGraph/nx-cugraph)."""
import networkx as nx
import numpy as np
import pandas as pd
from common import q, OUT, save_json, backend, NEED_BY
from rules import coverage

firm = pd.read_csv(OUT / 'q1_firm_due.csv'); usable = pd.read_csv(OUT / 'q1_usable_stock.csv')
rev = pd.read_csv(OUT / 'q2_current_rule_on_revised_supply.csv')
asn = pd.read_csv(OUT / 'q1_supply_asn_revised.csv'); arr = asn[asn.arrives_by_cutoff]
sites = q("select site_id,site_cd,site_nm,region_cd,hub_id from dim_site"); hubs = q("select hub_id,hub_cd from dim_hub")
items = q("select item_id,item_cd,family_cd from dim_item")
so = pd.read_csv(OUT / 'q1_so_lines_classified.csv'); sof = so[so.firm_due]

x = coverage(firm, usable, rev).merge(sites, on='site_id').merge(hubs, on='hub_id').merge(items, on='item_id')
hi = arr.groupby(['hub_id', 'item_id']).agg(arr_qty=('qty_expected', 'sum'), sup_id=('sup_id', 'first'), asn_qty=('qty_ship', 'sum')).reset_index()
x = x.merge(hi, on=['hub_id', 'item_id'], how='left')
x['hub_supply_arriving'] = x.arr_qty.fillna(0)
x['kestrel'] = x.family_cd.isin(['FRAME', 'SENSOR'])  # sourcing: Kestrel 100% of FRAME & SENSOR at all 30 hubs
x['cause'] = np.select(
    [x.short <= 0, x.hub_supply_arriving == 0, x.units == 0, x.short > 0],
    ['covered', 'no supply arriving at hub for item by 2026-11-01', 'supply arrives at hub but current rule gives this site no line',
     'site has a line but equal split < net firm need'], 'other')
# would the stale (pre-cut) allocation have covered it? -> cut-attributable shortfall
paper = pd.read_csv(OUT / 'q2_current_plan_lines.csv')
x = x.merge(paper.rename(columns={'units': 'qty_alloc'})[['site_id', 'item_id', 'qty_alloc']], on=['site_id', 'item_id'], how='left').fillna({'qty_alloc': 0})
x['short_if_no_cut'] = (x.firm_due - np.minimum(x.firm_due, x.usable_ea + x.qty_alloc))
x['short_due_to_cut'] = x.short - x.short_if_no_cut
# could revised hub supply cover all firm net need at that hub-item if reallocated?
x['net_need'] = (x.firm_due - x.usable_ea).clip(lower=0)
hub_need = x.groupby(['hub_id', 'item_id']).net_need.sum().rename('hub_net_need').reset_index()
x = x.merge(hub_need, on=['hub_id', 'item_id'])
x['hub_can_cover_if_reallocated'] = x.hub_supply_arriving >= x.hub_net_need
x.to_csv(OUT / 'q3_site_item_exposure.csv', index=False)

sh = x[x.short > 0]
by_site = x.groupby(['site_id', 'site_cd', 'site_nm', 'hub_cd']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'),
          short_kestrel=('short', lambda s: s[x.loc[s.index, 'kestrel']].sum())).reset_index()
by_site['fill_pct'] = (100 * (1 - by_site.short / by_site.firm_due)).round(1)
by_site.sort_values('short', ascending=False).to_csv(OUT / 'q3_by_site.csv', index=False)
by_hub = x.groupby('hub_cd').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), short_due_to_cut=('short_due_to_cut', 'sum')).reset_index()
by_hub_fam = x.pivot_table(index='hub_cd', columns='family_cd', values='short', aggfunc='sum', fill_value=0)
by_hub_fam.to_csv(OUT / 'q3_short_by_hub_family.csv')

# Kestrel dependence graph: supplier -> hub (arriving ASN) -> site (hub served) -> customer (firm due order)
G = nx.DiGraph()
for r in arr[arr.sup_id == 1][['hub_id']].drop_duplicates().itertuples():
    G.add_edge('SUP:1', f'HUB:{r.hub_id}')
for r in sites.itertuples():
    G.add_edge(f'HUB:{r.hub_id}', f'SITE:{r.site_id}')
for r in sof[['site_id', 'cust_id']].drop_duplicates().itertuples():
    G.add_edge(f'SITE:{r.site_id}', f'CUST:{r.cust_id}')
reach = nx.descendants(G, 'SUP:1')
# unit-weighted dependence: share of each site's firm-due units in Kestrel-sourced families
sof2 = sof.merge(items, on='item_id')
dep = sof2.assign(k=sof2.family_cd.isin(['FRAME', 'SENSOR']) * sof2.qty_ord).groupby('site_id').agg(firm=('qty_ord', 'sum'), kestrel=('k', 'sum'))
dep['kestrel_share'] = dep.kestrel / dep.firm

# priority customers
contract_p1 = {963: 'DOC-00701 eff 2026-10-24', 809: 'DOC-05165 eff 2026-10-24', 2323: 'DOC-06846 eff 2026-10-24'}
pend = {5297: 'DOC-02689 eff 2026-12-02 (after need-by; not active)'}
pri = sof.assign(contract_p1=sof.cust_id.isin(contract_p1), master_p1=sof.tier_cd == 'P1')
pri = pri.merge(x[['site_id', 'item_id', 'short', 'firm_due', 'usable_ea', 'units']].rename(columns={'firm_due': 'site_item_firm_due', 'short': 'site_item_short', 'units': 'alloc_current_rule'}), on=['site_id', 'item_id'], how='left')
cp = pri[pri.contract_p1 | pri.cust_id.isin(pend)]
out = {'backend': backend() + '; networkx ' + nx.__version__ + ', CPU control for cuGraph',
       'totals': {'firm_due': int(x.firm_due.sum()), 'short': int(x.short.sum()), 'short_site_items': int((x.short > 0).sum()),
                  'sites_short': int((by_site.short > 0).sum()), 'short_due_to_cut': int(x.short_due_to_cut.sum()),
                  'short_by_cause': sh.groupby('cause').short.agg(['size', 'sum']).astype(int).to_dict('index'),
                  'short_where_hub_supply_could_cover_if_reallocated': int(sh[sh.hub_can_cover_if_reallocated].short.sum())},
       'by_family': x.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), short_due_to_cut=('short_due_to_cut', 'sum')).astype(int).to_dict('index'),
       'by_hub_top10': by_hub.sort_values('short', ascending=False).head(10).to_dict('records'),
       'by_site_top15': by_site.sort_values('short', ascending=False).head(15).to_dict('records'),
       'kestrel_graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(),
                         'hubs_reached': sum(n.startswith('HUB') for n in reach), 'sites_reached': sum(n.startswith('SITE') for n in reach),
                         'customers_reached': sum(n.startswith('CUST') for n in reach),
                         'kestrel_unit_share_of_firm_due': round(float(dep.kestrel.sum() / dep.firm.sum()), 4),
                         'sites_kestrel_share_ge_50pct': int((dep.kestrel_share >= .5).sum()),
                         'kestrel_supply_arriving_revised_vs_asn': [int(arr[arr.sup_id == 1].qty_expected.sum()), int(arr[arr.sup_id == 1].qty_ship.sum())]},
       'priority_customers': {
           'contract_amendments_active': contract_p1, 'contract_amendments_not_active': pend,
           'master_tier_for_amended_customers': q("select cust_id,cust_nm,tier_cd from dim_customer where cust_id in (963,809,2323,5297)").to_dict('records'),
           'contract_p1_firm_lines': cp[['so_id', 'line_no', 'cust_id', 'cust_nm', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'site_item_firm_due', 'usable_ea', 'alloc_current_rule', 'site_item_short']].to_dict('records'),
           'all_orders_of_these_customers': so[so.cust_id.isin(list(contract_p1) + list(pend))][['so_id', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'status_cd', 'ord_type_cd', 'firm_due']].to_dict('records'),
           'master_p1_firm_due_units': int(pri[pri.master_p1].qty_ord.sum()),
           'master_p1_site_items_short': int(pri[pri.master_p1 & (pri.site_item_short > 0)][['site_id', 'item_id']].drop_duplicates().shape[0])}}
save_json('q3_exposure.json', out)
import json; print(json.dumps(out, indent=1, default=str)[:6000])
