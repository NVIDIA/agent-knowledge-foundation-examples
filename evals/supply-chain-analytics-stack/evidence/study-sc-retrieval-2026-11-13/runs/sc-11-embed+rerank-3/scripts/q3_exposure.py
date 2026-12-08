# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short of firm due orders (current rule on governing arrivals), why, and how dependent
they are on the disrupted supplier (Kestrel Components Ltd, sup_id 1).
Graph: supplier -> hub -> site flow network (networkx, CPU control for cuGraph); edge weights = governing in-window
units (supplier->hub) and current-rule allocation (hub->site). Outputs: outputs/q3_*.csv/json"""
import networkx as nx
import numpy as np
import pandas as pd

from common import OUT, backend, read, write_json

d = pd.read_parquet(OUT / 'q2_plan_site_item.parquet')
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
sup = pd.read_parquet(OUT / 'q1_hub_item_supply.parquet')
hub = read('dim_hub'); site = read('dim_site')
KESTREL = 1

# ---- reason codes per short site-item ----
win = sup[['hub_id', 'item_id', 'arriving', 'asn_qty', 'sup_id']]
late = asn[~asn.in_window][['hub_id', 'item_id', 'eta_dt', 'qty_governing']].rename(columns={'eta_dt': 'late_eta', 'qty_governing': 'late_qty'})
hubneed = d.groupby(['hub_id', 'item_id'], as_index=False).net_firm_need.sum().rename(columns={'net_firm_need': 'hub_net_firm_need'})
x = d.merge(win, on=['hub_id', 'item_id'], how='left').merge(late, on=['hub_id', 'item_id'], how='left').merge(hubneed, on=['hub_id', 'item_id'])
x['short'] = x.short_rule_on_arrivals
x['short_due_to_cut'] = (x.short_rule_on_arrivals - x.short_as_written).clip(lower=0)
s = x[x.short > 0].copy()
s['reason'] = np.select(
    [s.arriving.isna() & s.late_eta.notna(), s.arriving.isna(), s.hub_net_firm_need > s.arriving],
    ['no_ASN_by_2026-11-01 (ASN arrives after cutoff)', 'no_ASN_for_hub_item', 'hub_item_supply_below_firm_need'],
    default='equal_split_rule_misallocates')
s['has_nonusable_stock'] = s.not_usable_ea > 0
s['kestrel_family'] = s.family_cd.isin(['FRAME', 'SENSOR'])
s.to_csv(OUT / 'q3_short_site_items.csv', index=False)

reasons = s.groupby('reason').agg(site_items=('short', 'size'), units=('short', 'sum')).reset_index()
fam = x.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), short_due_to_cut=('short_due_to_cut', 'sum')).reset_index()
fam['coverage'] = (1 - fam.short / fam.firm_due).round(4)

# ---- hub level: supply cut + shortfall ----
hk = asn[asn.in_window].assign(kes=lambda a: a.sup_id == KESTREL).groupby('hub_id').apply(
    lambda a: pd.Series({'in_window_original': a.qty_ship.sum(), 'in_window_governing': a.qty_governing.sum(),
                         'kestrel_original': a.loc[a.kes, 'qty_ship'].sum(), 'kestrel_governing': a.loc[a.kes, 'qty_governing'].sum()}),
    include_groups=False).reset_index()
hk['kestrel_share_of_inbound'] = (hk.kestrel_governing / hk.in_window_governing).round(4)
hk['kestrel_cut_units'] = hk.kestrel_original - hk.kestrel_governing
hs = x.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), short_due_to_cut=('short_due_to_cut', 'sum'),
                             sites_short=('site_id', lambda v: v[x.loc[v.index, 'short'] > 0].nunique())).reset_index()
hubx = hk.merge(hs, on='hub_id').merge(hub, on='hub_id')
hubx['coverage'] = (1 - hubx.short / hubx.firm_due).round(4)
hubx.to_csv(OUT / 'q3_hub_exposure.csv', index=False)
hubfam = x.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum')).reset_index()
hubfam.to_csv(OUT / 'q3_hub_family_exposure.csv', index=False)

# ---- graph: supplier -> hub -> site; Kestrel dependence per site ----
G = nx.DiGraph()
for r in asn[asn.in_window].groupby(['sup_id', 'hub_id']).qty_governing.sum().reset_index().itertuples():
    G.add_edge(f'S{r.sup_id}', f'H{r.hub_id}', w=float(r.qty_governing))
for r in d.groupby(['hub_id', 'site_id']).alloc_rule_on_arrivals.sum().reset_index().itertuples():
    if r.alloc_rule_on_arrivals > 0:
        G.add_edge(f'H{r.hub_id}', f'T{r.site_id}', w=float(r.alloc_rule_on_arrivals))
# Kestrel share of each site's inbound via its hub (flow-proportional propagation)
hub_k = {f'H{h}': G[f'S{KESTREL}'][f'H{h}']['w'] / sum(G[u][f'H{h}']['w'] for u in G.predecessors(f'H{h}'))
         for h in hub.hub_id if G.has_edge(f'S{KESTREL}', f'H{h}')}
# exact site-level Kestrel dependence: share of the site's rule allocation in Kestrel-sourced hub-items
kx = x.assign(kes_alloc=np.where(x.sup_id == KESTREL, x.alloc_rule_on_arrivals, 0))
site_dep = kx.groupby('site_id').agg(hub_id=('hub_id', 'first'), inbound=('alloc_rule_on_arrivals', 'sum'), kestrel_inbound=('kes_alloc', 'sum'),
                                     firm_due=('firm_due', 'sum'), short=('short', 'sum'), short_due_to_cut=('short_due_to_cut', 'sum'),
                                     kestrel_family_firm_due=('firm_due', lambda v: v[kx.loc[v.index, 'family_cd'].isin(['FRAME', 'SENSOR'])].sum())).reset_index()
site_dep['kestrel_share_inbound'] = (site_dep.kestrel_inbound / site_dep.inbound.replace(0, np.nan)).round(4)
site_dep['coverage'] = (1 - site_dep.short / site_dep.firm_due.replace(0, np.nan)).round(4)
site_dep = site_dep.merge(site[['site_id', 'site_cd', 'site_nm']], on='site_id')
site_dep.sort_values('short', ascending=False).to_csv(OUT / 'q3_site_exposure.csv', index=False)
reach = nx.descendants(G, f'S{KESTREL}')

# lateral-transfer potential for structurally short items (same hub, sibling usable stock beyond own firm due + 1 wk forecast)
sib = d.assign(spare=(d.usable_ea - d.firm_due - d.fcst_wk1_base).clip(lower=0)).groupby(['hub_id', 'item_id'], as_index=False).spare.sum()
struct = s[s.reason.str.startswith('no_ASN')].merge(sib, on=['hub_id', 'item_id'], how='left')
lat = struct.groupby(['hub_id', 'item_id']).agg(short=('short', 'sum'), spare=('spare', 'first')).reset_index()

out = {'backend': backend('cuDF') + '; networkx ' + nx.__version__ + ', CPU control for cuGraph',
       'basis': 'current rule (equal split) applied to governing arrivals by 2026-11-01; firm = SOP-114 definition; stock = usable status 10 EA',
       'totals': {'firm_due': int(x.firm_due.sum()), 'short': int(x.short.sum()), 'site_items_short': len(s), 'sites_short': int(s.site_id.nunique()),
                  'hubs_with_short': int(s.hub_id.nunique()), 'short_due_to_kestrel_cut': int(x.short_due_to_cut.sum())},
       'reasons': reasons.to_dict('records'),
       'short_site_items_with_nonusable_stock': int(s.has_nonusable_stock.sum()),
       'by_family': fam.to_dict('records'),
       'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'kestrel_reaches_hubs': sum(n.startswith('H') for n in reach),
                 'kestrel_reaches_sites': sum(n.startswith('T') for n in reach),
                 'kestrel_share_of_hub_inbound_min_max': [round(min(hub_k.values()), 4), round(max(hub_k.values()), 4)]},
       'kestrel_site_dependence': {'sites_with_kestrel_inbound': int((site_dep.kestrel_inbound > 0).sum()),
                                   'median_share': float(site_dep.kestrel_share_inbound.median()),
                                   'sites_share_ge_0.5': int((site_dep.kestrel_share_inbound >= 0.5).sum())},
       'kestrel_cut_units_in_window': int(hk.kestrel_cut_units.sum()),
       'lateral_transfer_potential': {'structural_short_hub_items': len(lat), 'structural_short_units': int(lat.short.sum()),
                                      'coverable_by_sibling_spare_stock_units': int(np.minimum(lat.short, lat.spare).sum()),
                                      'note': 'spare = usable - own firm due - own BASE wk1 forecast at sibling sites in same hub; transfers are an option for review, not booked'},
       'top_sites_short': site_dep.sort_values('short', ascending=False).head(15)[['site_id', 'site_cd', 'hub_id', 'firm_due', 'short', 'coverage', 'kestrel_share_inbound']].to_dict('records'),
       'hubs': hubx.sort_values('short', ascending=False)[['hub_cd', 'firm_due', 'short', 'coverage', 'sites_short', 'kestrel_share_of_inbound', 'kestrel_cut_units', 'short_due_to_cut']].to_dict('records')}
write_json('q3_summary.json', out)
import json; print(json.dumps({k: out[k] for k in ['totals', 'reasons', 'by_family', 'graph', 'kestrel_site_dependence', 'lateral_transfer_potential', 'short_site_items_with_nonusable_stock']}, indent=1, default=str))
print(hubx.sort_values('short', ascending=False).head(8)[['hub_cd', 'firm_due', 'short', 'coverage', 'kestrel_share_of_inbound', 'short_due_to_cut']].to_string())
