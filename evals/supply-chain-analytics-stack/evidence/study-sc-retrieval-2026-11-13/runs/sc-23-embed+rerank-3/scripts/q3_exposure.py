# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's plan (realized on actual arrivals), and why.

Exposure = firm due units (R/STD, req_dt <= 2026-11-02) not covered by usable stock + realized plan allocation.
Each short unit is attributed to one cause (in order):
  no_supply_by_cutoff  - no ASN for that hub-item arrives by 2026-11-01 (after the cut), so nothing to allocate
  not_in_plan_site_set - supply arrives at the hub but plan 2 gives this site nothing
  plan_share_too_small - site gets a plan share but it does not cover its net firm need
and the extra shortfall caused by the Kestrel cut (realized minus as-written plan) is reported separately.
Supplier dependence uses a directed supplier->hub->site graph built from ASNs arriving by cutoff
(networkx, CPU control for cuGraph): a site depends on Kestrel for an item family when Kestrel is the
only supplier reaching that hub for that family.
"""
import json
import networkx as nx
import numpy as np
import pandas as pd
from common import load_base, supply, OUT, CSV, PD_BACKEND

si, site, item, hub = load_base()
sup = supply('base')
w = pd.read_csv(OUT / 'q2_coverage_as_written.csv')
r = pd.read_csv(OUT / 'q2_coverage_realized.csv')
d = r.merge(si[['site_id', 'item_id', 'hub_id', 'need_prio', 'need_firm', 'qty_alloc']], on=['site_id', 'item_id'])
d = d.merge(w[['site_id', 'item_id', 'short_firm']].rename(columns={'short_firm': 'short_as_written'}), on=['site_id', 'item_id'])
d = d.merge(sup[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'], how='left').fillna({'supply': 0})
d = d[d.firm_prio + d.firm_other > 0]
d['cause'] = np.select([d.supply == 0, d.qty_alloc == 0], ['no_supply_by_cutoff', 'not_in_plan_site_set'], 'plan_share_too_small')
d['cut_induced_short'] = (d.short_firm - d.short_as_written).clip(lower=0)
d['kestrel_family'] = d.family_cd.isin(['FRAME', 'SENSOR'])
short = d[d.short_firm > 0]
cause = short.groupby('cause').agg(site_items=('short_firm', 'size'), units=('short_firm', 'sum'))

# graph: supplier -> hub (edge per family with arriving units) ; hub -> site
a = pd.read_csv(OUT / 'q1_asn_expected.csv')
a = a[a.arrives_by_cutoff]
G = nx.DiGraph()
for (s, h, f), q in a.groupby(['sup_id', 'hub_id', 'family_cd']).qty_expected.sum().items():
    G.add_edge(f'SUP{s}', f'HUB{h}', **{f: q})
for s_id, h in site[['site_id', 'hub_id']].itertuples(index=False):
    G.add_edge(f'HUB{h}', f'SITE{s_id}')
reach_k = nx.descendants(G, 'SUP1')
fam_sup = a.groupby(['hub_id', 'family_cd']).sup_id.nunique()
sole = fam_sup[fam_sup == 1].rename('n_sup').reset_index()
sole = sole.merge(a[['hub_id', 'family_cd', 'sup_id']].drop_duplicates(), on=['hub_id', 'family_cd'])
k_sole = sole[sole.sup_id == 1]
graph = {'backend': f'networkx {nx.__version__}, CPU control for cuGraph', 'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(),
         'directed': True, 'edge_rule': 'supplier->hub if any ASN arrives by 2026-11-01; hub->site from dim_site',
         'sites_reachable_from_kestrel': sum(1 for n in reach_k if n.startswith('SITE')),
         'hubs_reachable_from_kestrel': sum(1 for n in reach_k if n.startswith('HUB')),
         'hub_family_pairs_kestrel_sole_source': int(len(k_sole)), 'kestrel_families': sorted(k_sole.family_cd.unique().tolist())}

# site-level firm dependence on Kestrel
fd = d.groupby('site_id').apply(lambda g: pd.Series({'firm_due': g.firm_prio.sum() + g.firm_other.sum(),
                                                     'firm_due_kestrel': (g.firm_prio + g.firm_other)[g.kestrel_family].sum(),
                                                     'short': g.short_firm.sum(), 'short_kestrel': g.short_firm[g.kestrel_family].sum(),
                                                     'cut_induced_short': g.cut_induced_short.sum()}), include_groups=False).reset_index()
fd = fd.merge(site[['site_id', 'site_cd', 'hub_id']], on='site_id').merge(hub[['hub_id', 'hub_cd']], on='hub_id')
fd['kestrel_dependence'] = (fd.firm_due_kestrel / fd.firm_due).round(4)
fd['fill_rate'] = (1 - fd.short / fd.firm_due).round(4)
fd.sort_values('short', ascending=False).to_csv(OUT / 'q3_site_exposure.csv', index=False)

hubx = d.groupby('hub_id').agg(firm_due=('firm_prio', 'sum'), fo=('firm_other', 'sum'), short=('short_firm', 'sum'),
                               cut_induced=('cut_induced_short', 'sum')).reset_index()
hubx['firm_due'] += hubx.pop('fo')
hubx = hubx.merge(hub, on='hub_id'); hubx['fill_rate'] = (1 - hubx.short / hubx.firm_due).round(4)
hubx.sort_values('short', ascending=False).to_csv(OUT / 'q3_hub_exposure.csv', index=False)
hf = d.groupby(['hub_id', 'family_cd']).agg(short=('short_firm', 'sum'), cut_induced=('cut_induced_short', 'sum')).reset_index()
hf.to_csv(OUT / 'q3_hub_family_exposure.csv', index=False)
famx = d.groupby('family_cd').agg(firm_due=('firm_other', 'sum'), fp=('firm_prio', 'sum'), short=('short_firm', 'sum'),
                                  cut_induced=('cut_induced_short', 'sum'), site_items_short=('short_firm', lambda s: int((s > 0).sum())))
famx['firm_due'] += famx.pop('fp'); famx['fill_rate'] = (1 - famx.short / famx.firm_due).round(4)
causef = short.pivot_table(index='family_cd', columns='cause', values='short_firm', aggfunc='sum', fill_value=0)

# priority customers
lines = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
pl = lines[lines.cust_id.isin([1151, 3683, 4866, 5694])].merge(d[['site_id', 'item_id', 'usable_ea', 'units', 'short_firm', 'cause', 'family_cd']],
                                                                 on=['site_id', 'item_id'], how='left')
pl.to_csv(OUT / 'q3_priority_customer_lines.csv', index=False)

res = {'backend': PD_BACKEND, 'basis': 'plan 2 realized on arrivals after KCL-2026-118 + R1',
       'firm_short_units': int(d.short_firm.sum()), 'site_items_short': int((d.short_firm > 0).sum()),
       'sites_short': int(short.site_id.nunique()), 'sites_with_firm_due': int(d.site_id.nunique()),
       'cause_breakdown': cause.reset_index().to_dict('records'), 'cause_by_family': causef.reset_index().to_dict('records'),
       'cut_induced_short_units': int(d.cut_induced_short.sum()),
       'cut_induced_site_items': int((d.cut_induced_short > 0).sum()),
       'by_family': famx.reset_index().to_dict('records'),
       'top_hubs': hubx.sort_values('short', ascending=False).head(10)[['hub_cd', 'firm_due', 'short', 'cut_induced', 'fill_rate']].to_dict('records'),
       'top_sites': fd.sort_values('short', ascending=False).head(10)[['site_cd', 'hub_cd', 'firm_due', 'short', 'short_kestrel', 'kestrel_dependence']].to_dict('records'),
       'kestrel_firm_share': float(d[d.kestrel_family][['firm_prio', 'firm_other']].sum().sum() / d[['firm_prio', 'firm_other']].sum().sum()),
       'graph': graph,
       'priority_customer_lines': pl[['cust_id', 'so_id', 'line_no', 'site_id', 'item_id', 'family_cd', 'qty_ord', 'req_dt', 'usable_ea', 'units', 'short_firm', 'cause']].to_dict('records')}
json.dump(res, open(OUT / 'q3_exposure.json', 'w'), indent=1, default=int)
print(json.dumps({k: v for k, v in res.items() if k != 'priority_customer_lines'}, indent=1, default=int))
print(pl)
