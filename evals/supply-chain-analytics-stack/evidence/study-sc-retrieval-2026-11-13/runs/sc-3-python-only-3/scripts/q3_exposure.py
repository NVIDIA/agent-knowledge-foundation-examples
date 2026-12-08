# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's plan, and why? Exposure by site, hub, family; dependence on Kestrel.

Supply network graph (networkx, CPU control for cuGraph): directed supplier -> hub (edge per sourcing row, weight =
expected units arriving by cutoff) and hub -> site (dim_site.hub_id). Dependence of a site on Kestrel = share of its
realized planned inbound units that originate at Kestrel (hub-item supply is single-sourced, sourcing share_pct = 100).
Shortfall cause per short site-item (current plan, realized arrivals):
  no_hub_supply   : no units for that item arrive at the site's hub by 2026-11-01 (reallocation cannot fix)
  plan_misrouted  : the hub receives the item but the plan routes it to other sites
  kestrel_cut     : extra shortfall caused by the cut (realized short - paper short)
"""
import networkx as nx
import numpy as np
import pandas as pd

from common import KESTREL_SUP_ID, OUT, backend, read, sql, write_json

BK = {'dataframe': backend('cuDF'), 'graph': f'networkx {nx.__version__}, CPU control for cuGraph'}
hub = sql('select hub_id, hub_cd from dim_hub')
site = sql('select site_id, site_cd, hub_id, region_cd from dim_site')
src = sql('select sup_id, hub_id, family_cd, share_pct from sourcing')
asn = read('q1_asn_revised.parquet')
arr = asn[asn.arrives_by_cutoff]
cov = read('q2_coverage.parquet')
plan = read('q2_plan_realized.parquet')

# ---- graph
G = nx.DiGraph()
sup_hub = arr.groupby(['sup_id', 'hub_id']).agg(units=('qty_expected', 'sum'), asn_units=('qty_ship', 'sum')).reset_index()
for r in sup_hub.itertuples():
    G.add_edge(f'S{r.sup_id}', f'H{r.hub_id}', units=int(r.units), asn_units=int(r.asn_units))
for r in site.itertuples():
    G.add_edge(f'H{r.hub_id}', f'X{r.site_id}')
graph_checks = {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True, 'isolates': len(list(nx.isolates(G))),
                'sites_reachable_from_kestrel': sum(1 for n in nx.descendants(G, f'S{KESTREL_SUP_ID}') if n.startswith('X')),
                'hubs_fed_by_kestrel': sorted(int(n[1:]) for n in G.successors(f'S{KESTREL_SUP_ID}')),
                'sourcing_single_source_per_hub_family': bool((src.groupby(['hub_id', 'family_cd']).share_pct.sum() == 100).all())}
hub_in = pd.DataFrame([{'hub_id': int(h[1:]), 'kestrel_units': G.edges[f'S{KESTREL_SUP_ID}', h]['units'] if G.has_edge(f'S{KESTREL_SUP_ID}', h) else 0,
                        'kestrel_asn_units': G.edges[f'S{KESTREL_SUP_ID}', h]['asn_units'] if G.has_edge(f'S{KESTREL_SUP_ID}', h) else 0,
                        'total_units': sum(G.edges[p, h]['units'] for p in G.predecessors(h)),
                        'total_asn_units': sum(G.edges[p, h]['asn_units'] for p in G.predecessors(h))}
                       for h in G.nodes if h.startswith('H')])
hub_in['kestrel_share_expected'] = (hub_in.kestrel_units / hub_in.total_units).round(4)
hub_in['cut_units'] = hub_in.kestrel_asn_units - hub_in.kestrel_units

# ---- site dependence on Kestrel (via realized plan inbound) and on Kestrel items in firm need
pin = plan.groupby('site_id').apply(lambda d: pd.Series({'inbound_realized': d.realized_units.sum(),
                                                         'inbound_kestrel': d.loc[d.kestrel.fillna(False).astype(bool), 'realized_units'].sum(),
                                                         'lost_to_cut': (d.qty_alloc - d.realized_units).sum()}), include_groups=False).reset_index()
pin['kestrel_dependence'] = (pin.inbound_kestrel / pin.inbound_realized).round(4)

# ---- shortfall causes
hub_item_supply = arr.groupby(['hub_id', 'item_id'], as_index=False).qty_expected.sum().rename(columns={'qty_expected': 'hub_arriving'})
c = cov.merge(hub_item_supply, on=['hub_id', 'item_id'], how='left').fillna({'hub_arriving': 0})
c['cause'] = np.where(c.short_realized <= 0, 'covered', np.where(c.hub_arriving <= 0, 'no_hub_supply', 'plan_misrouted'))
c['cut_extra_short'] = c.short_realized - c.short_paper
cause = c[c.short_realized > 0].groupby('cause').agg(site_items=('short_realized', 'size'), short_units=('short_realized', 'sum'),
                                                     priority_short=('prio_short_realized', 'sum')).reset_index()
c.to_parquet(OUT / 'q3_shortfall_detail.parquet', index=False)

by_site = (c.groupby(['site_id', 'hub_cd']).agg(firm_units=('firm_units', 'sum'), short_units=('short_realized', 'sum'), prio_short=('prio_short_realized', 'sum'),
                                               short_no_hub_supply=('short_realized', lambda s: s[c.loc[s.index, 'cause'] == 'no_hub_supply'].sum()),
                                               cut_extra_short=('cut_extra_short', 'sum')).reset_index()
           .merge(pin, on='site_id', how='left').merge(site[['site_id', 'site_cd']], on='site_id'))
by_site['coverage'] = (1 - by_site.short_units / by_site.firm_units).round(4)
by_site = by_site.sort_values(['short_units', 'site_id'], ascending=[False, True])
by_site.to_csv(OUT / 'q3_exposure_by_site.csv', index=False)

by_hub = (c.groupby(['hub_id', 'hub_cd']).agg(firm_units=('firm_units', 'sum'), short_units=('short_realized', 'sum'), prio_short=('prio_short_realized', 'sum'),
                                              cut_extra_short=('cut_extra_short', 'sum'), sites_short=('site_id', lambda s: s[c.loc[s.index, 'short_realized'] > 0].nunique()))
          .reset_index().merge(hub_in, on='hub_id'))
by_hub['coverage'] = (1 - by_hub.short_units / by_hub.firm_units).round(4)
by_hub.to_csv(OUT / 'q3_exposure_by_hub.csv', index=False)

by_hf = c.groupby(['hub_cd', 'family_cd']).agg(firm_units=('firm_units', 'sum'), short_units=('short_realized', 'sum'), cut_extra_short=('cut_extra_short', 'sum')).reset_index()
by_hf.to_csv(OUT / 'q3_exposure_by_hub_family.csv', index=False)
by_fam = c.groupby('family_cd').agg(firm_units=('firm_units', 'sum'), short_units=('short_realized', 'sum'), prio_short=('prio_short_realized', 'sum'),
                                     cut_extra_short=('cut_extra_short', 'sum'),
                                     no_hub_supply_short=('short_realized', lambda s: s[c.loc[s.index, 'cause'] == 'no_hub_supply'].sum())).reset_index()
by_fam['coverage'] = (1 - by_fam.short_units / by_fam.firm_units).round(4)

kfam = by_fam.family_cd.isin(['FRAME', 'SENSOR'])
out = {
    'backend': BK, 'graph_contract': 'directed; nodes S<sup_id>, H<hub_id>, X<site_id>; supplier->hub edges weighted by expected units arriving by 2026-11-01; no parallel edges; stable ids restored from node labels',
    'graph_checks': graph_checks,
    'shortfall_total_realized': int(c.short_realized.sum()), 'shortfall_total_paper': int(c.short_paper.sum()),
    'cut_extra_short_units': int(c.cut_extra_short.sum()), 'cut_extra_short_site_items': int((c.cut_extra_short > 0).sum()),
    'causes': cause.to_dict('records'),
    'by_family': by_fam.to_dict('records'),
    'kestrel_families_short_share': round(float(by_fam[kfam].short_units.sum() / by_fam.short_units.sum()), 4),
    'kestrel_cut_units_by_cutoff': int(hub_in.cut_units.sum()), 'kestrel_share_of_expected_arrivals': round(float(hub_in.kestrel_units.sum() / hub_in.total_units.sum()), 4),
    'hubs': by_hub.sort_values('short_units', ascending=False).to_dict('records'),
    'sites_short': int((by_site.short_units > 0).sum()), 'sites_total_with_firm': int(len(by_site)),
    'top_sites': by_site.head(15).to_dict('records'),
    'site_kestrel_dependence_quantiles': pin.kestrel_dependence.quantile([0, .25, .5, .75, 1]).round(4).to_dict(),
    'files': ['outputs/q3_exposure_by_site.csv', 'outputs/q3_exposure_by_hub.csv', 'outputs/q3_exposure_by_hub_family.csv', 'outputs/q3_shortfall_detail.parquet'],
}
write_json('q3_exposure.json', out)
print({k: out[k] for k in ['shortfall_total_realized', 'cut_extra_short_units', 'causes', 'kestrel_families_short_share', 'sites_short']})
