# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's plan on revised arrivals, and why; exposure by site/hub/family and
dependence on the disrupted supplier (Kestrel). Supply network built as a directed graph supplier -> hub -> site
(networkx, CPU control for cuGraph); dependence = share of a site's net firm need (due - usable stock) on items
whose only path runs through Kestrel."""
import networkx as nx
import numpy as np
import pandas as pd

from common import OUT, sql, write_csv, write_json

cov = pd.read_csv(OUT / 'q2_due_coverage_current.csv')
sup = pd.read_csv(OUT / 'q1_expected_supply.csv')
win = sup[sup.arrives_in_window]
hubs = sql('select hub_id, hub_cd from dim_hub')
sites = sql('select site_id, site_nm, hub_id from dim_site')
sourcing = sql('select sup_id, hub_id, family_cd, share_pct from sourcing')

# ---- graph: supplier -> hub (sourcing, weight share), hub -> site
G = nx.DiGraph()
for r in sourcing.itertuples():
    u, v = f'sup:{r.sup_id}', f'hub:{r.hub_id}'
    if G.has_edge(u, v):
        G[u][v]['families'][r.family_cd] = r.share_pct / 100
    else:
        G.add_edge(u, v, families={r.family_cd: r.share_pct / 100})
for r in sites.itertuples():
    G.add_edge(f'hub:{r.hub_id}', f'site:{r.site_id}')
kestrel_sites = nx.descendants(G, 'sup:1')
kest_fam = set().union(*(d['families'] for _, _, d in G.out_edges('sup:1', data=True)))
graph_info = {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
              'kestrel_hubs': sorted(int(n[4:]) for n in G.successors('sup:1')),
              'kestrel_families': sorted(kest_fam),
              'sites_reachable_from_kestrel': sum(1 for n in kestrel_sites if n.startswith('site:')),
              'kestrel_family_share_pct': sorted(sourcing[sourcing.sup_id == 1].share_pct.unique().tolist())}

# ---- per site-item cause of shortfall (current rule on revised arrivals)
hi = win.groupby(['hub_id', 'item_id'], as_index=False).agg(arrive_rev=('qty_rev', 'sum'), arrive_asn=('qty_ship', 'sum'))
late = sup[~sup.arrives_in_window].groupby(['hub_id', 'item_id'], as_index=False).agg(late_rev=('qty_rev', 'sum'), late_eta=('eta_dt', 'min'))
cov['net_need'] = (cov.due - cov.stock).clip(lower=0)
hub_need = cov.groupby(['hub_id', 'item_id'], as_index=False).net_need.sum().rename(columns={'net_need': 'hub_net_need'})
cov = cov.merge(hi, on=['hub_id', 'item_id'], how='left').merge(hub_need, on=['hub_id', 'item_id']).merge(
    late, on=['hub_id', 'item_id'], how='left').fillna({'arrive_rev': 0, 'arrive_asn': 0, 'late_rev': 0})
cov['short'] = cov.due - cov.covered_exec
cov['short_written'] = cov.due - cov.covered_written
cov['cut_loss'] = cov.short - cov.short_written            # extra shortfall caused by the supplier cut under today's rule
cov['kestrel'] = cov.family_cd.isin(kest_fam)


def cause(r):
    if r.short <= 0:
        return 'covered'
    if r.arrive_rev == 0 and r.late_rev > 0:
        return 'hub supply arrives after 2026-11-01 (ASN eta 11-02..11-07)'
    if r.arrive_rev == 0:
        return 'no ASN for item at hub (stock only)'
    if r.hub_net_need > r.arrive_rev:
        return 'hub supply below hub net need'
    if r.cut_loss > 0:
        return 'supplier cut reduced planned share'
    return 'plan directs hub supply elsewhere'


cov['cause'] = cov.apply(cause, axis=1)
cov = cov.merge(hubs, on='hub_id')
write_csv('q3_site_item_exposure.csv', cov)

causes = cov[cov.short > 0].groupby('cause').agg(site_items=('short', 'size'), short_units=('short', 'sum')).reset_index()
by_hub = cov.groupby(['hub_id', 'hub_cd']).agg(due=('due', 'sum'), short=('short', 'sum'), cut_loss=('cut_loss', 'sum'),
                                               kestrel_due=('due', lambda s: s[cov.loc[s.index, 'kestrel']].sum())).reset_index()
by_hub['coverage'] = 1 - by_hub.short / by_hub.due
by_hub['kestrel_due_share'] = by_hub.kestrel_due / by_hub.due
by_hub['kestrel_cut'] = by_hub.hub_cd.map(win[win.sup_id == 1].groupby('hub_cd').apply(lambda g: 1 - g.qty_rev.sum() / g.qty_ship.sum(), include_groups=False)).round(3)
write_csv('q3_exposure_by_hub.csv', by_hub.sort_values('short', ascending=False))
by_fam = cov.groupby('family_cd').agg(due=('due', 'sum'), short=('short', 'sum'), cut_loss=('cut_loss', 'sum')).reset_index()
by_hub_fam = cov.groupby(['hub_cd', 'family_cd']).agg(due=('due', 'sum'), short=('short', 'sum')).reset_index()
write_csv('q3_exposure_by_hub_family.csv', by_hub_fam)
by_site = cov.groupby(['site_id', 'hub_cd']).agg(due=('due', 'sum'), short=('short', 'sum'), cut_loss=('cut_loss', 'sum'),
                                                  net_need=('net_need', 'sum'),
                                                  kestrel_net_need=('net_need', lambda s: s[cov.loc[s.index, 'kestrel']].sum()),
                                                  priority_due=('due_priority', 'sum'),
                                                  priority_short=('due_priority', lambda s: (s - cov.loc[s.index, 'covered_priority_exec']).sum())).reset_index()
by_site['kestrel_dependence'] = np.where(by_site.net_need > 0, by_site.kestrel_net_need / by_site.net_need.where(by_site.net_need > 0), 0)
by_site['coverage'] = 1 - by_site.short / by_site.due
by_site = by_site.merge(sites[['site_id', 'site_nm']], on='site_id').sort_values('short', ascending=False)
write_csv('q3_exposure_by_site.csv', by_site)

write_json('q3_summary.json', {
    'graph': graph_info, 'causes': causes.to_dict('records'),
    'sites_short': int((by_site.short > 0).sum()), 'sites_with_due': int(len(by_site)),
    'short_units_total': float(cov.short.sum()), 'cut_loss_units_total': float(cov.cut_loss.sum()),
    'by_family': by_fam.to_dict('records'),
    'top_hubs': by_hub.sort_values('short', ascending=False).head(10).to_dict('records'),
    'top_sites': by_site.head(15).to_dict('records'),
    'priority_short_units': float(by_site.priority_short.sum()),
    'sites_majority_kestrel_dependent': int((by_site.kestrel_dependence > 0.5).sum()),
})
print(graph_info); print(causes); print(by_fam); print(by_hub.sort_values('short', ascending=False).head(8)); print(by_site.head(8))
