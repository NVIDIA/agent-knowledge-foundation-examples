# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: Which sites fall short, and why? Firm-due exposure by site, hub and family under the current rule on revised
supply, split by cause, plus dependence on the disrupted supplier (Kestrel, sup_id 1) from a supplier->hub->site
graph. networkx is the CPU control for cuGraph."""
import networkx as nx
import numpy as np
import pandas as pd

from common import DISRUPTED_SUP, OUT, backend, sql, write_json

BK = backend()
cov = pd.read_parquet(OUT / 'q2_coverage_site_item.parquet')  # current rule on revised supply
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
cur = pd.read_parquet(OUT / 'q2_current_rule_on_revised_supply.parquet')
sites = sql('select site_id, site_cd, site_nm, hub_id from dim_site')
hubs = sql('select hub_id, hub_cd from dim_hub')
items = sql('select item_id, family_cd from dim_item')
src = sql('select * from sourcing')

arr = asn[asn.arrives_by_cutoff]
hub_item = arr.groupby(['hub_id', 'item_id'], as_index=False).agg(
    sup_id=('sup_id', 'first'), asn_qty=('qty_ship', 'sum'), supply=('qty_effective', 'sum'))
late = asn[~asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).agg(late_qty=('qty_effective', 'sum'))

c = (cov.merge(sites[['site_id', 'hub_id']], on='site_id').merge(items, on='item_id')
     .merge(hub_item, on=['hub_id', 'item_id'], how='left').merge(late, on=['hub_id', 'item_id'], how='left'))
c['short_from_cut'] = (c.short - (c.firm_units - c.covered_as_written)).clip(lower=0)
cause = np.select(
    [c.short <= 0, c.supply.isna() & c.late_qty.notna(), c.supply.isna(), c.short_from_cut > 0],
    ['covered', 'inbound arrives after 2026-11-01', 'no inbound ASN for item at hub',
     'Kestrel cut reduced pro-rata share'],
    'arriving supply not allocated to this site under current plan')
c['cause'] = cause
c.to_parquet(OUT / 'q3_exposure_site_item.parquet', index=False)

short = c[c.short > 0]
by_cause = short.groupby('cause').agg(site_items=('short', 'size'), sites=('site_id', 'nunique'),
                                      short_units=('short', 'sum'), prio_short=('prio_short', 'sum')).reset_index()
by_family = c.groupby('family_cd').agg(firm=('firm_units', 'sum'), short=('short', 'sum'),
                                       prio_short=('prio_short', 'sum'), short_from_cut=('short_from_cut', 'sum'))
by_family['fill'] = 1 - by_family.short / by_family.firm
by_hub = c.groupby('hub_id').agg(firm=('firm_units', 'sum'), short=('short', 'sum'), prio_short=('prio_short', 'sum'),
                                 short_from_cut=('short_from_cut', 'sum')).merge(hubs, on='hub_id')
by_hub['fill'] = 1 - by_hub.short / by_hub.firm
by_site = c.groupby('site_id').agg(firm=('firm_units', 'sum'), short=('short', 'sum'), prio_short=('prio_short', 'sum'),
                                   short_from_cut=('short_from_cut', 'sum')).reset_index().merge(sites, on='site_id')
by_site['fill'] = 1 - by_site.short / by_site.firm
by_family.to_csv(OUT / 'q3_exposure_by_family.csv')
by_hub.sort_values('short', ascending=False).to_csv(OUT / 'q3_exposure_by_hub.csv', index=False)
by_site.sort_values(['prio_short', 'short'], ascending=False).to_csv(OUT / 'q3_exposure_by_site.csv', index=False)
hub_fam = c.pivot_table(index='hub_id', columns='family_cd', values='short', aggfunc='sum', fill_value=0)
hub_fam.to_csv(OUT / 'q3_short_by_hub_family.csv')

# ---- supplier dependence graph: supplier -> hub (arriving units), hub -> site (current-rule allocation) ----
G = nx.DiGraph()
for r in arr.groupby(['sup_id', 'hub_id'], as_index=False).qty_effective.sum().itertuples():
    G.add_edge(f'S{r.sup_id}', f'H{r.hub_id}', units=int(r.qty_effective))
cur = cur.merge(items[['item_id']], on='item_id')
cur_sup = cur.merge(hub_item[['hub_id', 'item_id', 'sup_id']], on=['hub_id', 'item_id'], how='left')
site_sup = cur_sup.groupby(['site_id', 'sup_id'], as_index=False).units.sum()
for r in cur.groupby(['hub_id', 'site_id'], as_index=False).units.sum().itertuples():
    G.add_edge(f'H{r.hub_id}', f'X{r.site_id}', units=int(r.units))
reach = nx.descendants(G, f'S{DISRUPTED_SUP}')
sites_reached = sum(1 for n in reach if n.startswith('X'))
hubs_reached = sum(1 for n in reach if n.startswith('H'))
in_units = site_sup.groupby('site_id').units.sum()
k_units = site_sup[site_sup.sup_id == DISRUPTED_SUP].set_index('site_id').units
dep = pd.DataFrame({'inbound_units': in_units, 'kestrel_units': k_units}).fillna(0)
dep['kestrel_share_inbound'] = dep.kestrel_units / dep.inbound_units.where(dep.inbound_units > 0)
fs = c.groupby('site_id').apply(lambda g: g.loc[g.family_cd.isin(['FRAME', 'SENSOR']), 'firm_units'].sum()
                                / g.firm_units.sum(), include_groups=False).rename('kestrel_family_share_firm')
dep = dep.join(fs).join(by_site.set_index('site_id')[['short', 'prio_short', 'short_from_cut']]).reset_index()
dep.to_csv(OUT / 'q3_kestrel_dependence_by_site.csv', index=False)
single_source = src.groupby(['hub_id', 'family_cd']).sup_id.nunique()
hub_cut = arr[arr.sup_id == DISRUPTED_SUP].groupby('hub_id').agg(asn=('qty_ship', 'sum'), eff=('qty_effective', 'sum'))
hub_cut['cut'] = hub_cut.asn - hub_cut.eff
hub_cut['cut_pct'] = hub_cut.cut / hub_cut.asn

out = {'backend': BK, 'graph_backend': f'networkx {nx.__version__}, CPU control for cuGraph',
       'firm_units': int(c.firm_units.sum()), 'short_units': int(c.short.sum()),
       'sites_short': int(short.site_id.nunique()), 'site_items_short': len(short),
       'priority_short_units': int(c.prio_short.sum()),
       'sites_with_priority_short': int(c.loc[c.prio_short > 0, 'site_id'].nunique()),
       'short_by_cause': by_cause.to_dict('records'),
       'by_family': by_family.reset_index().to_dict('records'),
       'top_hubs_by_short': by_hub.sort_values('short', ascending=False).head(10).to_dict('records'),
       'top_sites_by_short': by_site.sort_values('short', ascending=False).head(10).to_dict('records'),
       'kestrel': {'families': ['FRAME', 'SENSOR'], 'single_source_hub_families':
                   int((single_source[single_source.index.get_level_values(1).isin(['FRAME', 'SENSOR'])] == 1).sum()),
                   'hubs_reached': hubs_reached, 'sites_reached': sites_reached,
                   'cut_units_arriving': int(hub_cut.cut.sum()), 'cut_pct_range_by_hub':
                   [round(hub_cut.cut_pct.min(), 4), round(hub_cut.cut_pct.max(), 4)],
                   'median_site_kestrel_share_of_inbound': round(float(dep.kestrel_share_inbound.median()), 4),
                   'short_units_attributable_to_cut': int(c.short_from_cut.sum())}}
write_json('q3_summary.json', out)
print(by_cause); print(by_family); print(by_hub.sort_values('short', ascending=False).head(5)); print(out['kestrel'])
