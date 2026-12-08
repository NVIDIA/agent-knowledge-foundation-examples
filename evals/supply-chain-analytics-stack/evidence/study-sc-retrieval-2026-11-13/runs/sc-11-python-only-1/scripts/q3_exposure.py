# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: firm-due shortfall exposure by site, hub and family under today's rule on revised supply; Kestrel dependence.
networkx is the CPU control for cuGraph (supplier -> hub -> site flow graph)."""
import networkx as nx
import numpy as np
import pandas as pd
from common import *

o = pd.read_csv(OUT / 'q2_current_plan_site_item.csv')
sup = pd.read_csv(OUT / 'q1_supply_hub_item.csv')
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
hub = sql('select hub_id, hub_cd from dim_hub'); site = sql('select site_id, site_cd from dim_site')
sourcing = sql('select * from sourcing')

o['net_need'] = (o.firm_due - o.usable_stock).clip(lower=0)
hi_sup = sup.groupby(['hub_id', 'item_id'])[['qty_asn', 'qty_revised']].sum().reset_index()
late = asn[~asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).qty_revised.sum().rename('late_qty').reset_index()
hi_need = o.groupby(['hub_id', 'item_id']).net_need.sum().rename('hub_net_need').reset_index()
o = o.merge(hi_sup, on=['hub_id', 'item_id'], how='left').merge(late, on=['hub_id', 'item_id'], how='left').merge(hi_need, on=['hub_id', 'item_id'], how='left')
o[['qty_asn', 'qty_revised', 'late_qty']] = o[['qty_asn', 'qty_revised', 'late_qty']].fillna(0)

s = o.short_current_rule_revised
cause = np.select(
    [s <= 0, o.qty_revised == 0, o.qty_revised < o.hub_net_need, o.short_plan_paper < s, o.alloc_rel_plan == 0],
    ['none', 'no_supply_at_hub_by_2026-11-01', 'hub_supply_below_hub_net_need', 'kestrel_cut_under_equal_split', 'rule_gives_site_nothing(equal split over plan sites)'],
    'rule_underallocates(equal split ignores need)')
o['short_cause'] = cause
o['no_supply_but_late_asn'] = (o.qty_revised == 0) & (o.late_qty > 0)
o['kestrel_family'] = o.family_cd.isin(['FRAME', 'SENSOR'])
write_csv(o, 'q3_exposure_site_item.csv')

short = o[s > 0]
by_cause = short.groupby('short_cause').agg(site_items=('site_id', 'size'), units_short=('short_current_rule_revised', 'sum')).reset_index()
by_family = o.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short_current_rule_revised', 'sum'), short_paper=('short_plan_paper', 'sum')).reset_index()
by_family['short_pct'] = by_family.short / by_family.firm_due
by_hub = o.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), short=('short_current_rule_revised', 'sum'), short_paper=('short_plan_paper', 'sum')).reset_index().merge(hub)
by_hub['short_pct'] = by_hub.short / by_hub.firm_due
by_hub_family = o.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), short=('short_current_rule_revised', 'sum')).reset_index().merge(hub)
write_csv(by_hub_family, 'q3_exposure_hub_family.csv')

# ---- dependence graph: supplier -> hub (arriving revised units by family) -> site (REL plan units)
G = nx.DiGraph()
asn_arr = asn[asn.arrives_by_cutoff]
for (sid, hid), q in asn_arr.groupby(['sup_id', 'hub_id']).qty_revised.sum().items():
    G.add_edge(f'SUP{sid}', f'HUB{hid}', weight=float(q))
plan_sh = o.groupby(['hub_id', 'site_id']).alloc_rel_plan.sum()
for (hid, sid), q in plan_sh.items():
    if q > 0: G.add_edge(f'HUB{hid}', f'SITE{sid}', weight=float(q))
kestrel_reach = nx.descendants(G, 'SUP1')
# exact share of each site's planned inbound coming from Kestrel (hub-family sourcing is single-source, so family identifies supplier)
site_dep = o.groupby('site_id').apply(lambda d: pd.Series({
    'plan_units': d.alloc_rel_plan.sum(), 'plan_units_kestrel': d.loc[d.kestrel_family, 'alloc_rel_plan'].sum(),
    'firm_due': d.firm_due.sum(), 'firm_due_kestrel': d.loc[d.kestrel_family, 'firm_due'].sum(),
    'short_rev': d.short_current_rule_revised.sum(), 'short_paper': d.short_plan_paper.sum(), 'hub_id': d.hub_id.iloc[0]}), include_groups=False).reset_index()
site_dep['kestrel_share_plan_inbound'] = site_dep.plan_units_kestrel / site_dep.plan_units.replace(0, np.nan)
site_dep['kestrel_share_firm_due'] = site_dep.firm_due_kestrel / site_dep.firm_due.replace(0, np.nan)
site_dep['short_pct'] = site_dep.short_rev / site_dep.firm_due.replace(0, np.nan)
site_dep = site_dep.merge(site, on='site_id')
write_csv(site_dep, 'q3_exposure_site.csv')

single_source = sourcing.groupby(['hub_id', 'family_cd']).sup_id.nunique()
summ = {
    'basis': 'firm due (R/STD, req<=2026-11-02) vs usable stock + REL plan v3 re-split equally on revised supply (q2); CPU control for cuGraph = networkx ' + nx.__version__,
    'firm_due_units': int(o.firm_due.sum()), 'short_units': int(s.clip(lower=0).sum()), 'short_site_items': int((s > 0).sum()), 'sites_short': int((site_dep.short_rev > 0).sum()),
    'short_by_cause': by_cause.to_dict('records'),
    'no_supply_short_with_late_asn_units': int(short.loc[short.no_supply_but_late_asn, 'short_current_rule_revised'].sum()),
    'short_by_family': by_family.to_dict('records'),
    'top_hubs': by_hub.sort_values('short', ascending=False).head(10).to_dict('records'),
    'top_sites': site_dep.sort_values('short_rev', ascending=False).head(15)[['site_id', 'site_cd', 'hub_id', 'firm_due', 'short_rev', 'short_pct', 'kestrel_share_firm_due', 'kestrel_share_plan_inbound']].to_dict('records'),
    'kestrel': {'sourcing_rows': int((sourcing.sup_id == 1).sum()), 'families': sorted(sourcing.loc[sourcing.sup_id == 1, 'family_cd'].unique().tolist()),
                'hub_families_single_sourced': int((single_source == 1).sum()), 'hub_families_total': int(len(single_source)),
                'hubs_reached': len([n for n in kestrel_reach if n.startswith('HUB')]), 'sites_reached': len([n for n in kestrel_reach if n.startswith('SITE')]),
                'arriving_units_asn': int(asn_arr.loc[asn_arr.sup_id == 1, 'qty_ship'].sum()), 'arriving_units_revised': int(asn_arr.loc[asn_arr.sup_id == 1, 'qty_revised'].sum()),
                'share_of_all_arriving_asn': float(asn_arr.loc[asn_arr.sup_id == 1, 'qty_ship'].sum() / asn_arr.qty_ship.sum()),
                'median_site_kestrel_share_plan_inbound': float(site_dep.kestrel_share_plan_inbound.median()),
                'firm_short_attributable_to_cut_units': int((o.short_current_rule_revised - o.short_plan_paper).clip(lower=0).sum()),
                'kestrel_family_firm_short_units': int(o.loc[o.kestrel_family, 'short_current_rule_revised'].sum())},
    'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True, 'weights': 'units', 'isolates': len(list(nx.isolates(G)))},
}
write_json('q3_summary.json', summ)
print(json.dumps(summ, indent=1, default=str))
