# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short and why. Exposure of firm due orders and forecast week demand (wk 2026-10-26, from
q4_forecast) by site, hub and family, under the current equal-split rule applied to (a) original ASN quantities and
(b) the revised (binding) quantities. Supplier dependence via a supplier->hub->site graph (networkx = CPU control
for cuGraph / nx-cugraph)."""
import json
import numpy as np, pandas as pd, networkx as nx
from common import *

sites = sql('select site_id, hub_id from dim_site'); hubs = sql('select hub_id, hub_cd from dim_hub')
items = sql('select item_id, family_cd from dim_item'); src = sql('select * from sourcing'); sup = sql('select * from dim_supplier')
fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
asn = pd.read_csv(OUT / 'q1_expected_supply_asn.csv')
win = asn[asn.arrives_in_window & (asn.sup_id == KESTREL)][['hub_id', 'item_id', 'qty_ship', 'qty_expected']]

fd = firm.groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum')).reset_index()
fp = firm[firm.priority_contract].groupby(['site_id', 'item_id']).agg(firm_priority=('qty_ord', 'sum')).reset_index()
base = fc[['site_id', 'item_id', 'fcst_wk_2026_10_26', 'fcst_wk_2026_11_02', 'fcst_p80_wk_2026_10_26', 'history_supports_model']]
si = base.merge(fd, on=['site_id', 'item_id'], how='outer').merge(fp, on=['site_id', 'item_id'], how='left')
si = si.merge(items, on='item_id')
si = si[si.family_cd.isin(['FRAME', 'SENSOR'])]
si = si.merge(stock, on=['site_id', 'item_id'], how='left').merge(sites, on='site_id').merge(hubs, on='hub_id')
si = si.fillna({'firm_due': 0, 'firm_priority': 0, 'usable_ea': 0, 'fcst_wk_2026_10_26': 0, 'fcst_wk_2026_11_02': 0, 'fcst_p80_wk_2026_10_26': 0})
si['carried'] = si.history_supports_model.notna()
si['week_demand'] = np.maximum(si.firm_due, si.fcst_wk_2026_10_26)  # firm orders are part of the week's demand
si = si.merge(win, on=['hub_id', 'item_id'], how='left').fillna({'qty_ship': 0, 'qty_expected': 0})
si['has_inbound'] = si.qty_ship > 0


def equal_split(df, qcol, out):
    """current rule (REL plan v3): equal integer split among carrying sites of the hub-item, remainder to lowest site_ids"""
    df = df.sort_values(['hub_id', 'item_id', 'site_id']).copy()
    elig = df.carried & (df[qcol] > 0)
    g = df[elig].groupby(['hub_id', 'item_id'])
    n = g.site_id.transform('size'); k = g.cumcount()
    q = df.loc[elig, qcol]
    df[out] = 0
    df.loc[elig, out] = (q // n + (k < q % n)).astype(int)
    return df


si = equal_split(si, 'qty_ship', 'alloc_original')
si = equal_split(si, 'qty_expected', 'alloc_revised')
for k in ('original', 'revised'):
    avail = si.usable_ea + si[f'alloc_{k}']
    si[f'firm_cov_{k}'] = np.minimum(si.firm_due, avail)
    si[f'dem_cov_{k}'] = np.minimum(si.week_demand, avail)
si['firm_cov_stock'] = np.minimum(si.firm_due, si.usable_ea)
si['dem_cov_stock'] = np.minimum(si.week_demand, si.usable_ea)
save(si, 'q3_site_item_exposure.csv')


def roll(df, keys):
    g = df.groupby(keys).agg(site_items=('item_id', 'size'), firm_due=('firm_due', 'sum'), week_demand=('week_demand', 'sum'),
                             usable=('usable_ea', 'sum'), inbound_original=('alloc_original', 'sum'), inbound_revised=('alloc_revised', 'sum'),
                             firm_cov_original=('firm_cov_original', 'sum'), firm_cov_revised=('firm_cov_revised', 'sum'),
                             dem_cov_original=('dem_cov_original', 'sum'), dem_cov_revised=('dem_cov_revised', 'sum')).reset_index()
    g['firm_short_revised'] = g.firm_due - g.firm_cov_revised
    g['demand_short_original'] = g.week_demand - g.dem_cov_original
    g['demand_short_revised'] = g.week_demand - g.dem_cov_revised
    g['demand_fill_revised'] = (g.dem_cov_revised / g.week_demand).round(4)
    g['shortfall_added_by_cut'] = g.demand_short_revised - g.demand_short_original
    return g


by_hf = roll(si, ['hub_cd', 'family_cd']); save(by_hf, 'q3_exposure_by_hub_family.csv')
by_hub = roll(si, ['hub_cd']); save(by_hub, 'q3_exposure_by_hub.csv')
by_site = roll(si, ['site_id', 'hub_cd']); save(by_site, 'q3_exposure_by_site.csv')
by_fam = roll(si, ['family_cd'])

# graph: supplier -> hub (edge per family, weight share) -> site ; Kestrel dependence share of each site's Kestrel-family demand
G = nx.DiGraph()
for r in src.itertuples():
    G.add_edge(f'sup:{r.sup_id}', f'hub:{r.hub_id}:{r.family_cd}', share=r.share_pct / 100)
for r in sites.itertuples():
    for fam in ('FRAME', 'SENSOR'):
        G.add_edge(f'hub:{r.hub_id}:{fam}', f'site:{r.site_id}', family=fam)
reach = nx.descendants(G, f'sup:{KESTREL}')
kes_sites = {n for n in reach if n.startswith('site:')}
fam_sources = src.groupby(['hub_id', 'family_cd']).sup_id.nunique()
dep = {'kestrel_families_hubs': sorted(src[src.sup_id == KESTREL].family_cd.unique().tolist()),
       'kestrel_share_pct_all_rows_100': bool((src[src.sup_id == KESTREL].share_pct == 100).all()),
       'single_sourced_hub_families_for_kestrel': int((fam_sources.loc[src[src.sup_id == KESTREL].set_index(['hub_id', 'family_cd']).index] == 1).sum()),
       'sites_reachable_from_kestrel': len(kes_sites), 'graph_nodes': G.number_of_nodes(), 'graph_edges': G.number_of_edges(),
       'kestrel_supplier_name': sup.loc[sup.sup_id == KESTREL, 'sup_nm'].iloc[0],
       'all_items_week_demand_kestrel_share': None}

worst = by_site.sort_values('demand_short_revised', ascending=False).head(25)
firm_short_sites = by_site[by_site.firm_short_revised > 0]
# why: decompose firm shortfall into no-inbound (structural) vs inbound-but-short
fs = si[si.firm_cov_revised < si.firm_due]
why = {'firm_short_site_items': len(fs), 'firm_short_units': float((fs.firm_due - fs.firm_cov_revised).sum()),
       'of_which_no_inbound_in_window': float((fs[~fs.has_inbound].firm_due - fs[~fs.has_inbound].firm_cov_revised).sum()),
       'of_which_inbound_but_split_too_thin': float((fs[fs.has_inbound].firm_due - fs[fs.has_inbound].firm_cov_revised).sum()),
       'firm_short_units_original_supply': float((si.firm_due - si.firm_cov_original).sum())}
out = {'backend': f'{backend()}; networkx {nx.__version__}, CPU control for cuGraph',
       'demand_definition': 'week demand = max(firm due orders, model forecast for week 2026-10-26); stock = usable status-10 EA',
       'by_family': by_fam.to_dict('records'), 'by_hub_top10_shortfall': by_hub.sort_values('demand_short_revised', ascending=False).head(10).to_dict('records'),
       'unaffected_hubs': by_hub[by_hub.shortfall_added_by_cut == 0].hub_cd.tolist(),
       'sites_with_demand_short_revised': int((by_site.demand_short_revised > 0.5).sum()), 'sites_total': len(by_site),
       'sites_with_firm_short_revised': len(firm_short_sites), 'firm_shortfall_why': why,
       'worst_sites': worst.to_dict('records'), 'dependence': dep}
write_json(out, 'q3_summary.json')
print(json.dumps({k: v for k, v in out.items() if k != 'worst_sites'}, indent=1, default=str)[:7000])
print(worst[['site_id', 'hub_cd', 'week_demand', 'usable', 'inbound_revised', 'demand_short_revised', 'demand_fill_revised', 'firm_short_revised']].head(10))
