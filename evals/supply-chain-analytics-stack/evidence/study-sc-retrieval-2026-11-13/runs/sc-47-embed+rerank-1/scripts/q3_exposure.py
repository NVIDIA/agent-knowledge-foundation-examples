# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under the current rule, and why? Exposure by site, hub, family; Kestrel dependence.
networkx is the CPU control for cuGraph (supplier -> hub -> site inbound graph for the receipt window)."""
import networkx as nx
import numpy as np
import pandas as pd

from alloc_lib import K
from common import CSV, OUT, backend, read, write_json


def main():
    site, item, hub, sup = read('dim_site'), read('dim_item'), read('dim_hub'), read('dim_supplier')
    asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
    cov = pd.read_parquet(OUT / 'q2_coverage_current_rule.parquet')
    cur = pd.read_parquet(OUT / 'q2_current_rule_alloc.parquet')
    cov = cov.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
    w = asn[asn.arrives_in_window][['hub_id', 'item_id', 'qty_ship', 'qty_expected', 'sup_id']]
    late = asn[~asn.arrives_in_window][['hub_id', 'item_id', 'eta_dt']].rename(columns={'eta_dt': 'late_eta'})
    cov = cov.merge(w, on=['hub_id', 'item_id'], how='left').merge(late, on=['hub_id', 'item_id'], how='left')
    cov['kestrel_item'] = cov.family_cd.isin(['FRAME', 'SENSOR'])  # sourcing: sup 1 = 100% FRAME, SENSOR at all 30 hubs
    # hub-wide net firm need for the hub-item vs what arrives
    cov['net_firm_need'] = (cov.firm_due - cov.usable_ea).clip(lower=0)
    hub_need = cov.groupby(['hub_id', 'item_id']).net_firm_need.transform('sum')

    def reason(r_has, r_need, r_sup):
        return np.select(
            [~r_has, r_need > r_sup],
            ['no inbound in receipt window (ASN eta after 2026-11-01 or none) - stock only',
             'hub arrivals below hub-wide net firm need (supply shortage)'],
            'arrivals sufficient but current-rule share too small (allocation rule)')
    cov['has_inbound'] = cov.qty_expected.notna()
    cov['reason'] = reason(cov.has_inbound.values, hub_need.values, cov.qty_expected.fillna(0).values)
    cov.loc[cov.short <= 0, 'reason'] = 'covered'
    cov['kestrel_cut_units'] = (cov.qty_ship - cov.qty_expected).where(cov.sup_id == 1).fillna(0)
    cov.to_parquet(OUT / 'q3_exposure_site_item.parquet', index=False)

    rs = cov[cov.short > 0].groupby('reason').agg(site_items=('short', 'size'), short_units=('short', 'sum'),
                                                   priority_short=('short_priority', 'sum')).reset_index()
    late_help = cov[(cov.short > 0) & ~cov.has_inbound & cov.late_eta.notna()]
    by_site = cov.groupby('site_id').agg(hub_id=('hub_id', 'first'), firm_due=('firm_due', 'sum'), covered=('covered', 'sum'),
                                          short=('short', 'sum'), priority_short=('short_priority', 'sum')).reset_index()
    by_site['coverage_pct'] = (100 * by_site.covered / by_site.firm_due).round(2)
    by_site = by_site.merge(site[['site_id', 'site_cd', 'site_nm']], on='site_id').sort_values('short', ascending=False)
    by_site.to_csv(OUT / 'q3_exposure_by_site.csv', index=False)
    by_hub = cov.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), covered=('covered', 'sum'), short=('short', 'sum'),
                                       kestrel_cut_units=('kestrel_cut_units', 'sum')).reset_index().merge(hub, on='hub_id')
    by_hub['coverage_pct'] = (100 * by_hub.covered / by_hub.firm_due).round(2)
    by_fam = cov.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), covered=('covered', 'sum'), short=('short', 'sum'),
                                          priority_short=('short_priority', 'sum')).reset_index()
    by_fam['coverage_pct'] = (100 * by_fam.covered / by_fam.firm_due).round(2)
    by_hub_fam = cov.groupby(['hub_id', 'family_cd'])[['firm_due', 'short']].sum().reset_index()
    by_hub_fam.to_csv(OUT / 'q3_exposure_by_hub_family.csv', index=False)

    # inbound graph for the receipt window (expected quantities): supplier -> hub (weighted), hub -> site
    G = nx.DiGraph()
    e = asn[asn.arrives_in_window].groupby(['sup_id', 'hub_id']).qty_expected.sum().reset_index()
    for r in e.itertuples():
        G.add_edge(f'sup:{r.sup_id}', f'hub:{r.hub_id}', units=int(r.qty_expected))
    for r in site.itertuples():
        G.add_edge(f'hub:{r.hub_id}', f'site:{r.site_id}')
    reach = nx.descendants(G, 'sup:1')
    sites_reached = sum(1 for n in reach if n.startswith('site:'))
    hub_in = pd.DataFrame([(int(v.split(':')[1]), int(u.split(':')[1]), d['units']) for u, v, d in G.edges(data=True)
                           if u.startswith('sup:')], columns=['hub_id', 'sup_id', 'units'])
    dep = hub_in.assign(k=hub_in.sup_id == 1).groupby('hub_id').apply(
        lambda g: pd.Series({'inbound_units': g.units.sum(), 'kestrel_units': g.units[g.k].sum()}), include_groups=False)
    dep['kestrel_share_pct'] = (100 * dep.kestrel_units / dep.inbound_units).round(2)
    orig = asn[asn.arrives_in_window].groupby('hub_id').apply(
        lambda g: 100 * g.qty_ship[g.sup_id == 1].sum() / g.qty_ship.sum(), include_groups=False).round(2)
    dep['kestrel_share_pct_before_cut'] = orig
    dep = dep.reset_index().merge(hub, on='hub_id')
    dep.to_csv(OUT / 'q3_hub_kestrel_dependence.csv', index=False)
    # demand-side dependence (forecast week 2026-11-02, advisory) -- how much of each hub's demand is Kestrel-sourced
    fc = pd.read_csv(CSV / 'fcst_weekly.csv', engine='pyarrow')
    fc = fc[fc.wk_start.astype(str) == '2026-11-02'].merge(site[['site_id', 'hub_id']], on='site_id') \
        .merge(item[['item_id', 'family_cd']], on='item_id')
    fdep = fc.assign(k=fc.family_cd.isin(['FRAME', 'SENSOR'])).groupby('k').qty_fcst.sum()

    out = {'backend': f'{backend()}; graph: networkx {nx.__version__}, CPU control for cuGraph',
           'graph_contract': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
                              'edges_supplier_hub': 'in-window ASN expected units (after notices)',
                              'edges_hub_site': 'dim_site.hub_id', 'sites_reachable_from_kestrel': sites_reached,
                              'hubs_reachable_from_kestrel': sum(1 for n in reach if n.startswith('hub:'))},
           'shortfall_reasons_current_rule': rs.to_dict('records'),
           'stock_only_short_with_late_asn': {'site_items': len(late_help), 'units': int(late_help.short.sum()),
                                              'late_eta_range': [str(late_help.late_eta.min()), str(late_help.late_eta.max())]},
           'by_family': by_fam.to_dict('records'), 'by_hub': by_hub.to_dict('records'),
           'top_sites': by_site.head(15).to_dict('records'),
           'sites_with_short': int((by_site.short > 0).sum()), 'sites_with_firm_due': len(by_site),
           'kestrel_items_short_units': int(cov.loc[cov.kestrel_item, 'short'].sum()),
           'non_kestrel_items_short_units': int(cov.loc[~cov.kestrel_item, 'short'].sum()),
           'hub_kestrel_dependence': dep.to_dict('records'),
           'forecast_wk_2026_11_02_kestrel_share_pct': round(100 * fdep[True] / fdep.sum(), 2),
           'kestrel_cut_units_in_window': int((asn.qty_ship - asn.qty_expected)[asn.arrives_in_window].sum())}
    write_json('q3_exposure.json', out)
    print(rs); print(by_fam); print(by_hub[['hub_cd', 'firm_due', 'short', 'coverage_pct', 'kestrel_cut_units']].to_string())
    print(dep[['hub_cd', 'kestrel_share_pct', 'kestrel_share_pct_before_cut']].to_string())
    print(out['stock_only_short_with_late_asn'], out['graph_contract'], out['forecast_wk_2026_11_02_kestrel_share_pct'])


if __name__ == '__main__':
    main()
