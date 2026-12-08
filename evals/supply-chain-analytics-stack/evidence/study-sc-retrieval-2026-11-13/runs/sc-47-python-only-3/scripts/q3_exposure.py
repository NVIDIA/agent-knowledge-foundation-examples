# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, and why? Exposure by site, hub and family under the current rule applied to the
revised (formal-notice) supply; decomposition of each short unit into a cause; dependence on the disrupted
supplier via a supplier -> hub -> site -> customer graph (networkx, CPU control for cuGraph)."""
import networkx as nx
import numpy as np
import pandas as pd

from common import DISRUPTED_SUPPLIER, OUT, backend, con, q, write_json

c = con()
site = q('select site_id, site_cd, hub_id from dim_site', c)
hub = q('select hub_id, hub_cd from dim_hub', c)
item = q('select item_id, family_cd from dim_item', c)
sourcing = q('select * from sourcing', c)
stock = pd.read_parquet(OUT / 'q1_usable_stock.parquet')
firm_lines = pd.read_parquet(OUT / 'q1_firm_lines.parquet')
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
cov = pd.read_parquet(OUT / 'q2_coverage_current_rule_revised.parquet')   # current rule, revised supply
carry = q('select distinct site_id, item_id from fcst_weekly', c).assign(carried=1)

arr = asn[asn.by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).agg(rev_ea=('qty_rev', 'sum'), asn_ea=('qty_ship', 'sum'))
late = asn[~asn.by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).agg(late_ea=('qty_rev', 'sum'), first_late_eta=('eta_dt', 'min'))

d = cov[cov.firm_ea > 0].merge(carry, how='left', on=['site_id', 'item_id']).merge(arr, how='left', on=['hub_id', 'item_id']).merge(late, how='left', on=['hub_id', 'item_id'])
d[['carried', 'rev_ea', 'asn_ea', 'late_ea']] = d[['carried', 'rev_ea', 'asn_ea', 'late_ea']].fillna(0)
d['net_need'] = np.maximum(0, d.firm_ea - d.usable_ea)
hub_need = d[d.carried == 1].groupby(['hub_id', 'item_id']).net_need.sum().rename('hub_net_need').reset_index()
d = d.merge(hub_need, how='left', on=['hub_id', 'item_id']).fillna({'hub_net_need': 0})


def cause(r):
    if r.short <= 0:
        return 'covered'
    if r.rev_ea == 0:
        return 'no supply arriving by 2026-11-01 at hub' + (' (next ASN later)' if r.late_ea > 0 else ' (no ASN)')
    if r.carried == 0:
        return 'supply arrives but site not in plan (no forecast row)'
    if r.rev_ea >= r.hub_net_need:
        return 'allocation rule: hub has enough, equal split misplaces it'
    return 'hub supply below hub net firm need'


d['cause'] = d.apply(cause, axis=1)
d['kestrel'] = d.family_cd.isin(['FRAME', 'SENSOR'])
by_cause = d.groupby(['cause', 'kestrel']).agg(site_items=('short', lambda s: int((s > 0).sum())), short_ea=('short', 'sum')).reset_index()

# counterfactual: same rule, original ASN quantities -> how much of the shortfall is the Kestrel cut itself
cf = pd.read_parquet(OUT / 'q2_current_rule_revised_alloc.parquet')
cut_effect = dict(note='difference between current rule on original ASN qty and on revised qty (see q2_current_plan.json)')

by_site = d.groupby(['site_id', 'hub_id']).agg(firm=('firm_ea', 'sum'), short=('short', 'sum'),
                                                kestrel_firm=('firm_ea', lambda s: s[d.loc[s.index, 'kestrel']].sum()),
                                                kestrel_short=('short', lambda s: s[d.loc[s.index, 'kestrel']].sum())).reset_index()
by_site['fill'] = 1 - by_site.short / by_site.firm
by_site['kestrel_share_of_firm'] = by_site.kestrel_firm / by_site.firm
by_site = by_site.merge(site[['site_id', 'site_cd']]).merge(hub).sort_values('short', ascending=False)
by_site.to_csv(OUT / 'q3_exposure_by_site.csv', index=False)
by_hub = d.groupby('hub_id').agg(firm=('firm_ea', 'sum'), short=('short', 'sum')).assign(fill=lambda x: 1 - x.short / x.firm).reset_index().merge(hub)
by_hub_fam = d.pivot_table(index='hub_id', columns='family_cd', values='short', aggfunc='sum', fill_value=0)
by_hub_fam.to_csv(OUT / 'q3_short_by_hub_family.csv')
by_fam = d.groupby('family_cd').agg(firm=('firm_ea', 'sum'), short=('short', 'sum')).assign(fill=lambda x: 1 - x.short / x.firm)
d.to_parquet(OUT / 'q3_site_item_exposure.parquet', index=False)

# ---------------- dependency graph (CPU control for cuGraph) ----------------
G = nx.DiGraph()
for r in asn[asn.by_cutoff].groupby(['sup_id', 'hub_id']).qty_rev.sum().reset_index().itertuples():
    G.add_edge(f'S{r.sup_id}', f'H{r.hub_id}', weight=float(r.qty_rev))
for r in site.itertuples():
    G.add_edge(f'H{r.hub_id}', f'X{r.site_id}')
fl = firm_lines.groupby(['site_id', 'cust_id']).qty_ord.sum().reset_index()
for r in fl.itertuples():
    G.add_edge(f'X{r.site_id}', f'C{r.cust_id}', weight=float(r.qty_ord))
reach = nx.descendants(G, f'S{DISRUPTED_SUPPLIER}')
graph = dict(directed=True, nodes=G.number_of_nodes(), edges=G.number_of_edges(), seed=f'S{DISRUPTED_SUPPLIER}',
             reachable_hubs=sum(n.startswith('H') for n in reach), reachable_sites=sum(n.startswith('X') for n in reach),
             reachable_customers_with_firm_due=sum(n.startswith('C') for n in reach),
             note='Structural reachability on a time-collapsed graph (ASN by-cutoff edges, site->hub master data, firm due orders). '
                  'Reachability is exposure, not shortage; item-level dependence below uses family sourcing.')
# item-level dependence: customers whose firm due lines include Kestrel families
fl2 = firm_lines.merge(item, on='item_id')
fl2['kestrel'] = fl2.family_cd.isin(sourcing[sourcing.sup_id == DISRUPTED_SUPPLIER].family_cd.unique())
cust_dep = fl2.groupby('cust_id').apply(lambda x: x.loc[x.kestrel, 'qty_ord'].sum() / x.qty_ord.sum(), include_groups=False)
graph['customers_with_any_kestrel_firm_line'] = int((cust_dep > 0).sum())
graph['customers_total_with_firm_due'] = int(len(cust_dep))
graph['kestrel_share_of_firm_due_ea'] = round(float(fl2.loc[fl2.kestrel, 'qty_ord'].sum() / fl2.qty_ord.sum()), 4)
graph['kestrel_sourcing_share_pct_by_family'] = sourcing[sourcing.sup_id == DISRUPTED_SUPPLIER].groupby('family_cd').share_pct.mean().to_dict()
graph['kestrel_share_of_arriving_supply_ea'] = round(float(asn[asn.by_cutoff & (asn.sup_id == 1)].qty_rev.sum() / asn[asn.by_cutoff].qty_rev.sum()), 4)

# priority customers
prio = d.merge(firm_lines[firm_lines.contract_priority].groupby(['site_id', 'item_id']).qty_ord.sum().rename('prio_ea').reset_index())
res = dict(backend=backend(graph=f'networkx {nx.__version__}, CPU control for cuGraph'),
           scope='firm due (R/STD, req_dt<=2026-11-02) vs usable stock + current equal-split rule on revised supply',
           totals=dict(firm=int(d.firm_ea.sum()), short=int(d.short.sum()), sites_short=int((by_site.short > 0).sum()),
                       sites_with_firm=len(by_site)),
           by_cause=by_cause.to_dict('records'), by_family=by_fam.reset_index().to_dict('records'),
           by_hub=by_hub.to_dict('records'), top_sites=by_site.head(15).to_dict('records'), graph=graph,
           priority_customer_site_items=prio[['site_id', 'item_id', 'family_cd', 'firm_ea', 'prio_ea', 'usable_ea', 'alloc_landed', 'short', 'cause']].to_dict('records'))
write_json('q3_exposure.json', res)
print(by_cause.to_string()); print(by_fam); print(by_hub.sort_values('short').tail(5)); print(graph)
print(pd.DataFrame(res['priority_customer_site_items']))
