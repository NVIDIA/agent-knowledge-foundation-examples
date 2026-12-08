# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, and why? Exposure by site, hub, family; dependence on Kestrel (sup_id 1).
Shortfall = firm due units not covered by usable stock + today's plan scaled to what actually arrives (Q2 realizable)."""
import numpy as np
import pandas as pd
import networkx as nx
from common import *

BK = backend('df'); BKG = backend('graph')
df = rd('q2_site_item_current.csv')
sup = rd('q1_supply_hub_item.csv')
site = read('dim_site'); hub = read('dim_hub'); src = read('sourcing'); item = read('dim_item')
firm = rd('q1_firm_due_lines.csv')

df['short_realizable'] = df.firm_due - df.covered_realizable
df['short_nominal'] = df.firm_due - df.covered_nominal
df['net_need'] = (df.firm_due - df.usable_ea).clip(lower=0)  # firm units stock cannot cover
df = df.merge(sup.rename(columns={'expected_qty': 'hub_supply', 'asn_qty': 'hub_asn'}), on=['hub_id', 'item_id'], how='left').fillna({'hub_supply': 0, 'hub_asn': 0})
df['kestrel'] = df.family_cd.isin(['FRAME', 'SENSOR'])

# hub-item capacity check: could arriving supply cover all net firm need at that hub-item?
hi = df.groupby(['hub_id', 'item_id'], as_index=False).agg(net_need=('net_need', 'sum'), hub_supply=('hub_supply', 'first'), hub_asn=('hub_asn', 'first'))
hi['supply_gap'] = (hi.net_need - hi.hub_supply).clip(lower=0)
hi['supply_gap_uncut'] = (hi.net_need - hi.hub_asn).clip(lower=0)
df = df.merge(hi[['hub_id', 'item_id', 'supply_gap']], on=['hub_id', 'item_id'])

# cause classification for each short site-item
def cause(r):
    if r.short_realizable <= 0: return 'covered'
    if r.hub_supply == 0: return 'no_supply_arriving_at_hub_in_window'
    if r.supply_gap > 0: return 'hub_supply_below_firm_need'
    return 'plan_sends_supply_elsewhere'
df['cause'] = df.apply(cause, axis=1)
short = df[df.short_realizable > 0]
by_cause = short.groupby(['cause', 'kestrel']).agg(site_items=('short_realizable', 'size'), units=('short_realizable', 'sum')).reset_index()

# attribution of the cut: nominal (uncut ASN) vs realizable shortfall
cut_effect = dict(short_nominal=int(df.short_nominal.sum()), short_realizable=int(df.short_realizable.sum()),
                  attributable_to_supplier_cut_under_current_plan=int(df.short_realizable.sum() - df.short_nominal.sum()))

hub_sum = df.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), short=('short_realizable', 'sum'), net_need=('net_need', 'sum'),
                                   kestrel_firm_due=('firm_due', lambda s: s[df.loc[s.index, 'kestrel']].sum()),
                                   plan_alloc=('alloc_realizable', 'sum')).reset_index().merge(hub[['hub_id', 'hub_cd']])
hub_sum['coverage'] = 1 - hub_sum.short / hub_sum.firm_due
hub_fam = df.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), short=('short_realizable', 'sum')).reset_index()
# supply at source grain (hub x item) -> hub x family; never sum the fanned-out site-level column
hub_fam = hub_fam.merge(sup.merge(item[['item_id', 'family_cd']]).groupby(['hub_id', 'family_cd'], as_index=False).agg(asn_qty=('asn_qty', 'sum'), expected_qty=('expected_qty', 'sum')), how='left')
hub_fam['backend'] = BK
site_sum = df.groupby(['site_id', 'hub_id']).agg(firm_due=('firm_due', 'sum'), firm_due_priority=('firm_due_priority', 'sum'), short=('short_realizable', 'sum'),
                                                kestrel_firm_due=('firm_due', lambda s: s[df.loc[s.index, 'kestrel']].sum()),
                                                kestrel_short=('short_realizable', lambda s: s[df.loc[s.index, 'kestrel']].sum())).reset_index()
site_sum['coverage'] = np.where(site_sum.firm_due > 0, 1 - site_sum.short / site_sum.firm_due.replace(0, np.nan), np.nan)
site_sum['kestrel_dependence'] = site_sum.kestrel_firm_due / site_sum.firm_due.replace(0, np.nan)
site_sum = site_sum.merge(site[['site_id', 'site_cd', 'site_nm']])
site_sum.assign(backend=BK).sort_values('short', ascending=False).to_csv(OUT / 'q3_site_exposure.csv', index=False)
hub_fam.to_csv(OUT / 'q3_hub_family_exposure.csv', index=False)
df.assign(backend=BK).to_csv(OUT / 'q3_site_item_exposure.csv', index=False)

# priority-order shortfall (line level: stock+alloc served to priority first)
prio_short = df[df.firm_due_priority > df.prio_covered_realizable]
# graph: supplier -> hub (sourcing) -> site -> customer (firm due orders). Directed, unweighted reachability.
G = nx.DiGraph()
for r in src.itertuples():
    G.add_edge(f'sup:{r.sup_id}', f'hubfam:{r.hub_id}:{r.family_cd}')
fam_of = item.set_index('item_id').family_cd
for r in df[df.firm_due > 0][['site_id', 'hub_id', 'family_cd']].drop_duplicates().itertuples():
    G.add_edge(f'hubfam:{r.hub_id}:{r.family_cd}', f'sitefam:{r.site_id}:{r.family_cd}')
fl = firm.assign(family_cd=firm.item_id.map(fam_of))
for r in fl[['site_id', 'family_cd', 'cust_id']].drop_duplicates().itertuples():
    G.add_edge(f'sitefam:{r.site_id}:{r.family_cd}', f'cust:{r.cust_id}')
reach = nx.descendants(G, 'sup:1')
cust_reached = {int(n.split(':')[1]) for n in reach if n.startswith('cust:')}
sites_reached = {int(n.split(':')[1]) for n in reach if n.startswith('sitefam:')}
prio = rd('q1_customer_priority.csv')
prio_ids = set(prio[prio.priority].cust_id)
cust_with_orders = set(fl.cust_id)
graph = dict(backend=BKG, nodes=G.number_of_nodes(), edges=G.number_of_edges(), directed=True,
             construction='sup->hub:family (sourcing, share 100%) -> site:family (sites with firm due orders) -> customer (firm due lines)',
             kestrel_reachable_sites=len(sites_reached), kestrel_reachable_customers=len(cust_reached),
             customers_with_firm_due=len(cust_with_orders), priority_customers_reachable=len(cust_reached & prio_ids),
             priority_customers_with_firm_due=len(cust_with_orders & prio_ids),
             amended_customers_reachable=sorted(cust_reached & {1151, 3683, 4866}))

res = dict(backend=BK, cut_effect=cut_effect, by_cause=by_cause.to_dict('records'),
           hub_item_supply_gap_units=int(hi.supply_gap.sum()), hub_item_supply_gap_units_if_uncut=int(hi.supply_gap_uncut.sum()),
           hub_items_with_supply_gap=int((hi.supply_gap > 0).sum()),
           kestrel_share_of_firm_due=float(df[df.kestrel].firm_due.sum() / df.firm_due.sum()),
           kestrel_share_of_shortfall=float(df[df.kestrel].short_realizable.sum() / df.short_realizable.sum()),
           family=df.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short_realizable', 'sum')).reset_index().to_dict('records'),
           family_supply_gap=hi.merge(item[['item_id', 'family_cd']]).groupby('family_cd').supply_gap.sum().to_dict(),
           sites_short=int((site_sum.short > 0).sum()), sites_with_firm_due=int((site_sum.firm_due > 0).sum()),
           top_sites=site_sum.sort_values('short', ascending=False).head(15).to_dict('records'),
           hubs=hub_sum.sort_values('short', ascending=False).to_dict('records'),
           priority_short_units=int((prio_short.firm_due_priority - prio_short.prio_covered_realizable).sum()),
           priority_short_site_items=len(prio_short), graph=graph)
dump(res, 'q3_exposure.json')
print(json.dumps({k: v for k, v in res.items() if k not in ('hubs', 'top_sites')}, indent=1, default=str))
print(pd.DataFrame(res['hubs']).head(8).to_string()); print(pd.DataFrame(res['top_sites']).head(8).to_string())

# ---- extra diagnostics for the dominant cause: is supply merely late, and is there idle stock at sister sites? ----
asn = rd('q1_asn_expected.csv')
late = asn[~asn.arrives_in_window].groupby(['hub_id', 'item_id'], as_index=False).agg(late_qty=('qty_expected', 'sum'), first_late_eta=('eta_dt', 'min'))
ns = short[short.cause == 'no_supply_arriving_at_hub_in_window'][['site_id', 'hub_id', 'item_id', 'short_realizable']].merge(late, on=['hub_id', 'item_id'], how='left')
sister = df.groupby(['hub_id', 'item_id'], as_index=False).apply(lambda g: pd.Series({'sister_surplus': (g.usable_ea - g.firm_due).clip(lower=0).sum()}), include_groups=False)
ns = ns.merge(sister, on=['hub_id', 'item_id'], how='left')
res['no_supply_diagnostics'] = dict(
    site_items=len(ns), units=int(ns.short_realizable.sum()),
    with_asn_arriving_after_cutoff=int(ns.late_qty.notna().sum()), units_with_late_asn=int(ns.loc[ns.late_qty.notna(), 'short_realizable'].sum()),
    first_late_eta_distribution=ns.first_late_eta.value_counts().sort_index().to_dict(),
    units_coverable_by_same_hub_sister_surplus_upper_bound=int(np.minimum(ns.short_realizable, ns.sister_surplus).sum()),
    note='sister-site surplus is an upper bound for a lateral transfer option outside the arriving-supply allocation; not proposed as a plan')
ns.assign(backend=BK).to_csv(OUT / 'q3_no_supply_short_lines.csv', index=False)
dump(res, 'q3_exposure.json')
print(res['no_supply_diagnostics'])
