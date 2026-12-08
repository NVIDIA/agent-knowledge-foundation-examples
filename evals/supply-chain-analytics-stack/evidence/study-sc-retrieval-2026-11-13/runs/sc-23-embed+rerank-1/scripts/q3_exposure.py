# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: shortfall by site / hub / family under the current plan executed on revised arrivals, root cause, and
dependence on the disrupted supplier (Kestrel, sup_id 1) via a supplier->hub->site sourcing graph (networkx = CPU control for cuGraph)."""
import json
import networkx as nx
import numpy as np
import pandas as pd
from common import q, dump, backend, OUT

m = pd.read_csv(OUT / 'q2_coverage_site_item.csv')
arr = pd.read_csv(OUT / 'arrivals_hub_item.csv')
asn = pd.read_csv(OUT / 'asn_expected.csv')
hub = q('select hub_id, hub_cd from dim_hub')
src = q('select * from sourcing')
firm = pd.read_csv(OUT / 'firm_due_lines.csv')
facts = json.load(open(OUT / 'doc_facts.json'))

d = m[m.firm_due > 0].merge(arr, on=['hub_id', 'item_id'], how='left').fillna({'arr_asn': 0, 'arr_expected': 0})
d['short'] = d.firm_due - d.covered_executed
# hub-item need vs arrival (to separate allocation-rule shortfall from supply shortfall)
hi = d.groupby(['hub_id', 'item_id']).agg(net_need=('net_need', 'sum')).reset_index().merge(arr, on=['hub_id', 'item_id'], how='left').fillna(0)
hi['coverable'] = np.minimum(hi.net_need, hi.arr_expected)
hi['coverable_pre_cut'] = np.minimum(hi.net_need, hi.arr_asn)
d = d.merge(hi[['hub_id', 'item_id', 'coverable', 'coverable_pre_cut']], on=['hub_id', 'item_id'])
def cause(r):
    if r.short <= 0: return 'covered'
    if r.arr_asn == 0: return 'no_supply_in_window'          # no ASN for this hub-item arrives by 2026-11-01
    return 'allocation_rule'                                 # supply arrives at the hub but plan sends it elsewhere/too little
d['cause'] = d.apply(cause, axis=1)
d.to_csv(OUT / 'q3_shortfall_site_item.csv', index=False)

causes = d.groupby('cause').agg(site_items=('short', 'size'), short_units=('short', 'sum')).reset_index()
hi_tot = {'net_need_units': int(hi.net_need.sum()), 'max_coverable_from_arrivals_post_cut': int(hi.coverable.sum()),
          'max_coverable_pre_cut': int(hi.coverable_pre_cut.sum()),
          'units_lost_to_cut_at_hub_item_level': int(hi.coverable_pre_cut.sum() - hi.coverable.sum())}

# ---- supplier -> hub -> site dependency graph (directed, weighted by expected in-window units)
G = nx.DiGraph()
sites = q('select site_id, hub_id from dim_site')
for r in src.itertuples():
    G.add_edge(f'SUP{r.sup_id}', f'HUB{r.hub_id}:{r.family_cd}', share=r.share_pct)
for r in sites.itertuples():
    for fam in src.family_cd.unique():
        if G.has_node(f'HUB{r.hub_id}:{fam}'):
            G.add_edge(f'HUB{r.hub_id}:{fam}', f'SITE{r.site_id}', family=fam)
reach = nx.descendants(G, 'SUP1')
kes_sites = sorted(int(n[4:]) for n in reach if n.startswith('SITE'))
kes_hubfam = sorted(n for n in reach if n.startswith('HUB'))
single_source = all(src[(src.hub_id == int(n[3:].split(':')[0])) & (src.family_cd == n.split(':')[1])].share_pct.max() == 100 for n in kes_hubfam)

# expected supply dependence per site: share of its firm-due units in Kestrel families; per hub: Kestrel share of in-window arrivals
win = asn[asn.arrives_in_window]
hubdep = win.groupby('hub_id').apply(lambda g: pd.Series({'arr_asn': g.qty_ship.sum(), 'arr_expected': g.qty_expected.sum(),
        'kestrel_asn': g.loc[g.sup_id == 1, 'qty_ship'].sum(), 'kestrel_expected': g.loc[g.sup_id == 1, 'qty_expected'].sum()}), include_groups=False).reset_index()
hubdep['kestrel_share_pre_cut'] = hubdep.kestrel_asn / hubdep.arr_asn
hubdep['kestrel_cut_pct'] = 1 - hubdep.kestrel_expected / hubdep.kestrel_asn
hub_ex = d.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), sites_short=('site_id', lambda s: s[d.loc[s.index, 'short'] > 0].nunique())).reset_index()
hub_ex = hub_ex.merge(hubdep, on='hub_id').merge(hub, on='hub_id')
hub_ex['coverage'] = 1 - hub_ex.short / hub_ex.firm_due
hub_ex.to_csv(OUT / 'q3_hub_exposure.csv', index=False)
hf = d.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum')).reset_index().merge(hub, on='hub_id')
hf.to_csv(OUT / 'q3_hub_family_exposure.csv', index=False)
site_ex = d.groupby(['site_id', 'hub_id']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'),
                                               kestrel_family_firm_due=('firm_due', lambda s: s[d.loc[s.index, 'family_cd'].isin(['FRAME', 'SENSOR'])].sum())).reset_index()
site_ex['coverage'] = 1 - site_ex.short / site_ex.firm_due
site_ex['kestrel_family_share_of_firm_due'] = site_ex.kestrel_family_firm_due / site_ex.firm_due
site_ex.sort_values('short', ascending=False).to_csv(OUT / 'q3_site_exposure.csv', index=False)

# priority (contract) customers' firm due lines and their coverage under current plan (line-level FIFO within site-item is unknown; report site-item level)
pri = pd.DataFrame(facts['priority'])
pri['active'] = pri.effective <= '2026-11-02'
pl = firm[firm.cust_id.isin(pri.cust_id)].merge(d[['site_id', 'item_id', 'family_cd', 'firm_due', 'covered_executed', 'short', 'cause']], on=['site_id', 'item_id'], how='left')
pl.to_csv(OUT / 'q3_priority_lines.csv', index=False)
cust = q('select cust_id, cust_nm, tier_cd from dim_customer where cust_id in (%s)' % ','.join(map(str, pri.cust_id)))

out = {'backend': backend() + '; networkx ' + nx.__version__ + ', CPU control for cuGraph',
       'shortfall_basis': 'current REL plan (plan_id 2) executed pro rata on revised arrivals (q2); firm due = R/STD lines with req_dt<=2026-11-02',
       'total_short_units': int(d.short.sum()), 'site_items_short': int((d.short > 0).sum()), 'sites_short': int(d[d.short > 0].site_id.nunique()),
       'by_cause': causes.to_dict('records'), 'hub_item_capacity': hi_tot,
       'by_family': d.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum')).reset_index().to_dict('records'),
       'worst_hubs': hub_ex.sort_values('short', ascending=False).head(8)[['hub_cd', 'firm_due', 'short', 'coverage', 'sites_short', 'kestrel_share_pre_cut', 'kestrel_cut_pct']].to_dict('records'),
       'worst_sites': site_ex.sort_values('short', ascending=False).head(10).to_dict('records'),
       'graph': {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(), 'directed': True,
                 'kestrel_hub_families': len(kes_hubfam), 'kestrel_reachable_sites': len(kes_sites), 'kestrel_single_source_100pct': single_source,
                 'alternate_suppliers_in_sourcing_for_FRAME_SENSOR': sorted(src[src.family_cd.isin(['FRAME', 'SENSOR']) & (src.sup_id != 1)].sup_id.unique().tolist())},
       'kestrel_share_of_in_window_arrivals': float(win[win.sup_id == 1].qty_ship.sum() / win.qty_ship.sum()),
       'hub18_cut_pct_after_correction': float(hubdep.loc[hubdep.hub_id == 18, 'kestrel_cut_pct'].iloc[0]),
       'priority_customers': {'contracts': pri[['cust_id', 'customer', 'effective', 'active', 'doc']].to_dict('records'),
                              'dim_customer_tier (stale vs contracts)': cust.to_dict('records'),
                              'firm_due_lines': pl[['so_id', 'cust_id', 'site_id', 'item_id', 'family_cd', 'qty_ord', 'req_dt', 'firm_due', 'covered_executed', 'short', 'cause']].to_dict('records')}}
dump('q3_summary.json', out)
print(json.dumps({k: v for k, v in out.items() if k not in ('worst_sites',)}, indent=1, default=str))
