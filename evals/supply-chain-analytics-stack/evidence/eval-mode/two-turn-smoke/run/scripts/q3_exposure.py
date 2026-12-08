# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, and why? Exposure by site/hub/family and dependence on the disrupted supplier.

Graph part: networkx DiGraph supplier -> hub-family -> hub-item -> site-item -> customer (CPU control for cuGraph).
"""
import networkx as nx
import pandas as pd

from common import (DISRUPTED_SUPPLIER, OUT, arriving_by_hub_item, arriving_supply, backend, coverage_table,
                    current_plan, current_rule_alloc, firm_due, load, order_lines, stock_by_status, write_csv,
                    write_json)

site = load('dim_site')
item = load('dim_item')
src = load('sourcing')
sales = load('sales_hist_wk')
_, plan = current_plan()

# ------------------------------------------------------------------ graph: who depends on Kestrel?
G = nx.DiGraph()
for r in src.itertuples():
    G.add_edge(('sup', r.sup_id), ('hubfam', r.hub_id, r.family_cd), share=r.share_pct)
for r in item.itertuples():
    for h in site.hub_id.unique():
        G.add_edge(('hubfam', h, r.family_cd), ('hubitem', h, r.item_id))
si = pd.concat([sales[['site_id', 'item_id']], plan[['site_id', 'item_id']],
                firm_due()[['site_id', 'item_id']]]).drop_duplicates().merge(site[['site_id', 'hub_id']])
for r in si.itertuples():
    G.add_edge(('hubitem', r.hub_id, r.item_id), ('siteitem', r.site_id, r.item_id))
o = order_lines()
for r in o[o.firm].itertuples():
    G.add_edge(('siteitem', r.site_id, r.item_id), ('cust', r.cust_id))
reach = nx.descendants(G, ('sup', DISRUPTED_SUPPLIER))
k_siteitems = {(n[1], n[2]) for n in reach if n[0] == 'siteitem'}
k_customers = sorted(n[1] for n in reach if n[0] == 'cust')
graph_receipt = {'backend': backend('cuGraph'), 'directed': True, 'nodes': G.number_of_nodes(),
                 'edges': G.number_of_edges(), 'seed': f'sup {DISRUPTED_SUPPLIER} (Kestrel Components Ltd)',
                 'algorithm': 'descendants (BFS reachability)',
                 'reachable_site_items': len(k_siteitems), 'reachable_customers_with_firm_orders': len(k_customers),
                 'isolates': nx.number_of_isolates(G)}

# ------------------------------------------------------------------ per site-item exposure table
st = stock_by_status()[['site_id', 'item_id', 'usable', 'in_transit']]
fd = firm_due()
run4 = (sales[sales.wk_start >= '2026-09-28'].groupby(['site_id', 'item_id']).qty_sold.mean()
        .rename('run_rate_4wk').reset_index())
arr = arriving_by_hub_item('base')
arr_o = arriving_by_hub_item('original').rename(columns={'arriving': 'arriving_original'})
real, held = current_rule_alloc(arr)
paper = plan.rename(columns={'qty_alloc': 'units_plan_written'})[['site_id', 'item_id', 'units_plan_written']]

t = si[['site_id', 'item_id', 'hub_id']].merge(item[['item_id', 'family_cd']], on='item_id')
for d in [st, fd, run4, real.rename(columns={'units': 'units_current_rule'}), paper]:
    t = t.merge(d, on=['site_id', 'item_id'], how='left')
t = t.merge(arr, on=['hub_id', 'item_id'], how='left').merge(arr_o, on=['hub_id', 'item_id'], how='left')
t = t.fillna(0)
t['kestrel_dependent'] = [(s, i) in k_siteitems for s, i in zip(t.site_id, t.item_id)]
cov = coverage_table(real)[['site_id', 'item_id', 'firm_short', 'prio_short']]
t = t.merge(cov, on=['site_id', 'item_id'], how='left').fillna({'firm_short': 0, 'prio_short': 0})
t['units_lost_to_cut'] = t.units_plan_written - t.units_current_rule
t.loc[t.units_plan_written == 0, 'units_lost_to_cut'] = 0
# 1-week run-rate exposure: units available after firm orders vs one week of recent sales (observed proxy)
t['after_firm'] = (t.usable + t.units_current_rule - t.firm_due).clip(lower=0)
t['runrate_gap_1wk'] = (t.run_rate_4wk - t.after_firm).clip(lower=0)


# Why is a firm line short? (hub-level supply vs net need)
def cause(r, hub_need):
    if r.firm_short <= 0:
        return ''
    if r.arriving == 0:
        return 'no supply arriving at hub by 2026-11-01'
    if hub_need[(r.hub_id, r.item_id)] > r.arriving:
        return 'hub supply below hub net firm need'
    return 'supply arrives but current plan sends it to other sites / not here'


t['net_firm_need'] = (t.firm_due - t.usable).clip(lower=0)
hub_need = t.groupby(['hub_id', 'item_id']).net_firm_need.sum().to_dict()
t['short_cause'] = [cause(r, hub_need) for r in t.itertuples()]
# Supply arriving at the hub after the cutoff for short lines
late = arriving_supply('base')
late = late[~late.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(late_units=('qty_plan', 'sum'),
                                                                         late_eta=('eta_dt', 'min')).reset_index()
t = t.merge(late, on=['hub_id', 'item_id'], how='left')
write_csv(t.sort_values(['hub_id', 'site_id', 'item_id']), 'q3_exposure_site_item.csv')


def agg(keys):
    g = t.groupby(keys).agg(firm_due=('firm_due', 'sum'), firm_short=('firm_short', 'sum'),
                            prio_short=('prio_short', 'sum'), run_rate_4wk=('run_rate_4wk', 'sum'),
                            runrate_gap_1wk=('runrate_gap_1wk', 'sum'), units_lost_to_cut=('units_lost_to_cut', 'sum'),
                            kestrel_run_rate=('run_rate_4wk', lambda s: s[t.loc[s.index, 'kestrel_dependent']].sum()),
                            kestrel_firm_due=('firm_due', lambda s: s[t.loc[s.index, 'kestrel_dependent']].sum()))
    g['kestrel_share_of_run_rate_pct'] = (100 * g.kestrel_run_rate / g.run_rate_4wk).round(1)
    g['firm_coverage_pct'] = (100 * (1 - g.firm_short / g.firm_due.where(g.firm_due > 0))).round(1)
    return g.round(1).reset_index()


by_site = agg(['site_id']).merge(site[['site_id', 'site_nm', 'hub_id']])
by_hub = agg(['hub_id'])
by_fam = agg(['family_cd'])
by_hub_fam = agg(['hub_id', 'family_cd'])
for d, n in [(by_site, 'q3_by_site.csv'), (by_hub, 'q3_by_hub.csv'), (by_fam, 'q3_by_family.csv'),
             (by_hub_fam, 'q3_by_hub_family.csv')]:
    write_csv(d, n)

# Could the firm shortfall be closed by moving usable stock between sites of the same hub? (option only:
# transfer lead time and cost are not in the data -> pending confirmation). Donor surplus = usable - own firm due.
t['donor_surplus'] = (t.usable - t.firm_due).clip(lower=0)
reb = []
for r in t[t.firm_short > 0].itertuples():
    d = t[(t.hub_id == r.hub_id) & (t.item_id == r.item_id) & (t.site_id != r.site_id) & (t.donor_surplus > 0)]
    reb.append({'site_id': r.site_id, 'item_id': r.item_id, 'hub_id': r.hub_id, 'firm_short': r.firm_short,
                'prio_short': r.prio_short, 'donor_surplus_same_hub': float(d.donor_surplus.sum()),
                'donors': d[['site_id', 'donor_surplus']].to_dict(orient='records')})
reb = pd.DataFrame(reb)
reb['closable_by_transfer'] = reb[['firm_short', 'donor_surplus_same_hub']].min(axis=1)
write_csv(reb, 'q3_rebalance_option.csv')

short_lines = t[t.firm_short > 0][['site_id', 'hub_id', 'item_id', 'family_cd', 'firm_due', 'prio_units', 'usable',
                                   'units_current_rule', 'firm_short', 'prio_short', 'arriving', 'late_units',
                                   'late_eta', 'kestrel_dependent', 'short_cause']]
cust_k = o[o.firm_due & o.cust_id.isin(k_customers)]
cust_k = cust_k[[(s, i) in k_siteitems for s, i in zip(cust_k.site_id, cust_k.item_id)]]
out = {
    'backend': backend(), 'graph': graph_receipt,
    'firm_short_lines': short_lines.to_dict(orient='records'),
    'firm_short_by_cause': short_lines.groupby('short_cause').firm_short.sum().astype(int).to_dict(),
    'rebalance_option': {'firm_short_units': int(reb.firm_short.sum()),
                         'closable_by_intra_hub_transfer': int(reb.closable_by_transfer.sum()),
                         'priority_short_units': int(reb.prio_short.sum()),
                         'priority_closable': int(reb[reb.prio_short > 0][['prio_short', 'donor_surplus_same_hub']]
                                                  .min(axis=1).sum()),
                         'lines': reb.to_dict(orient='records')},
    'kestrel_dependent_firm_due_units': int(t.loc[t.kestrel_dependent, 'firm_due'].sum()),
    'kestrel_dependent_firm_due_lines_customers': int(cust_k.cust_id.nunique()),
    'kestrel_dependent_firm_short_units': int(t.loc[t.kestrel_dependent, 'firm_short'].sum()),
    'priority_customer_firm_due_on_kestrel_items': cust_k[cust_k.contract_priority][
        ['so_id', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt']].to_dict(orient='records'),
    'units_lost_to_cut_by_hub_family': by_hub_fam[by_hub_fam.units_lost_to_cut > 0][
        ['hub_id', 'family_cd', 'units_lost_to_cut']].to_dict(orient='records'),
    'by_hub': by_hub.to_dict(orient='records'),
    'by_family': by_fam.to_dict(orient='records'),
}
write_json(OUT / 'q3_summary.json', out)
pd.set_option('display.width', 250)
print(by_site.to_string()); print(by_hub.to_string()); print(by_fam.to_string())
print(short_lines.to_string())
print(out['firm_short_by_cause'], graph_receipt)
