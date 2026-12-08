# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short, and why? Exposure by site/hub/family; dependence on the disrupted supplier (Kestrel).
Graph part uses networkx as a CPU control for cuGraph (supplier -> hub -> site flow network)."""
import networkx as nx
from common import *

site = q('select site_id, site_cd, hub_id from dim_site')
hub = q('select hub_id, hub_cd from dim_hub')
item = q('select item_id, family_cd from dim_item')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_site_item.csv')
asn = pd.read_csv(OUT / 'q1_asn_expected.csv')
cur = pd.read_csv(OUT / 'q2_current_rule_actual_supply_alloc.csv').rename(columns={'units': 'alloc_current_rule'})
plan = q('select site_id, item_id, qty_alloc as alloc_plan_written from alloc_line where plan_id = 2')
# descriptive run-rate (observed, last 4 complete weeks) -- not a forecast
rr = q("select site_id, item_id, avg(qty_sold) as runrate_wk from sales_hist_wk where wk_start >= '2026-09-28' group by 1, 2")

d = rr.merge(site, on='site_id').merge(item, on='item_id')
for t in (stock, firm.drop(columns='priority_due'), firm[['site_id', 'item_id', 'priority_due']], cur.drop(columns='hub_id'), plan):
    d = d.merge(t, on=['site_id', 'item_id'], how='left')
d = d.fillna({'usable_ea': 0, 'firm_due': 0, 'priority_due': 0, 'alloc_current_rule': 0, 'alloc_plan_written': 0})
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(arr_orig=('qty_ship', 'sum'), arr_exp=('qty_expected', 'sum')).reset_index()
late = asn[~asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(late_qty=('qty_expected', 'sum'), first_late_eta=('eta_dt', 'min')).reset_index()
d = d.merge(arr, on=['hub_id', 'item_id'], how='left').merge(late, on=['hub_id', 'item_id'], how='left').fillna({'arr_orig': 0, 'arr_exp': 0, 'late_qty': 0})
d['kestrel_family'] = d.family_cd.isin(['FRAME', 'SENSOR'])

# firm due exposure (facts: stock, firm orders, arrivals; allocation = current rule on actual supply)
d['firm_short_stock_only'] = (d.firm_due - d.usable_ea).clip(lower=0)
d['firm_short_current'] = (d.firm_due - d.usable_ea - d.alloc_current_rule).clip(lower=0)
d['firm_short_plan_written'] = (d.firm_due - d.usable_ea - d.alloc_plan_written).clip(lower=0)
# run-rate exposure: projected position at need-by = stock + receipts - one week at observed run-rate (descriptive)
d['position_current'] = d.usable_ea + d.alloc_current_rule - d.runrate_wk
d['position_plan_written'] = d.usable_ea + d.alloc_plan_written - d.runrate_wk
d['rr_gap_current'] = (-d.position_current).clip(lower=0)
d['rr_gap_plan_written'] = (-d.position_plan_written).clip(lower=0)
d['units_lost_to_cut'] = d.alloc_plan_written - d.alloc_current_rule

def reason(r):
    if r.firm_short_current <= 0:
        return 'covered'
    if r.arr_orig == 0:
        return 'no receipt for this hub-item by 2026-11-01' + (' (next ASN ' + str(r.first_late_eta) + ')' if r.late_qty > 0 else '')
    if r.kestrel_family and r.firm_short_plan_written < r.firm_short_current:
        return 'Kestrel cut reduced equal-split share'
    return 'equal-split share smaller than net firm need'

sh = d[d.firm_short_current > 0].copy()
sh['reason'] = sh.apply(reason, axis=1)
sh['reason_group'] = sh.reason.str.replace(r' \(next ASN.*', '', regex=True)
reasons = sh.groupby('reason_group').agg(site_items=('site_id', 'size'), short_units=('firm_short_current', 'sum')).reset_index()

by_site = d.groupby(['site_id', 'site_cd', 'hub_id']).agg(
    firm_due=('firm_due', 'sum'), firm_short_current=('firm_short_current', 'sum'), firm_short_plan_written=('firm_short_plan_written', 'sum'),
    runrate_wk=('runrate_wk', 'sum'), rr_gap_current=('rr_gap_current', 'sum'), units_lost_to_cut=('units_lost_to_cut', 'sum'),
    priority_due=('priority_due', 'sum')).reset_index()
kd = d.groupby('site_id').apply(lambda x: x.loc[x.kestrel_family, 'runrate_wk'].sum() / x.runrate_wk.sum(), include_groups=False).rename('kestrel_share_of_runrate')
by_site = by_site.merge(kd.reset_index(), on='site_id').merge(hub, on='hub_id')
by_site['firm_fill_pct_current'] = (100 * (1 - by_site.firm_short_current / by_site.firm_due.where(by_site.firm_due > 0))).round(1)
by_site = by_site.sort_values(['firm_short_current', 'rr_gap_current'], ascending=False)
by_site.to_csv(OUT / 'q3_exposure_by_site.csv', index=False)

agg = dict(firm_due=('firm_due', 'sum'), firm_short_current=('firm_short_current', 'sum'), firm_short_plan_written=('firm_short_plan_written', 'sum'),
           runrate_wk=('runrate_wk', 'sum'), stock=('usable_ea', 'sum'), receipts_current=('alloc_current_rule', 'sum'),
           receipts_plan_written=('alloc_plan_written', 'sum'), rr_gap_current=('rr_gap_current', 'sum'), rr_gap_plan_written=('rr_gap_plan_written', 'sum'))
by_hub_fam = d.groupby(['hub_id', 'family_cd']).agg(**agg).reset_index().merge(hub, on='hub_id')
by_hub_fam.to_csv(OUT / 'q3_exposure_by_hub_family.csv', index=False)
by_fam = d.groupby('family_cd').agg(**agg).reset_index()
by_fam['weeks_cover_current'] = ((by_fam.stock + by_fam.receipts_current) / by_fam.runrate_wk).round(3)
by_fam['weeks_cover_plan_written'] = ((by_fam.stock + by_fam.receipts_plan_written) / by_fam.runrate_wk).round(3)
by_fam.to_csv(OUT / 'q3_exposure_by_family.csv', index=False)
by_hub = d.groupby('hub_id').agg(**agg).reset_index().merge(hub, on='hub_id')
sh.to_csv(OUT / 'q3_firm_short_site_items.csv', index=False)

# --- supplier -> hub -> site network (networkx, CPU control for cuGraph)
G = nx.DiGraph()
sup_hub = asn[asn.arrives_by_cutoff].groupby(['sup_id', 'hub_id']).qty_expected.sum().reset_index()
for r in sup_hub.itertuples():
    G.add_edge(f'SUP{r.sup_id}', f'HUB{r.hub_id}', units=int(r.qty_expected))
for r in site.itertuples():
    G.add_edge(f'HUB{r.hub_id}', f'SITE{r.site_id}')
reach = nx.descendants(G, 'SUP1')
sites_reached = sum(1 for n in reach if n.startswith('SITE'))
hub_in = {h: sum(G[u][h]['units'] for u in G.predecessors(h)) for h in G if h.startswith('HUB')}
hub_k = {h: (G['SUP1'][h]['units'] / hub_in[h]) if G.has_edge('SUP1', h) else 0 for h in hub_in}
hub_dep = pd.DataFrame({'hub_id': [int(h[3:]) for h in hub_k], 'kestrel_share_of_arrivals': list(hub_k.values())}).merge(hub, on='hub_id')
by_hub = by_hub.merge(hub_dep, on=['hub_id', 'hub_cd'])
by_hub.to_csv(OUT / 'q3_exposure_by_hub.csv', index=False)
k_orig = asn[asn.arrives_by_cutoff & (asn.sup_id == 1)].groupby('hub_id').agg(o=('qty_ship', 'sum'), e=('qty_expected', 'sum'))
k_orig['cut_pct'] = (100 * (1 - k_orig.e / k_orig.o)).round(1)

res = {
    'backend': backend() + '; networkx ' + nx.__version__ + ', CPU control for cuGraph',
    'definitions': {'firm_short': 'max(0, firm due by 2026-11-02 - usable stock - allocated receipts)',
                    'runrate_wk': 'observed mean weekly sales 2026-09-28..2026-10-19 (descriptive, not a forecast)',
                    'current': 'current equal-split rule applied to revised (actual) arrivals', 'plan_written': 'REL plan v3 as written'},
    'firm_short_totals': {'stock_only': int(d.firm_short_stock_only.sum()), 'current_rule_actual': int(d.firm_short_current.sum()),
                          'plan_written': int(d.firm_short_plan_written.sum())},
    'firm_short_reasons': reasons.to_dict('records'),
    'sites_with_firm_short': int((by_site.firm_short_current > 0).sum()),
    'top_sites_firm_short': by_site.head(15)[['site_id', 'site_cd', 'hub_cd', 'firm_due', 'firm_short_current', 'firm_fill_pct_current', 'kestrel_share_of_runrate']].to_dict('records'),
    'by_family': by_fam.to_dict('records'),
    'hubs_by_firm_short': by_hub.sort_values('firm_short_current', ascending=False).head(10)[['hub_cd', 'firm_due', 'firm_short_current', 'rr_gap_current', 'kestrel_share_of_arrivals']].to_dict('records'),
    'kestrel_network': {'hubs_supplied': int(sum(1 for n in G.successors('SUP1'))), 'sites_reached': sites_reached,
                        'cut_pct_by_hub_range': [float(k_orig.cut_pct.min()), float(k_orig.cut_pct.max())],
                        'cut_pct_by_hub': k_orig.cut_pct.to_dict(),
                        'kestrel_share_of_arrivals_range': [round(min(hub_k.values()), 3), round(max(hub_k.values()), 3)]},
    'priority_customers': d[d.priority_due > 0][['site_id', 'item_id', 'family_cd', 'priority_due', 'firm_due', 'usable_ea', 'alloc_current_rule', 'arr_exp', 'firm_short_current']].to_dict('records'),
}
write_json('q3_summary.json', res)
print(json.dumps(res, indent=1, default=str)[:7000])
