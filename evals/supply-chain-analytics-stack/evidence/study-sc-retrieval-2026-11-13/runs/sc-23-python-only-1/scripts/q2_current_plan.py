# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current allocation plan (highest REL version) and projected firm due-order coverage."""
import json
import pandas as pd
from common import sql, OUT, backend, write_json
from alloc_lib import current_plan, site_needs, evaluate, metrics, round_shares

plans, pid = current_plan()
site = sql('select site_id, hub_id from dim_site'); item = sql('select item_id, family_cd from dim_item')
hub = sql('select hub_id, hub_cd from dim_hub')
al = sql('select site_id, item_id, qty_alloc from alloc_line where plan_id = ?', (pid,)).merge(site, on='site_id')
assert not al.duplicated(['site_id', 'item_id']).any()
asn = pd.read_parquet(OUT / 'q1_asn_expected.parquet')
arr = asn[asn.arrives_by_cutoff]
stock = pd.read_parquet(OUT / 'q1_usable_stock_site_item.parquet')
firm = pd.read_parquet(OUT / 'q1_firm_due_lines.parquet')

# plan vs ASN (what the plan was built on) and vs expected arrivals
hi = al.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum().merge(
    asn[['hub_id', 'item_id', 'qty_ship', 'qty_expected', 'eta_dt', 'sup_nm', 'family_cd', 'arrives_by_cutoff']], on=['hub_id', 'item_id'], how='outer', indicator=True)
plan_vs = dict(plan_hub_items=int((hi._merge != 'right_only').sum()),
               plan_hub_items_without_asn=int((hi._merge == 'left_only').sum()),
               plan_equals_asn_qty=int((hi.qty_alloc == hi.qty_ship).sum()),
               plan_hub_items_eta_after_cutoff=int(((hi._merge == 'both') & ~hi.arrives_by_cutoff.fillna(False).astype(bool)).sum()),
               arriving_hub_items_not_in_plan=int(((hi._merge == 'right_only') & hi.arrives_by_cutoff.fillna(False).astype(bool)).sum()),
               arriving_units_not_in_plan=int(hi.loc[(hi._merge == 'right_only') & hi.arrives_by_cutoff.fillna(False).astype(bool), 'qty_expected'].sum()),
               plan_units=int(al.qty_alloc.sum()),
               plan_units_exceeding_expected=int((hi.qty_alloc - hi.qty_expected).clip(lower=0).sum()))
other_versions = sql('select plan_id, sum(qty_alloc) units from alloc_line group by 1').merge(plans, on='plan_id')

# A) plan on paper; B) current rules executed on what arrives: plan shares scaled to expected arrivals
paper = al.rename(columns={'qty_alloc': 'units'})[['site_id', 'item_id', 'units']]
x = al.merge(arr[['hub_id', 'item_id', 'qty_expected']], on=['hub_id', 'item_id'], how='left').fillna({'qty_expected': 0})
x['cap'] = x[['qty_expected']].join(x.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum').rename('p')).min(axis=1)
x = round_shares(x, ['hub_id', 'item_id'], 'qty_alloc', 'cap')
scaled = x[['site_id', 'item_id', 'alloc']].rename(columns={'alloc': 'units'})
scaled.to_parquet(OUT / 'q2_current_rules_on_arrivals.parquet', index=False)

needs = site_needs(stock, firm)  # firm only (no forecast) for Q2 coverage
res = {}
for nm, a in [('plan_on_paper_asn_quantities', paper), ('current_rules_on_expected_arrivals', scaled)]:
    ev = evaluate(a, needs, site, item)
    res[nm] = metrics(ev)
    if nm.startswith('current'):
        ev.to_parquet(OUT / 'q2_firm_coverage_site_item.parquet', index=False)
        fam = ev.groupby('family_cd').agg(firm_due=('firm_prio', 'sum'), firm_other=('firm_other', 'sum'), short_p=('short_prio', 'sum'), short_o=('short_firm', 'sum')).reset_index()
        fam['firm_due'] += fam.pop('firm_other'); fam['short'] = fam.pop('short_p') + fam.pop('short_o')
        fam['coverage_pct'] = (100 * (1 - fam.short / fam.firm_due)).round(2)
stock_only = metrics(evaluate(paper.iloc[0:0], needs, site, item))
# split of firm net need: can arriving supply reach it?
nn = needs.merge(site, on='site_id')
nn['net'] = nn.need_prio + nn.need_firm
nn = nn.merge(arr[['hub_id', 'item_id']].assign(arr=True), on=['hub_id', 'item_id'], how='left')
nn['arr'] = nn['arr'].notna()
reach = dict(firm_net_need_after_stock=int(nn.net.sum()), site_items=int((nn.net > 0).sum()),
             with_arriving_hub_supply_units=int(nn.loc[nn.arr, 'net'].sum()), with_arriving_hub_supply_site_items=int(((nn.net > 0) & nn.arr).sum()),
             no_arriving_supply_units=int(nn.loc[~nn.arr, 'net'].sum()), no_arriving_supply_site_items=int(((nn.net > 0) & ~nn.arr).sum()))
by_site_plan = scaled.merge(site, on='site_id').merge(item, on='item_id').merge(hub, on='hub_id')
by_hub_family = by_site_plan.pivot_table(index='hub_cd', columns='family_cd', values='units', aggfunc='sum', fill_value=0)
by_hub_family.to_csv(OUT / 'q2_current_rules_by_hub_family.csv')
paper.merge(site, on='site_id').merge(item, on='item_id').merge(hub, on='hub_id').pivot_table(
    index='hub_cd', columns='family_cd', values='units', aggfunc='sum', fill_value=0).to_csv(OUT / 'q2_plan_paper_by_hub_family.csv')
out = dict(backend=backend('cuDF'), current_plan_id=pid, plans=plans.to_dict('records'), plan_units_by_version=other_versions.to_dict('records'),
           plan_vs_asn=plan_vs, coverage=res, stock_only=stock_only, firm_need_reach=reach, family_coverage_current_rules=fam.to_dict('records'),
           note='Coverage = firm due units (R/STD, req<=2026-11-02) met by usable stock + allocation at the same site-item; stock netted to contract-priority lines first. No forecast demand in Q2.')
write_json('q2_summary.json', out)
print(json.dumps(out, indent=1, default=str))
