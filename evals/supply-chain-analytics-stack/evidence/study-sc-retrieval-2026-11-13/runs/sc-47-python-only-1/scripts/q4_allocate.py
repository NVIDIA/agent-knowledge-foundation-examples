# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of the units that will actually arrive by 2026-11-01 (formal-notice quantities).

Requirement per site-item = firm due (priority-one contract customers separated) + model forecast for the week of
2026-11-02 (advisory), netted against usable stock. Solved as one LP (alloc_lib, HiGHS = CPU control for cuOpt)."""
import re
import numpy as np
import pandas as pd
from common import OUT, DOCS, AS_OF, NEED_BY, backend, sql, write_json
from alloc_lib import SOLVER, W, solve_proposed, current_rule, metrics

BK = backend('cuDF')

# ---- contract priority from Commercial Contracts amendments (documents outrank dim_customer.tier_cd) ----------
amend = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    if t.startswith('# Amendment: service terms for'):
        m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one account', t)
        amend.append({'doc': f.name, 'effective': m.group(1), 'cust_nm': m.group(2),
                      'date': re.search(r'Date: (\S+)', t).group(1), 'text': t.strip().splitlines()[-1]})
amend = pd.DataFrame(amend).merge(sql("select cust_id, cust_nm, tier_cd as db_tier from dim_customer"), on='cust_nm', how='left')
amend['in_force_by_need_by'] = amend['effective'] <= NEED_BY
p1_cust = amend.loc[amend['in_force_by_need_by'], 'cust_id'].astype(int).tolist()
amend.to_csv(OUT / 'q4_priority_contracts.csv', index=False)

# ---- requirement table --------------------------------------------------------------------------------------
site = sql("select site_id, hub_id from dim_site")
item = sql("select item_id, family_cd from dim_item")
fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')
base4 = sql("select site_id, item_id, sum(qty_fcst) base4 from fcst_weekly group by 1, 2")
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
lines = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
lines['is_p1'] = lines['cust_id'].isin(p1_cust)
p1 = lines[lines['is_p1']].groupby(['site_id', 'item_id'], as_index=False)['qty_ord'].sum().rename(columns={'qty_ord': 'p1'})
fo = lines[~lines['is_p1']].groupby(['site_id', 'item_id'], as_index=False)['qty_ord'].sum().rename(columns={'qty_ord': 'firm'})
req = fc[['site_id', 'item_id', 'fcst_model', 'method']].rename(columns={'fcst_model': 'fcst'})
req = req.merge(base4, how='left').merge(stock, how='left').merge(p1, how='left').merge(fo, how='left')
req = req.rename(columns={'usable_ea': 'stock'}).fillna({'stock': 0, 'p1': 0, 'firm': 0, 'base4': 0})
req['need'] = req['fcst']
req = req.merge(site, on='site_id').merge(item, on='item_id')
assert not req.duplicated(['site_id', 'item_id']).any()
assert int(req['p1'].sum() + req['firm'].sum()) == int(lines['qty_ord'].sum()), 'firm lines outside forecast universe'
req.to_csv(OUT / 'q4_requirements.csv', index=False)

supply = pd.read_csv(OUT / 'q1_supply_hub_item.csv')
r, info = solve_proposed(req, supply, save_arrays=OUT / 'q4_lp_arrays_base.npz')
alloc = r[r['units'] > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
alloc.to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
r.to_csv(OUT / 'q4_allocation_detail.csv', index=False)

# ---- checks -------------------------------------------------------------------------------------------------
chk = alloc.merge(site, on='site_id').groupby(['hub_id', 'item_id'])['units'].sum().reset_index().merge(supply, on=['hub_id', 'item_id'], how='left')
assert (chk['units'] <= chk['arriving']).all(), 'allocation exceeds arrivals'
assert not alloc.duplicated(['site_id', 'item_id']).any()
unalloc = supply.merge(chk[['hub_id', 'item_id', 'units']], how='left').fillna({'units': 0})
unalloc['left'] = unalloc['arriving'] - unalloc['units']

plan = pd.read_csv(OUT / 'q2_current_plan_lines.csv')
cur = current_rule(plan, supply, req)
cmp = [metrics(req, cur, 'current rule (plan v3 shares on actual arrivals)'),
       metrics(req, r.assign(expedite_units=0)[['site_id', 'item_id', 'units', 'expedite_units']], 'proposed LP')]

fam_cmp = []
prop_al = r.assign(expedite_units=0)[['site_id', 'item_id', 'units', 'expedite_units']]
for fam_cd, g in req.groupby('family_cd'):
    for lab, al_ in [('current_rule', cur), ('proposed_lp', prop_al)]:
        mm = metrics(g, al_, lab); mm['family_cd'] = fam_cd; fam_cmp.append(mm)
pd.DataFrame(fam_cmp).to_csv(OUT / 'q4_compare_by_family.csv', index=False)

hf = alloc.merge(site, on='site_id').merge(item, on='item_id').merge(sql("select hub_id, hub_cd from dim_hub"), on='hub_id')
by_hub_family = {h: {f: int(u) for f, u in g.groupby('family_cd')['units'].sum().items()} for h, g in hf.groupby('hub_cd')}
write_json('q4_by_hub_family.json', by_hub_family)

summary = {
    'backend': BK, 'solver': SOLVER, 'weights': W, 'lp': info,
    'priority_contracts': amend.drop(columns=['text']).to_dict('records'), 'p1_customers_applied': p1_cust,
    'p1_firm_lines': lines[lines['is_p1']].to_dict('records'),
    'requirement_totals': {k: int(req[k].sum()) for k in ['stock', 'p1', 'firm', 'need', 'base4']},
    'arriving_units': int(supply['arriving'].sum()), 'allocated_units': int(alloc['units'].sum()),
    'allocated_tier1_3_units': int(r['units_tier1_3'].sum()),
    'arrivals_unallocated_units': int(unalloc['left'].sum()),
    'arrivals_unallocated_hub_items': int((unalloc['left'] > 0).sum()),
    'unallocated_reason': 'hub-item has arrivals but no site carries the item (no forecast/firm row)',
    'comparison_base': cmp,
    'allocation_file': 'outputs/q4_allocation_proposed.csv',
}
write_json('q4_allocation_summary.json', summary)
print(info); print(pd.DataFrame(cmp).T); print(summary['requirement_totals'], summary['allocated_units'], summary['arrivals_unallocated_units'])
print(amend[['cust_id', 'cust_nm', 'db_tier', 'effective', 'in_force_by_need_by']])
