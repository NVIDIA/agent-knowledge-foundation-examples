# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive (revised ASN quantities, eta <= 2026-11-01), base case.
Independent check: a per-hub-item sequential water-fill (no solver) must reproduce the LP's tier totals."""
import json

import numpy as np
import pandas as pd

from alloc_lp import build_needs, evaluate, round_alloc, solve
from common import OUT, backend, sql, write_csv, write_json

sites = sql('select site_id, hub_id from dim_site')
items = sql('select item_id, family_cd from dim_item')
hubs = sql('select hub_id, hub_cd from dim_hub')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
fcst_all = pd.read_csv(OUT / 'q4_forecast.csv')
fcst = fcst_all[fcst_all.history_supported]
sup = pd.read_csv(OUT / 'q1_expected_supply.csv')
plan = pd.read_csv(OUT / 'q2_current_plan_rule_on_revised.csv')

needs = build_needs(stock, firm, fcst, sites).merge(items, on='item_id')
write_csv('q4_needs.csv', needs)
supply = sup[sup.arrives_in_window].groupby(['hub_id', 'item_id', 'family_cd'], as_index=False).qty_rev.sum().rename(columns={'qty_rev': 'S'})
plan_cap = plan.rename(columns={'qty_exec': 'cap4'})[['site_id', 'hub_id', 'item_id', 'cap4']]
# hub-items arriving with no line in today's plan (ASNs not yet planned): tier-4 cap = gross model forecast of the hub's sites
unplanned = supply.merge(plan_cap[['hub_id', 'item_id']].drop_duplicates(), how='left', indicator=True)
unplanned = unplanned[unplanned._merge == 'left_only'][['hub_id', 'item_id']]
extra = fcst_all.merge(sites, on='site_id').merge(unplanned, on=['hub_id', 'item_id'])
extra = extra.assign(cap4=np.ceil(extra.fcst_model))[['site_id', 'hub_id', 'item_id', 'cap4']]
plan_cap = pd.concat([plan_cap, extra], ignore_index=True)
write_csv('q4_tier4_caps.csv', plan_cap)

rows, info = solve(supply, needs, plan_cap, items, save_arrays=OUT / 'q4_lp_arrays_base.npz')
assert rows is not None, info
rows = round_alloc(rows)

# ---- validation
v = rows.groupby('hi').agg(units=('units', 'sum'), S=('S', 'first'))
assert (v.units <= v.S).all() and (rows.units >= 0).all()
# independent water-fill per hub-item: tiers sequential, totals per tier
hi = rows.groupby('hi').agg(S=('S', 'first'), N1=('need1', 'sum'), N2=('need2', 'sum'), N3=('need3', 'sum'), C4=('cap4', 'sum'))
f1 = np.minimum(hi.S, hi.N1); rem = hi.S - f1
f2 = np.minimum(rem, hi.N2); rem -= f2
f3 = np.minimum(rem, hi.N3); rem -= f3
f4 = np.minimum(rem, hi.C4)
check = {'tier1_lp': float(rows.y1.sum()), 'tier1_waterfill': float(f1.sum()),
         'tier2_lp': float(rows.y2.sum()), 'tier2_waterfill': float(f2.sum()),
         'tier3_lp': float(rows.y3.sum()), 'tier3_waterfill': float(f3.sum()),
         'tier4_lp': float(rows.y4.sum()), 'tier4_waterfill': float(f4.sum())}
check['tiers_match_within_1_unit_per_1000_hub_items'] = all(abs(check[f'tier{k}_lp'] - check[f'tier{k}_waterfill']) < 1 + len(hi) / 1000 for k in (1, 2, 3, 4))

alloc = rows[rows.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
alloc.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
(OUT / 'q4_proposed_allocation.csv.meta.json').write_text(json.dumps({'backend': backend(), 'rows': int(len(alloc)),
    'scenario': 'S0 base: revised arrivals (DOC-07593 + DOC-07361), eta <= 2026-11-01, no expedite',
    'status': 'PROPOSED_FOR_REVIEW'}, indent=2))
detail = rows.merge(hubs, on='hub_id')
write_csv('q4_allocation_detail.csv', detail[['site_id', 'hub_id', 'hub_cd', 'item_id', 'family_cd', 'S', 'need1', 'need2', 'need3', 'cap4',
                                              'y1', 'y2', 'y3', 'y4', 'units']])

ev_prop = evaluate(alloc, needs)
cur = plan.rename(columns={'qty_exec': 'units'})[['site_id', 'item_id', 'units']]
ev_cur = evaluate(cur, needs)
held = float(supply.S.sum() - alloc.units.sum())
by_hub_fam = detail.groupby(['hub_cd', 'family_cd']).units.sum().unstack(fill_value=0)
write_csv('q4_by_hub_family.csv', by_hub_fam.reset_index())
write_json('q4_allocation_summary.json', {
    'scenario': 'S0 base', 'lp': info, 'validation': check,
    'arriving_units': float(supply.S.sum()), 'allocated_units': float(alloc.units.sum()), 'held_at_hub_unallocated': held,
    'tier_units': {k: float(rows[f'y{k}'].sum()) for k in (1, 2, 3, 4)},
    'proposed': ev_prop, 'current_rule_on_revised': ev_cur,
    'need_totals': {'need1_priority_net': float(needs.need1.sum()), 'need2_firm_net': float(needs.need2.sum()), 'need3_forecast_net': float(needs.need3.sum())},
    'rows': int(len(alloc)), 'sites': int(alloc.site_id.nunique()),
})
print(info); print(check); print('proposed', ev_prop); print('current', ev_cur); print('held', held)
