# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for review (no approvals/bookings/releases)."""
import json
import numpy as np
import pandas as pd
from common import OUT, RUN, sql, write_json, write_csv, backend
from alloc_core import load_needs

alloc = pd.read_csv(OUT / 'q4_allocation_proposed.csv')
needs = load_needs()
hub = sql('select hub_id,hub_cd from dim_hub')
n = needs.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0}).merge(hub, on='hub_id')
hf = n.groupby(['hub_cd', 'family_cd']).units.sum().astype(int)
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in hf.groupby(level=0)}
assert sum(sum(v.values()) for v in by_hub_family.values()) == int(alloc.units.sum())

# Priority-customer lines under the proposal (line-level: stock+alloc at site-item shared by due date order, priority first)
lines = pd.read_csv(OUT / 'q1_firm_order_lines.csv')
lines = lines.merge(n[['site_id', 'item_id', 'usable_stock', 'units']], on=['site_id', 'item_id'], how='left').fillna({'usable_stock': 0, 'units': 0})
lines = lines.sort_values(['site_id', 'item_id', 'priority', 'req_dt'], ascending=[True, True, False, True])
lines['cum'] = lines.groupby(['site_id', 'item_id']).qty_ord.cumsum()
lines['filled'] = np.clip(lines.usable_stock + lines.units - (lines.cum - lines.qty_ord), 0, lines.qty_ord)
pr = lines[lines.priority]
prio_cust = pr.groupby(['cust_id', 'cust_nm', 'priority_basis']).agg(lines=('qty_ord', 'size'), due=('qty_ord', 'sum'), filled=('filled', 'sum')).reset_index()
prio_cust['short'] = prio_cust.due - prio_cust.filled
write_csv('q6_priority_customers.csv', prio_cust.sort_values('short', ascending=False))
contract = lines[lines.cust_nm.isin(['Keystone Labs 3910', 'Cobalt Retail 2672', 'Apex Retail 3254', 'Harbor Retail 3322'])][
    ['cust_nm', 'so_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'priority', 'priority_basis', 'usable_stock', 'units', 'filled']]

q4 = json.load(open(OUT / 'q4_allocation.json')); q5 = json.load(open(OUT / 'q5_scenarios.json')); q1 = json.load(open(OUT / 'q1_inputs_summary.json'))
pending = [
    'Kestrel (sup 1): confirm quantities for 12 hubs not listed in KCL-2026-118 (HUB-NE-19..HUB-CE-30; 673,316 units by ASN); allocation uses ASN quantities there, S1 tests a 40% cut.',
    'Kestrel: confirm KCL-2026-118-R1 partial recovery for HUB-CE-18 (368,465 vs 276,344 units under the original notice); S2 tests failure.',
    'Expedite DOC-02556 (Cobalt Supply 2, 344 FRAME @ USD 18, valid to 2026-11-05): needs item list, destination hub, supplier set-up (not in sourcing table) and spend approval (USD 6,192). Not included in the allocation file.',
    'Expedite DOC-05578 (Ember Supply 4, 749 DRIVE @ USD 31, valid to 2026-11-05): same confirmations; spend approval USD 23,219. Not included in the allocation file.',
    'Expedite DOC-00109 (Delta Industries 3, SENSOR) expired 2026-10-25: re-quote needed if wanted; excluded.',
    'Harbor Retail 3322 priority (DOC-06057) is effective 2026-12-02, after the need-by date: treated as standard; Commercial to confirm.',
    'Cobalt Retail 2672 and Apex Retail 3254 amendments are effective but they have no firm (R/STD) lines due by 2026-11-02: nothing to protect this cycle; confirm no missing orders.',
    f"{int(q4['diagnostics']['unallocated_units']):,} arriving units held at hub (no site in hub carries the item, or zero forecast and need): planner decision.",
    f"{q4['proposed_metrics']['firm_short_units']:,} firm units ({q4['proposed_metrics']['priority_short_units']:,} priority) cannot be met from arrivals at the right hub-item: lateral stock transfers / re-sourcing need a separate review.",
    'BASE forecast (fcst_weekly) is advisory and ~14% above the backtested MA13 forecast for wk 2026-11-02: Demand Planning to review before tier-3/4 quantities are released.',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_allocation_proposed.csv', 'by_hub_family': by_hub_family, 'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
json.dump(q6, open(RUN / 'answers' / 'q6.json', 'w'), indent=1)
write_json('q6_recommendation.json', {**q6, 'allocated_units': int(alloc.units.sum()), 'priority_by_customer_summary': {
    'priority_customers_with_due': len(prio_cust), 'priority_due': int(prio_cust.due.sum()), 'priority_filled': float(prio_cust.filled.sum()),
    'customers_fully_filled': int((prio_cust.short == 0).sum())}, 'contract_customers_lines': contract.to_dict('records')})
print(contract.to_string()); print(prio_cust.short.describe(), prio_cust[['due', 'filled']].sum())
