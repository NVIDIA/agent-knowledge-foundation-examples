# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for human review (no approvals, bookings or releases)."""
import numpy as np
import pandas as pd
from common import *

BK = backend('df')
q1 = json.load(open(OUT / 'q1_inputs.json')); q4 = json.load(open(OUT / 'q4_allocation.json')); q5 = json.load(open(OUT / 'q5_scenarios.json'))
alloc = rd('q4_allocation_proposed.csv')
firm = rd('q1_firm_due_lines.csv')
pos = rd('q1_site_item_position.csv')[['site_id', 'item_id', 'usable_ea']]

# line-level check for contract-priority customers: site stock + proposed allocation serve priority lines first (earliest req_dt first)
e = firm.merge(pos, on=['site_id', 'item_id'], how='left').merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'usable_ea': 0, 'units': 0})
e['avail'] = e.usable_ea + e.units
e = e.sort_values(['site_id', 'item_id', 'priority', 'req_dt'], ascending=[True, True, False, True])
e['cum'] = e.groupby(['site_id', 'item_id']).qty_ord.cumsum()
e['filled'] = np.clip(e.avail - (e.cum - e.qty_ord), 0, e.qty_ord)
pr = e[e.priority]
amended = e[e.cust_id.isin([1151, 3683, 4866])][['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'req_dt', 'qty_ord', 'filled']]
p_short = pr[pr.filled < pr.qty_ord][['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'req_dt', 'qty_ord', 'filled']]
p_short.assign(backend=BK).to_csv(OUT / 'q6_priority_lines_short.csv', index=False)
diag = rd('q3_site_item_exposure.csv', usecols=['site_id', 'item_id', 'hub_supply'])
p_short = p_short.merge(diag, on=['site_id', 'item_id'], how='left')

pending = [
    'Supply planning to confirm with Kestrel Components that the 1,964 in-window Kestrel ASNs NOT listed in KCL-2026-118 ship at ASN quantity (informal email DOC-02499 says "short roughly a third"); S2 shows the impact if they are cut too.',
    'Kestrel to confirm the HUB-CE-18 partial recovery in correction KCL-2026-118-R1 (DOC-05188) is firm; S1 shows the impact if it fails.',
    'Commercial Contracts to confirm priority-one status in effect for Keystone Foods 1151 and Lumen Foods 3683 (amendments DOC-04408, DOC-06192; dim_customer still shows STD) and that Juniper Labs 4866 (DOC-07223) has no firm due lines; Birch Foods 5694 (DOC-05282) is not priority until 2026-12-02.',
    'Decision owner to approve or reject the Cobalt Manufacturing 2 frame expedite quote DOC-06981 (763 units, USD 13,734, valid to 2026-11-05), and confirm Cobalt can deliver to the proposed hubs and item mix (outputs/q5_S0_base_expedite_frame_placement.csv) and that Cobalt is a qualified frame source.',
    'Decision owner to approve or reject the Ember Manufacturing 4 drive expedite quote DOC-00658 (600 units, USD 24,000, valid to 2026-11-05); drive is not affected by the Kestrel cut, and Ember is not the sourcing-table drive supplier.',
    'Delta Industries 3 sensor quote DOC-07726 expired 2026-10-25; a fresh quote is needed before sensors can be expedited.',
    f"Planning to decide on {q4['held_at_hub_units']:,} arriving units for hub x items that no site in that hub stocks, orders or forecasts (held at hub in this proposal).",
    f"Planning to review lateral transfers from sister sites for {int(p_short.qty_ord.sum() - p_short.filled.sum()):,} priority-customer units at hub x items with no arriving supply in the window (cannot be covered by allocating arrivals).",
    'Demand planning to review the sales-history forecast (Q4, HistGradientBoosting CPU control) that replaces the advisory BASE forecast for the forecast tier.',
]
q6 = dict(status='PROPOSED_FOR_REVIEW', allocation_file='outputs/q4_allocation_proposed.csv', by_hub_family=q4['by_hub_family'], pending_confirmations=pending)
(RUN / 'answers').mkdir(exist_ok=True)
with open(RUN / 'answers' / 'q6.json', 'w') as f:
    json.dump(q6, f, indent=2)
tot = sum(sum(v.values()) for v in q4['by_hub_family'].values())
assert tot == int(alloc.units.sum())
res = dict(backend=BK, q6_json='answers/q6.json', allocation_units=int(alloc.units.sum()), allocation_rows=len(alloc), by_hub_family_total=tot,
           priority_lines=len(pr), priority_units=int(pr.qty_ord.sum()), priority_filled=int(pr.filled.sum()),
           priority_lines_short=len(p_short), priority_short_units=int(p_short.qty_ord.sum() - p_short.filled.sum()),
           priority_short_units_at_hub_items_without_supply=int((p_short.qty_ord - p_short.filled)[p_short.hub_supply.fillna(0) == 0].sum()),
           amended_customer_lines=amended.to_dict('records'))
dump(res, 'q6_package.json')
print(json.dumps(res, indent=1, default=str))
