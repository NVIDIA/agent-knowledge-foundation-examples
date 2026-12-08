# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the recommendation for human review (no approvals, bookings or releases)."""
import json

import pandas as pd

from common import OUT, RUN, backend, save_json

BK = backend('cuDF')
q1 = json.load(open(OUT / 'q1_summary.json'))
q4 = json.load(open(OUT / 'q4_allocation_summary.json'))
q5 = json.load(open(OUT / 'q5_summary.json'))
alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
held = pd.read_csv(OUT / 'q4_units_held_at_hub.csv')
assert list(alloc.columns) == ['site_id', 'item_id', 'units'] and (alloc.units > 0).all()
assert int(alloc.units.sum()) == q4['allocated']
assert sum(sum(f.values()) for f in q4['by_hub_family'].values()) == q4['allocated']

exp = q5['expedite']['S0 base']['any_hub']
pending = [
    'Kestrel Components: confirm KCL-2026-118 (DOC-02102) quantities for HUB-NE-01..HUB-CE-18 and R1 (DOC-02619) for '
    'HUB-CE-18; ASN table still shows pre-cut quantities (SOP-114: formal notices govern).',
    'Kestrel Components: confirm the 666,166 units on Kestrel ASNs to HUB-NE-19..HUB-CE-30 arriving by 2026-11-01 are '
    'unaffected (not in the notice; the 2026-10-22 e-mail DOC-03750 said frames and sensors short "roughly a third" '
    'without hub scope). Scenario S2 covers a 50% cut.',
    'Commercial Contracts: priority-one status of Lumen Energy 4430, Cobalt Energy 5442, Cobalt Retail 2005 '
    '(DOC-02910, DOC-05638, DOC-05792, effective 2026-10-24) applied although dim_customer.tier_cd still says STD; '
    'Iris Health 5652 (DOC-06113) not applied because it takes effect 2026-12-02; update the customer master.',
    f"Expedite (needs approval, not booked): FRAME {exp['units_by_family'].get('FRAME', 0)} units from Cobalt Supply 2 "
    f"(DOC-01531, USD 40) and DRIVE {exp['units_by_family'].get('DRIVE', 0)} units from Ember Manufacturing 4 "
    f"(DOC-02167, USD 24), USD {exp['total_cost_usd']:,} total; confirm the suppliers can deliver to the hubs chosen "
    'by the model before 2026-11-01, and that the quote holds (valid until 2026-11-05).',
    'Delta Industries 3 sensor quote (DOC-04007) expired 2026-10-25: request a new quote if sensor expedite is wanted.',
    f"Past-due firm lines (req_dt before 2026-10-26, {q1['firm_due']['past_due_units']:,} units) treated as still open: "
    'confirm with order management.',
    f"{q4['held_at_hub']:,} arriving units held at hub (no firm order, no sales in recent history and no plan site): "
    'confirm hold or push.',
    'Demand planning: forecast assumes the 13-week level reset recurs on 2026-10-26 (7 consecutive resets in '
    'history); the BASE forecast (fcst_weekly) ignores it and is about 20% above the backtested model.',
    'Logistics: hub-to-site transfer assumed to land by the 2026-11-02 need-by date; lateral site-to-site transfers '
    'for the 2,637 short site-items with no supply arriving at their hub were not modelled.',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv',
      'by_hub_family': q4['by_hub_family'], 'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
with open(RUN / 'answers' / 'q6.json', 'w') as f:
    json.dump(q6, f, indent=1)
save_json('q6_package_check.json', {'backend': BK, 'allocation_rows': int(len(alloc)), 'allocated': int(alloc.units.sum()),
                                     'held_at_hub': int(held.held.sum()), 'hubs': len(q4['by_hub_family'])})
print(len(alloc), alloc.units.sum(), len(q4['by_hub_family']))
