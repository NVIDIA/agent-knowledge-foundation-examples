# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the recommendation for review (no approvals, bookings or releases)."""
import json
import pandas as pd
from common import *

q1 = json.loads((OUT / 'q1_summary.json').read_text())
q4 = json.loads((OUT / 'q4_allocation_summary.json').read_text())
q5 = json.loads((OUT / 'q5_summary.json').read_text())
alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
det = pd.read_csv(OUT / 'q4_allocation_detail.csv')
assert list(alloc.columns) == ['site_id', 'item_id', 'units'] and not alloc.duplicated(['site_id', 'item_id']).any()
bhf = det.groupby(['hub_cd', 'family_cd']).alloc.sum()
assert int(bhf.sum()) == int(alloc.units.sum())
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in bhf.groupby(level=0)}
pri = [r for r in q4['priority_site_items']]
pending = [
    'Approve proposed allocation outputs/q4_proposed_allocation.csv (supersedes equal-split REL plan 2 v3 for Kestrel FRAME/SENSOR only); plan release is a human action',
    'Kestrel Components: confirm KCL-2026-118 quantities and that correction R1 (HUB-CE-18 partial recovery, DOC-02619) holds; ETAs <= 2026-11-01 unchanged',
    'Cobalt Retail 2005 (priority-one, DOC-05792): site 1400 item 8 (FRAME, HUB-SE-20) firm 37 vs usable stock 24 and no in-window inbound -> 13 units short; needs expedite or transfer decision',
    'Expedite FRAME quote DOC-01531 (Cobalt Supply 2, 517 units @ USD 40 = USD 20,680, valid to 2026-11-05): confirm partial quantity, delivery hubs and price before any purchase; not booked',
    'SENSOR quote DOC-04007 expired 2026-10-25: request a re-quote if sensor expedite is wanted',
    'Customer master data: dim_customer still shows tier STD for Lumen Energy 4430, Cobalt Energy 5442, Cobalt Retail 2005 (amended to priority-one effective 2026-10-24); Iris Health 5652 priority starts 2026-12-02 (outside horizon)',
    f"{q4['unallocatable_units_no_carrying_site']} in-window Kestrel units at {q4['unallocatable_hub_items']} hub-items have no carrying site: hold at hub pending planner decision",
    'Cross-hub rebalancing toward the 12 hubs whose Kestrel ASNs mostly arrive after 2026-11-01 is not modelled (no lane/transfer data): planner decision',
    'Forecast is modeled (HistGradientBoosting, holdout WAPE ~10%); advisory BASE forecast rejected (uncorrelated with history): demand planning to confirm',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv', 'by_hub_family': by_hub_family,
      'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=1))
write_json({'backend': backend(), 'allocated_units': int(alloc.units.sum()), 'rows': len(alloc), 'q6_json': 'answers/q6.json'}, 'q6_package.json')
print(json.dumps(q6, indent=1)[:3000])
