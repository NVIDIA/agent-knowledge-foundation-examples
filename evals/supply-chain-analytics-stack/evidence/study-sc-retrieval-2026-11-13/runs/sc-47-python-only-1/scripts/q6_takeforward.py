# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the recommendation package (proposal only) and quantify one lever outside the arrival allocation:
within-hub stock transfers to firm-order shortfalls that no arrival can reach."""
import json
import numpy as np
import pandas as pd
from common import OUT, RUN, backend, sql, write_json
from alloc_lib import metrics

BK = backend('cuDF')
req = pd.read_csv(OUT / 'q4_requirements.csv')
alloc = pd.read_csv(OUT / 'q4_allocation_proposed.csv')
m = req.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
m['avail'] = m['stock'] + m['units']
m['firm_all'] = m['p1'] + m['firm']
m['firm_short'] = (m['firm_all'] - m['avail']).clip(lower=0)
# donors: same hub, same item; give only stock above own firm due + own week-1 forecast (conservative)
m['surplus_strict'] = (m['avail'] - m['firm_all'] - m['fcst']).clip(lower=0)
m['surplus_firm_only'] = (m['avail'] - m['firm_all']).clip(lower=0)
g = m.groupby(['hub_id', 'item_id']).agg(short=('firm_short', 'sum'), sur_strict=('surplus_strict', 'sum'), sur_firm=('surplus_firm_only', 'sum')).reset_index()
g = g[g['short'] > 0]
g['xfer_strict'] = np.minimum(g['short'], g['sur_strict'])
g['xfer_firm_only'] = np.minimum(g['short'], g['sur_firm'])
g.to_csv(OUT / 'q6_transfer_potential.csv', index=False)

p1 = m[m['p1'] > 0][['site_id', 'item_id', 'hub_id', 'family_cd', 'p1', 'firm', 'stock', 'units', 'firm_short']]
p1 = p1.merge(g[['hub_id', 'item_id', 'sur_strict', 'sur_firm']], on=['hub_id', 'item_id'], how='left')
exp4 = pd.read_csv(OUT / 'q5_expedite_placement_S4.csv')
p1 = p1.merge(exp4[['site_id', 'item_id', 'expedite_units']], on=['site_id', 'item_id'], how='left').fillna({'expedite_units': 0})

by_hub_family = json.load(open(OUT / 'q4_by_hub_family.json'))
alloc_total = int(alloc['units'].sum())
assert sum(sum(v.values()) for v in by_hub_family.values()) == alloc_total

pending = [
    'Planning/allocation owner: review and approve or amend the proposed allocation (outputs/q4_allocation_proposed.csv); nothing has been released.',
    'Kestrel Components (KCL-2026-118 + R1): confirm final quantities and ETAs, especially HUB-CE-18 partial recovery (DOC-02853) and ETAs 2026-10-31/11-01 at risk of slipping past the 11-01 cutoff.',
    'Procurement: decide on Cobalt Supply 2 frame quote DOC-07509 (445 u @ USD 24, valid to 2026-11-05) and Ember Manufacturing 4 drive quote DOC-05942 (365 u @ USD 24, valid to 2026-11-05); both suppliers are absent from the sourcing table and ASN history, so qualification and the delivery hub/site must be confirmed before any PO.',
    'Delta Industries 3 sensor quote DOC-01889 expired 2026-10-25: request a re-quote if sensor expedite is wanted; it is excluded from all scenarios.',
    'Commercial/customer service: priority-one orders for Harbor Retail 137 (SO 478, item 888, site 534) and Ember Retail 2445 (SO 8534, item 904, site 1225) cannot be filled from arrivals (no inbound for those hub-items by 11-01); confirm fill via expedited frames or a within-hub stock transfer.',
    'Master data: dim_customer.tier_cd still shows P2/STD for the amended accounts 137, 2445, 1640 and 1313; update after contract review. Harbor Health 1313 becomes priority-one only on 2026-12-02 (not applied).',
    'Network/DC operations: confirm feasibility of within-hub stock transfers for firm shortfalls with no inbound (sized in outputs/q6_transfer_potential.csv).',
    'Demand planning: BASE forecast (fcst_weekly) runs ~20% above the history-based model for 2026-11-02 because it does not reflect the quarter-start drop; confirm which forecast governs the discretionary split.',
    'Logistics: 345,084 arriving units at hub-items with no stocking site have no destination in this proposal; confirm put-away at hub.',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_allocation_proposed.csv',
      'by_hub_family': by_hub_family, 'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
with open(RUN / 'answers' / 'q6.json', 'w') as f:
    json.dump(q6, f, indent=2)

summary = {'backend': BK, 'allocation_units': alloc_total, 'allocation_rows': int(len(alloc)),
           'firm_short_after_proposal': int(m['firm_short'].sum()),
           'transfer_potential_strict': int(g['xfer_strict'].sum()), 'transfer_potential_firm_only': int(g['xfer_firm_only'].sum()),
           'hub_items_with_firm_short': int(len(g)), 'p1_lines': p1.to_dict('records')}
write_json('q6_summary.json', summary)
print({k: v for k, v in summary.items() if k != 'p1_lines'}); print(p1.to_string())
