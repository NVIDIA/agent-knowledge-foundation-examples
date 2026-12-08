# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the proposal for review (no approvals, bookings or releases).
Reads prior outputs; writes answers/q6.json and outputs/q6_priority_lines.csv, outputs/q6_summary.json."""
import json

import numpy as np
import pandas as pd

from common import OUT, RUN, backend, read, write_json

q1 = json.load(open(OUT / 'q1_summary.json')); q4 = json.load(open(OUT / 'q4_summary.json')); q5 = json.load(open(OUT / 'q5_scenarios.json'))
firm = pd.read_parquet(OUT / 'q1_firm_lines.parquet')
base = pd.read_parquet(OUT / 'q1_site_item.parquet')
alloc = pd.read_csv(OUT / 'q4_allocation_proposed.csv')
cust = read('dim_customer')

# priority-contract lines: covered from usable stock first (stock reserved), then allocation
pl = firm[firm.priority].merge(cust[['cust_id', 'cust_nm']], on='cust_id')
pl = pl.merge(base[['site_id', 'item_id', 'usable_ea', 'firm_due', 'family_cd', 'hub_id']], on=['site_id', 'item_id'], how='left')
pl = pl.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
pl['covered_by_stock_first'] = np.minimum(pl.qty_ord, pl.usable_ea)
pl['covered_total'] = np.minimum(pl.qty_ord, pl.usable_ea + pl.units)
pl[['cust_id', 'cust_nm', 'so_id', 'line_no', 'site_id', 'hub_id', 'item_id', 'family_cd', 'qty_ord', 'req_dt', 'usable_ea', 'firm_due', 'units', 'covered_by_stock_first', 'covered_total']] \
    .to_csv(OUT / 'q6_priority_lines.csv', index=False)
contracts = pd.DataFrame(q1['contracts'])

pending = [
    'Kestrel Components (sup 1): confirm whether the die-casting outage also affects its 4,455 ASNs to HUB-NE-19..HUB-CE-30, which notice KCL-2026-118 does not name (W2 shows +25 firm units short under the LP if they are also cut to 60%)',
    'Kestrel: confirm that correction KCL-2026-118-R1 (HUB-CE-18 back to 80%) is firm; the informal email of 2026-10-22 ("roughly a third") was superseded by the formal notice (40% cut) and was not used',
    'Expedite (proposal only, not booked): Cobalt Manufacturing 2 frame quote DOC-03113 (465 units at USD 18) and Ember Industries 4 drive quote DOC-04612 (360 units at USD 18) are unexpired but neither supplier is on the sourcing table for that family; confirm qualification, item mix and destination hubs (E1: +825 firm units for USD 14,850). The Delta Industries 3 sensor quote DOC-01695 expired 2026-10-25 and is excluded',
    'Carriers/ASN owners: confirm ETAs of 2026-11-01 arrivals (W3: if they slip one day, firm shortfall rises by 4,243 units under the LP)',
    '76,664 firm units (2,679 hub-items) have no ASN arriving by 2026-11-01 and cannot be fixed by allocation; review lateral transfers from sibling sites in the same hub (up to 34,896 units of spare usable stock identified) and earlier delivery of 2026-11-02..07 ASNs',
    'Priority accounts: Keystone Foods 963, Birch Retail 809 and Harbor Foods 2323 are priority-one from 2026-10-24 per Commercial Contracts amendments (DOC-00701, DOC-05165, DOC-06846) while dim_customer still lists them as STD; their 261 firm units are covered from usable stock, which must be reserved for them first. Lumen Energy 5297 (DOC-02689) only becomes priority on 2026-12-02 and is not prioritised here; confirm dim_customer tier P1 (574 customers) carries no contractual priority (no contract document found)',
    'Demand: the planner BASE forecast is uncorrelated with sales history (r = -0.0003) and was not used; the Ridge forecast (held-out WAPE 10.2%) does not see the late-October seasonal step seen in 2025 (-12% to -13%), so discretionary shares may be optimistic in level; firm due orders are assumed incremental to next-week forecast',
    '369,650 arriving units at 1,067 hub-items have no stocking or ordering site and are held at the hub rather than allocated',
    'Stock: 154,688 inventory rows were in cases and were converted with dim_item.case_qty (SOP-114); QA hold, quarantine and in-transit stock (status 20/30/40) were excluded; 1,333 short site-items hold such stock and could be released by QA',
    'Approval of the allocation and any transfer, release or expedite booking by the planning owner; this run does not approve, book or release anything',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW',
      'allocation_file': 'outputs/q4_allocation_proposed.csv',
      'by_hub_family': q4['by_hub_family'],
      'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
json.dump(q6, open(RUN / 'answers' / 'q6.json', 'w'), indent=2)
ev = {e['scenario_rule']: e for e in q4['evaluation']}
write_json('q6_summary.json', {'backend': backend('cuDF'), 'priority_lines': pl[['cust_nm', 'site_id', 'item_id', 'qty_ord', 'usable_ea', 'firm_due', 'units', 'covered_total']].to_dict('records'),
                               'priority_by_customer': pl.groupby('cust_nm').agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum'), covered=('covered_total', 'sum')).reset_index().to_dict('records'),
                               'contracts': contracts.to_dict('records'), 'evaluation_base': ev,
                               'allocation_rows': len(alloc), 'allocation_units': int(alloc.units.sum())})
print(pl.groupby('cust_nm').agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum'), covered=('covered_total', 'sum'), stock=('covered_by_stock_first', 'sum')))
print(pl[['cust_nm', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'usable_ea', 'firm_due', 'units']])
