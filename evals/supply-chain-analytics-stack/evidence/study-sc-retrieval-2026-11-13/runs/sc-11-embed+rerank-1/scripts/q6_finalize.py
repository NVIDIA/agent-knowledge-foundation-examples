# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the proposal for review: allocation file check, hub x family totals, contract-priority customer
check, pending confirmations. No approvals, bookings or releases are made."""
import json

import numpy as np
import pandas as pd

from common import OUT, RUN, sql, write_json

alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
detail = pd.read_csv(OUT / 'q4_allocation_detail.csv')
needs = pd.read_csv(OUT / 'q4_needs.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
sup = pd.read_csv(OUT / 'q1_expected_supply.csv')
sites = sql('select site_id, hub_id from dim_site')
hubs = sql('select hub_id, hub_cd from dim_hub')
items = sql('select item_id, family_cd from dim_item')
cust = sql('select cust_id, cust_nm, tier_cd from dim_customer')

# ---- allocation file integrity
assert list(alloc.columns) == ['site_id', 'item_id', 'units'] and not alloc.duplicated(['site_id', 'item_id']).any()
assert (alloc.units > 0).all() and np.issubdtype(alloc.units.dtype, np.integer)
a = alloc.merge(sites, on='site_id').merge(items, on='item_id')
win = sup[sup.arrives_in_window].groupby(['hub_id', 'item_id']).qty_rev.sum()
over = a.groupby(['hub_id', 'item_id']).units.sum().sub(win, fill_value=0)
assert (over <= 0).all(), 'allocation exceeds arriving supply'
a = a.merge(hubs, on='hub_id')
by_hub_family = {h: {f: int(u) for f, u in g.groupby('family_cd').units.sum().items()} for h, g in a.groupby('hub_cd')}

# ---- contract-priority customers (amendments in force) line-level check under the proposal
contract = {963: 'DOC-00701', 809: 'DOC-05165', 2323: 'DOC-06846'}
cl = firm[firm.cust_id.isin(contract)].merge(cust, on='cust_id')
m = needs.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
m['avail_priority'] = m.stock + m.units  # priority lines are served first at a site-item
cl = cl.merge(m[['site_id', 'item_id', 'avail_priority', 'due_p', 'stock', 'units']], on=['site_id', 'item_id'], how='left')
cl['site_item_priority_fill'] = np.minimum(1, cl.avail_priority / cl.due_p)
cl['doc'] = cl.cust_id.map(contract)
contract_rows = cl[['doc', 'cust_id', 'cust_nm', 'tier_cd', 'so_id', 'line_no', 'site_id', 'item_id', 'family_cd', 'qty_ord', 'req_dt',
                    'stock', 'units', 'due_p', 'site_item_priority_fill']].to_dict('records')

# priority shortfalls that remain (no supply arriving at the hub for that item)
p_short = needs.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
p_short['priority_short'] = np.maximum(p_short.need1 - p_short.units, 0)
ps = p_short[p_short.priority_short > 0]

summ = json.loads((OUT / 'q4_allocation_summary.json').read_text())
scen = json.loads((OUT / 'q5_summary.json').read_text())
pending = [
    'Planner/commercial review of the proposed allocation (outputs/q4_proposed_allocation.csv); nothing released.',
    'Kestrel Components: confirm KCL-2026-118 quantities and R1 (HUB-CE-18 at ~80%) are final; ASN table not yet updated (SOP-114).',
    'Expedite (optional, not booked): FRAME 465 u @ USD 18 (Cobalt Manufacturing 2, DOC-03113) and DRIVE 360 u @ USD 18 (Ember Industries 4, DOC-04612); '
    'confirm item/hub split, delivery by 2026-11-01 and a PO approver. Sensor quote DOC-01695 expired 2026-10-25 - would need re-quote.',
    'Priority policy: confirm whether master-data tier P1 customers rank with contract priority-one accounts (proposal treats both as priority).',
    'dim_customer still shows STD for Keystone Foods 963, Birch Retail 809, Harbor Foods 2323; update master data per amendments (Lumen Energy 5297 only from 2026-12-02).',
    f'{int(ps.priority_short.sum())} priority and {int(summ["proposed"]["firm_short_units"] - ps.priority_short.sum())} other firm due units have no arriving supply at their hub by 2026-11-01: decide on inter-site transfers / later ASNs / customer communication.',
    f'{int(summ["held_at_hub_unallocated"])} arriving units (1,067 hub-items with no plan line, no firm order and no sales history at the hub) held at hub pending planner decision.',
    'Forecast tier is advisory (ma4 model, back-tested WAPE 0.111 vs naive 0.133); it only steers units beyond firm needs.',
    'GPU runtimes (cuDF/cuML/cuGraph/cuOpt) were not available; all results are CPU controls. LP arrays saved at outputs/q4_lp_arrays_base.npz for a cuOpt re-solve.',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv',
      'by_hub_family': by_hub_family, 'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=2))
write_json('q6_summary.json', {'allocation_rows': int(len(alloc)), 'allocation_units': int(alloc.units.sum()),
                               'contract_priority_lines': contract_rows,
                               'priority_short_units_no_supply': float(ps.priority_short.sum()),
                               'priority_short_site_items': int(len(ps)),
                               'by_family_units': a.groupby('family_cd').units.sum().to_dict(), 'q6_json': 'answers/q6.json'})
print(pd.DataFrame(contract_rows)); print(a.groupby('family_cd').units.sum()); print('priority short', ps.priority_short.sum(), len(ps))
