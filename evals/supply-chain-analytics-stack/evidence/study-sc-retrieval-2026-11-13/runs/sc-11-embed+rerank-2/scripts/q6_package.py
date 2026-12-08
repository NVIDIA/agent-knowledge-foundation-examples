# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: validate the proposed allocation file and package answers/q6.json (proposal only, nothing released)."""
import json
import pandas as pd
from common import q, OUT, RUN, save_json, backend

f = OUT / 'q4_proposed_allocation.csv'
a = pd.read_csv(f)
sites = q("select site_id,hub_id from dim_site"); items = q("select item_id,family_cd from dim_item"); hubs = q("select hub_id,hub_cd from dim_hub")
asn = pd.read_csv(OUT / 'q1_supply_asn_revised.csv'); arr = asn[asn.arrives_by_cutoff]
m = a.merge(sites, on='site_id', how='left').merge(items, on='item_id', how='left').merge(hubs, on='hub_id', how='left')
hi = m.groupby(['hub_id', 'item_id']).units.sum().reset_index().merge(arr[['hub_id', 'item_id', 'qty_expected']], on=['hub_id', 'item_id'], how='left')
checks = {'columns': list(a.columns) == ['site_id', 'item_id', 'units'], 'unique_site_item': not a.duplicated(['site_id', 'item_id']).any(),
          'units_positive_integer': bool((a.units > 0).all() and pd.api.types.is_integer_dtype(a.units)),
          'all_sites_known': bool(m.hub_id.notna().all()), 'all_items_known': bool(m.family_cd.notna().all()),
          'every_hub_item_has_arriving_supply': bool(hi.qty_expected.notna().all()),
          'no_hub_item_over_allocated': bool((hi.units <= hi.qty_expected).all()),
          'rows': len(a), 'units': int(a.units.sum()), 'arriving_revised': int(arr.qty_expected.sum())}
assert all(v for k, v in checks.items() if isinstance(v, bool)), checks
bhf = m.pivot_table(index='hub_cd', columns='family_cd', values='units', aggfunc='sum', fill_value=0)
pending = [
    'Kestrel (KCL-2026-118, DOC-07593) to confirm quantities for its 2,027 arriving ASNs at hubs HUB-NE-19..HUB-CE-30 that no formal notice revises (informal email DOC-06360 says ~1/3 short on frames and sensors); the proposal uses ASN quantities there',
    'Kestrel to confirm that the KCL-2026-118-R1 partial recovery (DOC-07361, HUB-CE-18, +90,324 units arriving vs. KCL-2026-118) will ship by 2026-11-01',
    'Inbound/receiving to confirm ETAs on or before 2026-11-01 for the 30,803 arriving ASNs (ASN status is OPEN for all; ASNs are not updated for supplier revisions per SOP-114)',
    'Planning owner to approve replacing the equal-split rule of REL plan v3 (plan_id 2) and to decide whether WIP v4 (plan_id 3, draft) is withdrawn',
    'Commercial Contracts to confirm the priority-one list: Keystone Foods 963 (DOC-00701), Birch Retail 809 (DOC-05165), Harbor Foods 2323 (DOC-06846) effective 2026-10-24; Lumen Energy 5297 (DOC-02689) only from 2026-12-02; dim_customer still shows all four as STD',
    'Commercial/planning to confirm that master-data tier P1 customers (dim_customer.tier_cd) are entitled to precedence over other firm orders (treated as second priority; no contract document found)',
    'Procurement to decide on the frame expedite (DOC-03113, Cobalt, 465 units at USD 18, valid to 2026-11-05) and drive expedite (DOC-04612, Ember, 360 units at USD 18, valid to 2026-11-05): neither supplier is in the sourcing table, and the quotes do not name items or delivery hubs. The sensor quote (DOC-01695, Delta) expired 2026-10-25 and needs re-quoting if wanted',
    'Demand planning to review the forward-cover assumption (3 x week-1 model forecast for 2026-11-09..11-23) and the 5,693 site-items with too little history for a forecast (BASE fcst_weekly rejected: correlation with history about 0)',
    'Site operations: 76,745 firm-due units (2,747 site-items) have no supply arriving at their hub by 2026-11-01; customer service to manage these orders (re-promise, transfers between sites, or later ASNs)',
]
out = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv',
       'by_hub_family': {h: {fam: int(v) for fam, v in r.items()} for h, r in bhf.iterrows()},
       'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(out, indent=2))
save_json('q6_validation.json', {'backend': backend(), 'checks': checks, 'scenario_basis': 'S0_base (formal notices KCL-2026-118 + R1, no expedite)'})
print(checks)
