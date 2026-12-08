# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal (q6.json), check allocation file, and size a cross-hub option for structural shortfall (proposal only)."""
import numpy as np
import pandas as pd
from common import *

alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
det = pd.read_csv(OUT / 'q4_allocation_detail.csv')
hf = pd.read_csv(OUT / 'q4_allocation_hub_family.csv')
q4 = json.loads((OUT / 'q4_allocation_summary.json').read_text())
firm = pd.read_csv(OUT / 'q1_firm_lines.csv')

# validation of the allocation file
assert list(alloc.columns) == ['site_id', 'item_id', 'units']
assert not alloc.duplicated(['site_id', 'item_id']).any() and (alloc.units > 0).all()
assert int(alloc.units.sum()) == q4['allocated_units'] == int(hf.units.sum())

by_hub_family = {}
for r in hf[hf.units > 0].sort_values(['hub_cd', 'family_cd']).itertuples():
    by_hub_family.setdefault(r.hub_cd, {})[r.family_cd] = int(r.units)

# contract-priority customers: line-level check
det['avail'] = det.usable_stock + det.units
cp = firm[firm.contract_priority].merge(det[['site_id', 'item_id', 'avail', 'usable_stock', 'units', 'firm_due']], on=['site_id', 'item_id'], how='left')

# cross-hub option sizing: structural firm shortfall (no arrivals at own hub) vs same item's arrivals elsewhere beyond that hub's firm + wk1 forecast need
det['short'] = (det.firm_due - det.avail).clip(lower=0)
need_hi = det.groupby(['hub_id', 'item_id']).agg(short=('short', 'sum'), units=('units', 'sum'), t3=('t3_forecast_wk1', 'sum'),
                                                   a12=('a_t1_priority_firm', 'sum'), a2=('a_t2_other_firm', 'sum'), a3=('a_t3_forecast_wk1', 'sum'), lo=('a_t4_leftover', 'sum')).reset_index()
surplus_item = need_hi.groupby('item_id').lo.sum()     # units beyond week-1 net need, anywhere
short_item = need_hi.groupby('item_id').short.sum()
x = pd.concat([short_item, surplus_item], axis=1).fillna(0)
transfer_coverable = float(np.minimum(x.short, x.lo).sum())

pending = [
    'Kestrel Components (sup 1): written confirmation that KCL-2026-118-R1 (DOC-07361) 80% quantities for HUB-CE-18 will ship by 2026-11-01; S1 shows impact if it reverts to 60%.',
    'Kestrel: confirm ASNs at hubs 19-30 (2,027 ASNs arriving by 2026-11-01, not in KCL-2026-118) ship at full ASN quantity; informal email DOC-06360 (j.ortiz, 2026-10-22) says ~1/3 short on frames and sensors generally (scenario S2/S3).',
    'Demand planning: accept history-based week-1 forecast (Ridge, WAPE 10.5% backtest) in place of advisory BASE forecast (uncorrelated with history, +21% level) for allocation of non-firm units.',
    'Commercial: confirm priority set = dim_customer tier P1 plus amendments in force (Keystone Foods 963 DOC-00701, Birch Retail 809 DOC-05165, Harbor Foods 2323 DOC-06846); Lumen Energy 5297 (DOC-02689) not effective until 2026-12-02; update dim_customer tier_cd (still STD for all four).',
    'Expedite (not booked): Cobalt Manufacturing 2 frame quote DOC-03113 (465 u @ USD 18, valid to 2026-11-05) and Ember Industries 4 drive quote DOC-04612 (360 u @ USD 18, valid to 2026-11-05) need buyer approval, delivery-hub confirmation (18 hub-items in outputs/q5_expedite_placement.csv) and supplier qualification (neither is in the sourcing table for that family). Delta Industries 3 sensor quote DOC-01695 expired 2026-10-25 - re-quote required if wanted.',
    f"Network planning: {q4['stranded_units']:,} arriving units at {q4['stranded_supply_hub_items_no_site']:,} hub-items have no site carrying the item; held at hub, not allocated - decide redeploy/hold.",
    f"Network planning: ~{transfer_coverable:,.0f} of the structural firm shortfall (items with no arrivals at the site's hub) could be met by cross-hub transfer of the same item's arrivals beyond week-1 need elsewhere; needs transfer lead-time/cost check and approval.",
    'Planning: replace REL plan v3 (plan_id 2, built on pre-notice ASN quantities) only after review; WIP plan v4 (plan_id 3) is a draft and was not used.',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv', 'by_hub_family': by_hub_family, 'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=2))
summ = {'allocation_rows': int(len(alloc)), 'allocation_units': int(alloc.units.sum()), 'hubs': len(by_hub_family),
        'contract_priority_lines': cp[['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'usable_stock', 'units', 'firm_due', 'avail']].to_dict('records'),
        'transfer_coverable_firm_short_units': transfer_coverable, 'structural_firm_short_units': float(x.short.sum())}
write_json('q6_summary.json', summ)
print(json.dumps(summ, indent=1, default=str))
