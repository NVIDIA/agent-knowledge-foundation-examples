# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for review (no approvals/bookings/releases). Base file = confirmed arrivals only;
alternate file = if valid frame+drive expedite quotes are approved."""
import json, pandas as pd
from common import OUT, RUN, q, write_json, backend

hub = q('select hub_id, hub_cd from dim_hub')
base = pd.read_csv(OUT / 'q4_allocation_detail.csv')
exp = pd.read_csv(OUT / 'q5_S0_expedite_allocation_detail.csv')
for df, name in [(base, 'q6_allocation.csv'), (exp, 'q6_allocation_if_expedite_approved.csv')]:
    f = df[df.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
    assert not f.duplicated(['site_id', 'item_id']).any() and (f.units > 0).all()
    f.to_csv(OUT / name, index=False)
hf = base.merge(hub, on='hub_id').groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {fam: int(v) for fam, v in g.droplevel(0).items()} for h, g in hf.groupby(level=0)}
p1 = pd.read_csv(OUT / 'q1_firm_lines.csv').query('contract_p1')
cov = base[['site_id', 'item_id', 'usable_ea', 'firm_contract_p1', 'y_t1c', 't1c']]
p1 = p1.merge(cov, on=['site_id', 'item_id'], how='left').merge(exp[['site_id', 'item_id', 'y_t1c']].rename(columns={'y_t1c': 'y_t1c_with_expedite'}), on=['site_id', 'item_id'], how='left')
p1['short_base'] = p1.t1c - p1.y_t1c
p1['short_with_expedite'] = p1.t1c - p1.y_t1c_with_expedite
p1[['so_id', 'line_no', 'cust_nm', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'usable_ea', 'y_t1c', 'short_base', 'short_with_expedite']].to_csv(OUT / 'q6_contract_priority_lines.csv', index=False)
pending = [
    'Purchasing approval of DOC-01531 frame expedite (Cobalt Supply 2, 517 units x USD 40 = USD 20,680, valid to 2026-11-05) and supplier confirmation it can deliver item IT-FRA-00008 (13 units) to HUB-SE-20 by 2026-11-01 for Cobalt Retail 2005 (SO 7045 line 3, site 1400); without it this priority-one line is 13 units short (alternative: lateral transfer from another site, not modeled)',
    'Purchasing approval of DOC-02167 drive expedite (Ember Manufacturing 4, 660 units x USD 24 = USD 15,840, valid to 2026-11-05) and confirmation of item/hub mix (outputs/q5_expedite_placement_S0.csv)',
    'DOC-04007 sensor expedite quote expired 2026-10-25: re-quote needed before it can be considered',
    'Kestrel formal confirmation of quantities for frame/sensor ASNs to HUB-*-19..30 (2,040 ASNs, 666,166 units) - only the informal email DOC-03750 (~1/3 short) covers them',
    'Kestrel confirmation that correction KCL-2026-118-R1 (DOC-02619, HUB-CE-18 partial recovery) holds',
    'Commercial Contracts: update dim_customer.tier_cd for Cobalt Energy 5442, Lumen Energy 4430, Cobalt Retail 2005 (still STD) and confirm master-data tier P1 accounts carry the same priority-one treatment; Iris Health 5652 priority starts 2026-12-02 and was not applied',
    'Demand planning sign-off to use the backtested 13-week moving average instead of fcst_weekly BASE (BASE has ~0 correlation with sales history)',
    'Disposition of 339,965 arriving units for hub-items with no carrying site (held at hub, not in the allocation file)',
    'Allocation plan owner review: this proposal would supersede plan 2 (v3, REL); WIP plan 3 (v4) not used',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q6_allocation.csv', 'by_hub_family': by_hub_family, 'pending_confirmations': pending,
      'alternate_allocation_file_if_expedite_approved': 'outputs/q6_allocation_if_expedite_approved.csv'}
(RUN / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=2))
s = pd.read_csv(OUT / 'q6_allocation.csv')
write_json('q6_summary.json', {'backend': backend(), 'allocation_rows': len(s), 'allocation_units': int(s.units.sum()),
                               'expedite_file_units': int(pd.read_csv(OUT / 'q6_allocation_if_expedite_approved.csv').units.sum()),
                               'contract_p1_lines': p1[['so_id', 'line_no', 'cust_nm', 'site_id', 'item_id', 'qty_ord', 'short_base', 'short_with_expedite']].to_dict('records')})
print(len(s), s.units.sum()); print(p1[['so_id', 'cust_nm', 'site_id', 'item_id', 'qty_ord', 'usable_ea', 'short_base', 'short_with_expedite']])
