# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: evidence for what to take forward. Residual firm shortfall under the proposed allocation (base),
what could still close it (later ASNs, surplus usable stock at sibling sites of the same hub, quotes),
and a check of master-data tier codes against contract amendments. Writes answers/q6.json.
pandas only (CPU control for cuDF)."""
import json
import numpy as np
import pandas as pd
from common import load_base, supply, evaluate, OUT, RUN, PD_BACKEND, PRIORITY_CUST

si, site, item, hub = load_base()
sup = supply('base')
alloc = pd.read_csv(OUT / 'q4_allocation_proposed.csv')
d, m = evaluate(si, alloc, sup)
short = d[d.short_firm > 0].copy()

a = pd.read_csv(OUT / 'q1_asn_expected.csv')
late = a[~a.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(late_units=('qty_expected', 'sum'), late_eta=('eta_dt', 'min')).reset_index()
short = short.merge(late, on=['hub_id', 'item_id'], how='left')
# sibling surplus: usable stock beyond own firm + advisory forecast at other sites of the same hub
d['surplus'] = (d.usable_ea - d.firm - np.ceil(d.fcst_used)).clip(lower=0)
sib = d.groupby(['hub_id', 'item_id']).surplus.sum().rename('hub_surplus').reset_index()
short = short.merge(sib, on=['hub_id', 'item_id'], how='left').fillna({'hub_surplus': 0, 'late_units': 0})
short['transfer_coverable'] = np.minimum(short.short_firm, short.hub_surplus)
short.to_csv(OUT / 'q6_residual_shortfall.csv', index=False)

cust = pd.read_csv(RUN / 'data' / 'csv' / 'dim_customer.csv')
lines = pd.read_csv(OUT / 'q1_firm_due_lines.csv').merge(cust[['cust_id', 'tier_cd']], on='cust_id')
tier = lines.groupby('tier_cd').qty_ord.agg(['size', 'sum']).rename(columns={'size': 'lines', 'sum': 'units'})

q4 = json.load(open(OUT / 'q4_allocation.json'))
res = {'backend': PD_BACKEND,
       'residual_firm_short_units': int(short.short_firm.sum()), 'residual_site_items': int(len(short)),
       'residual_with_late_asn_by_2026_11_07': int(short[short.late_units > 0].short_firm.sum()),
       'residual_transfer_coverable_from_sibling_surplus': int(short.transfer_coverable.sum()),
       'residual_by_family': short.groupby('family_cd').short_firm.sum().astype(int).to_dict(),
       'dim_customer_tier_firm_due': tier.reset_index().to_dict('records'),
       'contract_vs_master_tier': {str(c): cust.set_index('cust_id').tier_cd.get(c) for c in [1151, 3683, 4866, 5694]}}
json.dump(res, open(OUT / 'q6_followups.json', 'w'), indent=1, default=int)
print(json.dumps(res, indent=1, default=int))

q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_allocation_proposed.csv',
      'by_hub_family': q4['by_hub_family'],
      'pending_confirmations': [
          'Kestrel (Supply Planning) to confirm the 1,964 Kestrel frame/sensor ASNs to hubs 19-30 arriving by 2026-11-01 that KCL-2026-118 does not list (base keeps ASN quantities per the notice and SOP-114; unlisted_cut/stress scenarios test a 40% cut)',
          'Kestrel to confirm correction KCL-2026-118-R1 quantities for the 750 HUB-CE-18 ASNs hold (no_R1 scenario tests a reversal)',
          'Commercial Contracts to confirm priority-one status of Keystone Foods 1151, Lumen Foods 3683, Juniper Labs 4866 (effective 2026-10-24) and that Birch Foods 5694 (effective 2026-12-02) is not priority for this cycle; dim_customer tier_cd still shows STD for 1151/3683/4866',
          'Keystone Foods 1151 order 4102 line 1 (site 344, item 2011 CABLE, 63 units short): no ASN for that hub-item arrives by cutoff; needs a planner decision: sibling site S0914 (same hub HUB-SE-14) holds 108 usable units with no firm orders for that item; an intra-hub transfer is outside this allocation and needs approval',
          'Cobalt Manufacturing 2 (DOC-06981, 763 frame units @ USD 18, valid to 2026-11-05) to confirm item and hub destinations before any purchase approval; Ember Manufacturing 4 (DOC-00658, 600 drive units @ USD 40) likewise',
          'Sensor expedite quote DOC-07726 expired 2026-10-25: a fresh quote is needed if sensors are to be expedited',
          'Planner decision on 341,985 arriving units (998 hub-items) with no stocking site for the item: held at hub, not allocated',
          'Planner review of 7.18M units allocated beyond week-1 needs pro-rata to the model forecast (advisory)',
          'Approval of the allocation itself: this is a proposal; no plan release, booking or purchase was made']}
json.dump(q6, open(RUN / 'answers' / 'q6.json', 'w'), indent=1)
