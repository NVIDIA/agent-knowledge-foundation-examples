# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the proposal for review: allocation file, hub x family totals, priority-customer check,
remaining exposure and options, and pending confirmations.  Writes answers/q6.json (status PROPOSED_FOR_REVIEW)."""
import json

import numpy as np
import pandas as pd

from common import OUT, RUN, backend, q, write_json
from core import KEY

alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
det = pd.read_parquet(OUT / 'q4_proposed_allocation_detail.parquet')
q1 = json.loads((OUT / 'q1_inputs.json').read_text())
q4 = json.loads((OUT / 'q4_forecast_allocate.json').read_text())
q5 = json.loads((OUT / 'q5_scenarios.json').read_text())
site = q('select site_id, hub_id from dim_site')
hub = q('select hub_id, hub_cd from dim_hub')
item = q('select item_id, family_cd from dim_item')

# validation of the allocation file
a = alloc.merge(site, on='site_id').merge(hub, on='hub_id').merge(item, on='item_id')
sup = pd.read_parquet(OUT / 'q1_supply_by_cutoff.parquet')
chk = a.groupby(['hub_id', 'item_id']).units.sum().reset_index().merge(sup[['hub_id', 'item_id', 'expected_qty']], on=['hub_id', 'item_id'], how='left')
validation = {'rows': len(alloc), 'duplicate_keys': int(alloc.duplicated(KEY).sum()), 'non_positive': int((alloc.units <= 0).sum()),
              'non_integer': int((alloc.units != alloc.units.round()).sum()), 'hub_items_without_arrivals': int(chk.expected_qty.isna().sum()),
              'hub_items_over_arrivals': int((chk.units > chk.expected_qty).sum()), 'units_allocated': int(alloc.units.sum()),
              'units_arriving': int(sup.expected_qty.sum())}
by_hub_family = {h: {f: int(v) for f, v in g.groupby('family_cd').units.sum().items()} for h, g in a.groupby('hub_cd')}

# priority customers: firm due lines and whether their site x item is covered under the proposal
lines = pd.read_parquet(OUT / 'q1_firm_due_lines.parquet')
cust = q('select cust_id, cust_nm, tier_cd from dim_customer')
cov = det[KEY + ['usable_ea', 'alloc', 'firm_due_p1']]
p1 = lines[lines.priority1].merge(cov, on=KEY, how='left')
p1_site_item = p1.groupby(KEY).agg(p1_due=('qty_ord', 'sum')).reset_index().merge(cov, on=KEY, how='left')
p1_site_item['addressable'] = p1_site_item.alloc.notna()
p1_site_item = p1_site_item.fillna({'usable_ea': np.nan, 'alloc': 0})
stock = pd.read_parquet(OUT / 'q1_stock_usable.parquet')
p1_site_item = p1_site_item.drop(columns='usable_ea').merge(stock, on=KEY, how='left').fillna({'usable_ea': 0})
p1_site_item['p1_short'] = (p1_site_item.p1_due - p1_site_item.usable_ea - p1_site_item.alloc).clip(lower=0)
amend_cust = [3910, 3254, 2672, 3322]
amend_lines = lines[lines.cust_id.isin(amend_cust)].merge(p1_site_item[KEY + ['p1_short', 'addressable', 'usable_ea', 'alloc']], on=KEY, how='left')

# lateral-transfer option for P1 shortfall where nothing arrives by cutoff: sibling-site surplus in the same hub
dem = pd.read_parquet(OUT / 'q1_firm_due.parquet')
st = stock.merge(dem, on=KEY, how='left').fillna(0).merge(site, on='site_id')
st['surplus'] = (st.usable_ea - st.firm_due).clip(lower=0)
hs = st.groupby(['hub_id', 'item_id']).surplus.sum().rename('hub_surplus').reset_index()
ps = p1_site_item[~p1_site_item.addressable & (p1_site_item.p1_short > 0)].merge(site, on='site_id').merge(hs, on=['hub_id', 'item_id'], how='left').fillna({'hub_surplus': 0})
p1_transfer_coverable = int(np.minimum(ps.p1_short, ps.hub_surplus).sum())
asn = pd.read_parquet(OUT / 'q1_asn_revised.parquet')
late = asn[~asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(late_units=('qty_expected', 'sum'), first_eta=('eta_dt', 'min')).reset_index()
ps = ps.merge(late, on=['hub_id', 'item_id'], how='left')
p1_late_asn_coverable = int(np.minimum(ps.p1_short, ps.late_units.fillna(0)).sum())
ps.to_csv(OUT / 'q6_p1_shortfall_not_addressable.csv', index=False)

ev = {r['label']: r for r in q4['evaluation']}
summary = {'backend': backend('cuDF'),
           'allocation_validation': validation,
           'p1': {'p1_due_units': int(p1_site_item.p1_due.sum()), 'p1_short_units': int(p1_site_item.p1_short.sum()),
                  'p1_short_addressable': int(p1_site_item.loc[p1_site_item.addressable, 'p1_short'].sum()),
                  'p1_short_no_arrival_by_cutoff': int(ps.p1_short.sum()),
                  'p1_short_coverable_by_sibling_surplus_transfer': p1_transfer_coverable,
                  'p1_short_coverable_by_late_asn_after_need_by': p1_late_asn_coverable},
           'amendment_customers_firm_lines': amend_lines.to_dict('records'),
           'proposal_vs_current': {k: ev[k] for k in ev}}
write_json('q6_recommendation.json', summary)

pending = [
    'Kestrel Components Ltd: confirm in writing that ASNs at hubs 19-30 (HUB-NE-19 ... HUB-CE-30) are unaffected; the 2026-10-22 e-mail '
    '(DOC-04076, informal) says "roughly a third" short on frames and sensors without naming hubs, while formal notice KCL-2026-118 '
    '(DOC-05691) lists hubs 1-18 only. Stress case S2/S3 in q5.',
    'Kestrel: confirm KCL-2026-118-R1 (DOC-01483) quantities for the 750 HUB-CE-18 ASNs (80 % of original) will ship by 2026-11-01; '
    'otherwise fall back to the 60 % notice quantities (scenario S1).',
    'ASN table not yet updated for KCL-2026-118/R1 (SOP-114 says notices govern): receiving at hubs 1-18 should expect notice quantities.',
    'Expedite DOC-02556 (Cobalt Supply 2, 344 frame units, USD 6,192, valid to 2026-11-05) and DOC-05578 (Ember Supply 4, 749 drive units, '
    'USD 23,219, valid to 2026-11-05): neither supplier appears in the sourcing table - needs procurement qualification, delivery hub/item '
    'and spend approval before any PO. DOC-00109 (Delta Industries 3, sensors) expired 2026-10-25 and is excluded.',
    'Priority-one master data: Keystone Labs 3910 and Apex Retail 3254 are STD and Cobalt Retail 2672 is P2 in dim_customer although amendments '
    '(DOC-07345, DOC-03383, DOC-03824) made them P1 effective 2026-10-24; treated as P1 here - Commercial/Master-data to update the tier. '
    'Harbor Retail 3322 (DOC-06057) becomes P1 only on 2026-12-02 and is treated as STD for this decision.',
    f'P1 firm shortfall of {int(ps.p1_short.sum())} units sits at site x items whose hub receives nothing by 2026-11-01 (not solvable by this '
    f'shipment); up to {p1_transfer_coverable} units could come from sibling-site surplus stock in the same hub - requires a transfer decision '
    'by site/hub owners (not booked).',
    'Past-due firm lines (req_dt 2026-10-23..25, status R) are counted as still open demand; confirm with order management.',
    f'{validation["units_arriving"] - validation["units_allocated"]} arriving units at hub x items with no firm order and no forecast at any '
    'site are held at the hub (outputs/q4_unassigned_hub_units.csv) pending planner decision.',
    'BASE forecast (fcst_weekly) is uncorrelated with sales history (r = -0.003); the proposal uses the backtested history forecast. '
    'Demand planning to review the BASE model before it is used again.',
]
ans = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv',
       'by_hub_family': by_hub_family, 'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(ans, indent=2))
print(json.dumps(validation, indent=1), json.dumps(summary['p1'], indent=1))
print(amend_lines)
