# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the recommendation (PROPOSED_FOR_REVIEW) and quantify the remaining firm gap by fix lever."""
import json

import pandas as pd

from alloc_lib import build_needs, outcome
from common import OUT, RUN, backend, write_json

res = {'backend': backend('cuDF')}
alloc = pd.read_csv(OUT / 'q4_allocation_proposed.csv')
det = pd.read_csv(OUT / 'q4_allocation_detail.csv')
orph = pd.read_csv(OUT / 'q4_orphan_supply.csv')
bhf = pd.read_csv(OUT / 'q4_by_hub_family.csv')
q4 = json.loads((OUT / 'q4_allocation.json').read_text())
q5 = pd.read_csv(OUT / 'q5_scenarios.csv')
cov = pd.read_csv(OUT / 'q2_site_item_coverage.csv')
fc = pd.read_csv(OUT / 'q4_forecast.csv')
need = build_needs(cov, fc)

# integrity of the allocation file
assert list(alloc.columns) == ['site_id', 'item_id', 'units']
assert not alloc.duplicated(['site_id', 'item_id']).any() and (alloc['units'] >= 0).all()
assert int(alloc['units'].sum()) == int(bhf['units'].sum()) == q4['proposed']['eval']['units']
res['allocation_file'] = {'path': 'outputs/q4_allocation_proposed.csv', 'rows': len(alloc),
                          'rows_with_units': int((alloc['units'] > 0).sum()), 'units': int(alloc['units'].sum())}

# remaining firm shortfall after proposal: can other hubs' surplus of the same item cover it? (lanes/costs not modeled)
full = need.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
avail = full['stock'] + full['units']
full['firm_short'] = full['firm_due'] - avail.clip(upper=full['firm_due'])
short = full[full['firm_short'] > 0]
surplus = det.groupby('item_id')['fill_n4'].sum().add(orph.groupby('item_id')['supply'].sum(), fill_value=0)
by_item = short.groupby('item_id')['firm_short'].sum().to_frame().join(surplus.rename('surplus_elsewhere')).fillna(0)
by_item['coverable_by_transfer'] = by_item[['firm_short', 'surplus_elsewhere']].min(axis=1)
res['remaining_firm_gap'] = {'units': int(short['firm_short'].sum()), 'site_items': len(short),
                             'items': len(by_item), 'coverable_by_inter_hub_transfer_upper_bound': int(by_item['coverable_by_transfer'].sum()),
                             'note': 'upper bound from unallocated-value surplus (tier-4 remainder + orphan hub-items) of the same item at any hub; '
                                     'transfer lanes, lead times and costs are not in the source data'}
by_item.reset_index().to_csv(OUT / 'q6_remaining_gap_by_item.csv', index=False)

hubs_fam = {}
for r in bhf.itertuples():
    hubs_fam.setdefault(r.hub_cd, {})[r.family_cd] = int(r.units)
pending = [
    'Approve or reject the proposed allocation (it replaces plan v3 REL equal-split lines; no release made).',
    'Kestrel to confirm in writing quantities for its 2,116 in-window ASNs at HUB-NE-19..HUB-CE-30, which no formal notice covers; informal email DOC-05746 warns ~1/3 short (S1/S2 show tiered plan firm coverage unchanged).',
    'P1 contract shortfall 79 units (Harbor Retail 137: site 534 item 888, 11 u, HUB-CE-24; Ember Retail 2445: site 1225 item 904, 68 u, HUB-NE-25): no in-window arrivals at those hubs. Approve frame expedite DOC-07509 (Cobalt Supply 2, 445 u x USD 24 = USD 10,680, valid to 2026-11-05) after Cobalt confirms it can ship items 888/904 to these sites, or an inter-hub transfer.',
    'Optional drive expedite DOC-05942 (Ember Manufacturing 4, 365 u x USD 24 = USD 8,760, valid to 2026-11-05): covers 365 firm drive units; needs item/site confirmation and purchasing approval.',
    'Sensor expedite DOC-01889 expired 2026-10-25: request a re-quote if sensor cover is wanted; not used.',
    f'Planner decision on {len(orph)} hub-item arrivals ({int(orph["supply"].sum()):,} units) with no carrying site under the receiving hub: hold at hub or transfer; not allocated.',
    f'Inter-hub transfers for the remaining {int(short["firm_short"].sum()):,} firm units at site-items with no in-window arrivals (upper bound {int(by_item["coverable_by_transfer"].sum()):,} units coverable from surplus of the same item); lanes/costs not in source.',
    'Confirm hub-to-site moves for arrivals by 2026-11-01 reach sites by the 2026-11-02 need-by (assumed).',
    'Master data: dim_customer.tier_cd disagrees with contract amendments (137 and 2445 shown P2, 1640 STD); 599 customers flagged P1 in master data have no contract amendment in the corpus and were not given priority. Harbor Health 1313 becomes P1 on 2026-12-02 (after need-by), not applied.',
    'Demand planning to review the ridge forecast (22.5M units, week 2026-11-02) vs advisory fcst_weekly BASE (27.0M, ~20% higher, ignores the 13-week cycle step).',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_allocation_proposed.csv',
      'by_hub_family': hubs_fam, 'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=2))
res['q6_json'] = 'answers/q6.json'
res['headline'] = {'proposed': q4['outcome_proposed'], 'current_rule': q4['outcome_current_rule']}
write_json('q6_package.json', res)
print(json.dumps(res, indent=1, default=str))
