# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the recommendation (proposal for review) and answers/q6.json; facts for pending confirmations."""
import json
import pandas as pd
from common import sql, OUT, RUN, BACKEND, write_json, write_csv

alloc_sum = json.load(open(OUT / 'q4_allocation_summary.json'))
q5 = json.load(open(OUT / 'q5_summary.json'))
sup = pd.read_csv(OUT / 'q1_asn_supply.csv')
alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
detail = pd.read_csv(OUT / 'q4_allocation_detail.csv')
fill = pd.read_csv(OUT / 'q4_firm_line_fill_proposed.csv')
am = pd.read_csv(OUT / 'q1_contract_amendments.csv')
hub_arr = sup[sup.arrives_by_cutoff].groupby(['hub_id', 'item_id']).revised_qty.sum()

k_unrev = sup[(sup.sup_id == 1) & sup.arrives_by_cutoff & sup.notice_qty.isna()]
amend_fill = fill[fill.cust_id.isin(am.cust_id)].groupby(['cust_id', 'cust_nm', 'priority']).agg(
    due=('qty_ord', 'sum'), filled=('filled', 'sum')).reset_index().to_dict('records')
p1_short = fill[fill.priority & (fill.filled < fill.qty_ord)].copy()
p1_short['has_inbound'] = [((h, i) in hub_arr.index) for h, i in zip(p1_short.site_id.map(sql('select site_id, hub_id from dim_site').set_index('site_id').hub_id), p1_short.item_id)]
overflow = float(detail.a_t5_overflow.sum())
site_hub = sql('select site_id, hub_id from dim_site'); fam = sql('select item_id, family_cd from dim_item')
sh = fill.merge(site_hub, on='site_id').merge(fam, on='item_id'); sh['short'] = sh.qty_ord - sh.filled; sh = sh[sh.short > 0]
late = sup[~sup.arrives_by_cutoff].groupby(['hub_id', 'item_id']).eta_dt.min().rename('next_eta').reset_index()
sh = sh.merge(late, on=['hub_id', 'item_id'], how='left')
short_facts = {'short_units': int(sh.short.sum()), 'short_units_with_asn_after_cutoff': int(sh.short[sh.next_eta.notna()].sum()),
               'short_units_by_next_eta': sh.groupby('next_eta').short.sum().to_dict(),
               'short_by_family_priority': sh.groupby(['family_cd', 'priority']).short.sum().unstack().fillna(0).to_dict()}
write_csv('q6_remaining_firm_shortfall_lines.csv', sh)

hubs = sql('select hub_id, hub_cd from dim_hub').set_index('hub_id').hub_cd
q6 = {
    'status': 'PROPOSED_FOR_REVIEW',
    'allocation_file': 'outputs/q4_proposed_allocation.csv',
    'by_hub_family': alloc_sum['by_hub_family'],
    'pending_confirmations': [
        f'Kestrel Components Ltd: confirm {len(k_unrev)} ASNs due 2026-11-01 ({int(k_unrev.qty_ship.sum())} units) that KCL-2026-118 (DOC-05691) does not list; planned at recorded ASN quantity (S1 tests a 40% cut).',
        'Kestrel Components Ltd: confirm that the KCL-2026-118-R1 recovery quantities for HUB-CE-18 (DOC-01483, 750 ASNs) will ship. S1 tests a fallback to the DOC-05691 quantities.',
        f'Planner: decide on {alloc_sum["held_at_hub_no_candidate_units"]} units across {alloc_sum["held_hub_items"]} hub-items that arrive with no site stocking the item or ordering it firm; held at hub, not allocated.',
        f'Planner: {int(overflow)} allocated units exceed forecast p80 need and are spread by forecast share. Decide whether to keep them as hub reserve.',
        'Commercial Contracts / master data: priority-one amendments for Keystone Labs 3910 (DOC-07345), Apex Retail 3254 (DOC-03383) and Cobalt Retail 2672 (DOC-03824) took effect 2026-10-24 and are applied, although dim_customer.tier_cd has not been updated. Harbor Retail 3322 (DOC-06057) becomes priority only on 2026-12-02 and is treated as standard here.',
        'Procurement: expedite quotes DOC-02556 (Cobalt Supply 2, 344 frame units at USD 18, valid to 2026-11-05) and DOC-05578 (Ember Supply 4, 749 drive units at USD 31, valid to 2026-11-05) need approval. Neither supplier appears in the sourcing table for that family, and neither quote names an item mix or destination hub. Not included in the allocation file.',
        'DOC-00109 (Delta Industries 3 sensor quote) expired on 2026-10-25 and is excluded. A requote would be needed to use it.',
        f'Operations: {int(fill.qty_ord.sum() - fill.filled.sum())} firm due units ({int((fill.qty_ord - fill.filled)[fill.priority].sum())} of them priority) remain uncovered, mostly because their hub has no inbound for the item by 2026-11-01. Inter-site or inter-hub transfers are outside this data and need a separate review.',
    ],
    'basis': {
        'supply': 'asn table with Kestrel quantities from formal notice KCL-2026-118 (DOC-05691), as corrected by R1 (DOC-01483) for HUB-CE-18; receipts eta <= 2026-11-01. The informal email (DOC-04076) was not used for quantities.',
        'definitions': 'SOP-114 (DOC-07120): usable = status 10, CS converted to EA via case_qty, WH- codes mapped via site_alias, firm = R/STD with req_dt <= need-by, current plan = highest REL version (plan 2, v3)',
        'rule': 'per hub-item: P1 firm need > other firm need > forecast net need > p80 buffer > overflow by forecast share; pro rata within tier; LP (HiGHS) confirms tier totals',
        'forecast': 'q4 ma13 x 13-week cycle index (backtest WAPE 0.104, bias ~0) for regular pairs; BASE fcst_weekly (27.0M) is advisory only and runs about 19% above the validated forecast (22.7M)',
    },
    'scenario_results': q5['results'],
}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps({k: q6[k] for k in ['status', 'allocation_file', 'by_hub_family', 'pending_confirmations']}, indent=1))
write_json('q6_recommendation.json', {**q6, 'facts': {
    'kestrel_unrevised_1101_asns': len(k_unrev), 'kestrel_unrevised_1101_units': int(k_unrev.qty_ship.sum()),
    'amendment_customer_fill_proposed': amend_fill,
    'p1_short_lines': len(p1_short), 'p1_short_units': int((p1_short.qty_ord - p1_short.filled).sum()),
    'p1_short_units_with_inbound_at_hub': int((p1_short.qty_ord - p1_short.filled)[p1_short.has_inbound].sum()),
    'overflow_units': overflow, 'remaining_shortfall': short_facts}})
print(json.dumps(json.load(open(OUT / 'q6_recommendation.json'))['facts'], indent=1, default=str))
