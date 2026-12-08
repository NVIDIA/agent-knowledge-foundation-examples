# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for review. Independently re-validates the allocation file and writes answers/q6.json."""
import json

import pandas as pd

from alloc_model import build_needs, evaluate
from common import RUN, OUT, arriving_by_hub_item, backend, coverage_table, load, write_json

ALLOC = 'outputs/q4_allocation_proposed.csv'
item = load('dim_item')
site = load('dim_site')
hub = load('dim_hub')
a = pd.read_csv(RUN / ALLOC)

# ---- independent checks (do not trust the solver's own receipt)
checks = {}
checks['columns_exact'] = list(a.columns) == ['site_id', 'item_id', 'units']
checks['no_duplicate_keys'] = not a.duplicated(['site_id', 'item_id']).any()
checks['integer_nonnegative'] = bool((a.units >= 0).all() and (a.units == a.units.round()).all())
checks['site_ids_known'] = bool(a.site_id.isin(site.site_id).all())
checks['item_ids_known'] = bool(a.item_id.isin(item.item_id).all())
arr = arriving_by_hub_item('base')
m = a.merge(site[['site_id', 'hub_id']], on='site_id')
per = m.groupby(['hub_id', 'item_id']).units.sum().reset_index().merge(arr, how='left', on=['hub_id', 'item_id'])
checks['every_row_has_arriving_supply_at_its_hub'] = bool(per.arriving.notna().all())
checks['never_exceeds_arriving_units'] = bool((per.units <= per.arriving.fillna(0)).all())
checks['allocated_units'] = int(a.units.sum())
checks['arriving_units'] = int(arr.arriving.sum())
checks['held_at_hub_units'] = int(arr.arriving.sum() - a.units.sum())
assert all(v for k, v in checks.items() if isinstance(v, bool)), checks

m = m.merge(item[['item_id', 'family_cd']], on='item_id').merge(hub[['hub_id', 'hub_cd']], on='hub_id')
by_hf = {h: {f: int(u) for f, u in g.groupby('family_cd').units.sum().items() if u > 0}
         for h, g in m.groupby('hub_cd')}
held = arr.merge(per[['hub_id', 'item_id', 'units']], how='left', on=['hub_id', 'item_id']).fillna({'units': 0})
held['held'] = held.arriving - held.units
held = held.merge(item[['item_id', 'family_cd']]).merge(hub[['hub_id', 'hub_cd']])
held_hf = {h: {f: int(u) for f, u in g.groupby('family_cd').held.sum().items() if u > 0} for h, g in held.groupby('hub_cd')}

fc = pd.read_csv(OUT / 'q4_forecast_week_2026-11-02.csv')
needs = build_needs(fc)
ev, _ = evaluate(a, needs, 'proposed')
cov = coverage_table(a)
q3 = json.load(open(OUT / 'q3_summary.json'))
q5 = pd.read_csv(OUT / 'q5_scenarios.csv')
xh = q5[(q5.case == 'S0_base_R1 + cross-hub redirect')].iloc[0]

pending = [
    'Approve or reject this hub-bound allocation (status PROPOSED_FOR_REVIEW; nothing released or booked).',
    'Contract-priority firm orders (Delta Health 34, Delta Retail 5; DOC-00010/00047) remain 94 units short at '
    'Macon DC 4 / Utica DC 10 / Waco DC 11 because items 30, 22, 38, 9 do not arrive at their hub by 2026-11-01: '
    'confirm intra-hub stock transfers (83 units closable, outputs/q3_rebalance_option.csv) or the cross-hub '
    'redirect below; transfer lead time and cost are not in the data.',
    f"Confirm inter-hub lane feasibility for the cross-hub redirect variant (outputs/q5_allocation_S0_crosshub.csv, "
    f"{int(xh.cross_hub_units)} units, outputs/q5_crosshub_moves_S0.csv): it would serve all 97 priority and "
    f"{int(xh.T2_other_firm_served)} of 729 other firm units and lift week-of-11-02 fill to {xh.T3_week_1102_fill_pct}%.",
    'Frame expedite DOC-00006 (647 units x USD 31 = USD 20,057, valid to 2026-11-05): buy/no-buy decision; quote is '
    'from Cobalt Supply 2, not the sourcing-listed frame supplier (qualification), and names no delivery hub or item '
    'mix. Adds 0 firm units; 150 week-1 units at HUB-MW-03 if hub-bound; ~0 week-1 units if cross-hub redirect runs.',
    'Drive expedite DOC-00038 (603 units x USD 31 = USD 18,693, valid to 2026-11-05): optional; closes 26 firm units at '
    'Fresno DC 3 that an intra-hub transfer could also close; Ember Supply 4 is not the sourcing-listed drive supplier.',
    'Sensor expedite DOC-00044 expired 2026-10-25: excluded; a fresh quote is needed if wanted.',
    'Kestrel delivery of KCL-2026-118-R1 SE-hub quantities (partial recovery, DOC-00048) and ASN ETAs: confirm; '
    'if R1 fails (scenario S1) the proposal loses 412 units of 4-week sensor/frame cover but no week-1 or firm units.',
    'Customer master data: dim_customer still shows Delta Health 34, Birch Retail 33, Delta Retail 5 as STD and '
    'Lumen Foods 8, Harbor Health 16, Birch Retail 20 as P1 without a contract document; confirm tiers '
    '(allocation is unchanged either way). Granite Foods 25 priority starts 2026-12-02 (DOC-00060), after this decision.',
    f"Hold or redeploy the {checks['held_at_hub_units']} arriving units that no site in their hub needs within 4 weeks "
    '(firm + forecast cover; mostly frames/sensors/drives at NE and SE, see outputs/q6_validation.json); they are not allocated to sites in this proposal.',
    'Status 40 in-transit stock (957 EA) is excluded as not usable (SOP-114); confirm whether any lands by 2026-11-01.',
    'Forecast is MA4 on sales history (advisory; vendor BASE forecast uncorrelated with sales, r = -0.09); a repeat of '
    'the 13-week sales reset would lower week-1 need ~12% and move ~817 units across 46 site-items.',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': ALLOC, 'by_hub_family': by_hf,
      'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
write_json(RUN / 'answers' / 'q6.json', q6)
write_json(OUT / 'q6_validation.json', {'backend': backend(), 'checks': checks, 'held_at_hub_by_hub_family': held_hf,
                                        'evaluation': ev,
                                        'firm': {'due': int(cov.firm_due.sum()), 'short': int(cov.firm_short.sum()),
                                                 'priority_short': int(cov.prio_short.sum())},
                                        'by_hub_family': by_hf})
print(json.dumps(checks), json.dumps(by_hf), json.dumps(held_hf), ev, sep='\n')
