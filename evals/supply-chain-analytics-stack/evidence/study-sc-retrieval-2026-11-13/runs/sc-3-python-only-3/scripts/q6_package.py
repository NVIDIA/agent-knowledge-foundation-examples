# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for human review (no approvals, bookings or releases).

Allocation file = base-case proposed allocation (Q4) of units expected to arrive by 2026-11-01. Expedite units are NOT in
the file: they arrive only if a buyer accepts a quote, which is a pending human decision.
"""
import numpy as np
import pandas as pd

from alloc_engine import evaluate
from common import OUT, backend, read, sql, write_json

BK = backend('cuDF')
hub = sql('select hub_id, hub_cd from dim_hub')
detail = read('q4_allocation_detail.parquet')
need = read('q4_needs.parquet')
alloc = pd.read_csv(OUT / 'q4_allocation_proposed.csv')

# independent re-check of the file against arrivals
asn = read('q1_asn_revised.parquet')
sup = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).qty_expected.sum()
chk = alloc.merge(sql('select site_id, hub_id from dim_site'), on='site_id').groupby(['hub_id', 'item_id'], as_index=False).units.sum().merge(sup, on=['hub_id', 'item_id'], how='right').fillna({'units': 0})
file_checks = {'rows': int(len(alloc)), 'units': int(alloc.units.sum()), 'duplicate_keys': int(alloc[['site_id', 'item_id']].duplicated().sum()),
               'negative_or_zero_units': int((alloc.units <= 0).sum()), 'hub_items_over_arrivals': int((chk.units > chk.qty_expected).sum()),
               'arrivals_units': int(sup.qty_expected.sum()), 'held_at_hub_units_no_site_carries_item': int((chk.qty_expected - chk.units).sum()),
               'held_hub_items': int((chk.units == 0).sum())}
assert file_checks['duplicate_keys'] == 0 and file_checks['hub_items_over_arrivals'] == 0 and file_checks['negative_or_zero_units'] == 0
alloc.to_csv(OUT / 'q6_allocation_proposed.csv', index=False)

hf = detail.merge(hub, on='hub_id').groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {f: int(v) for f, v in hf.loc[h].items()} for h in sorted(hf.index.get_level_values(0).unique())}
assert sum(sum(v.values()) for v in by_hub_family.values()) == file_checks['units']

# priority customers: line-level status under the proposal (stock + allocation, priority first within site-item)
firm = read('q1_firm_lines.parquet')
_, ev = evaluate(need, detail[['site_id', 'item_id', 'units']])
ev = ev.set_index(['site_id', 'item_id'])
amended = firm[firm.priority_source == 'contract amendment (doc)'].copy()
amended['stock'] = [ev.usable_ea.get((s, i), 0) for s, i in zip(amended.site_id, amended.item_id)]
amended['alloc'] = [ev.units.get((s, i), 0) for s, i in zip(amended.site_id, amended.item_id)]
amended['prio_units_site_item'] = [ev.prio_units.get((s, i), 0) for s, i in zip(amended.site_id, amended.item_id)]
amended['covered'] = np.minimum(amended.qty_ord, amended.stock + amended.alloc)  # each is alone at its site-item among priority lines
cust = sql('select cust_id, cust_nm from dim_customer')
amended = amended.merge(cust, on='cust_id')

# remaining firm shortfall: why
rem = ev.reset_index()
rem = rem[rem.firm_short > 0].merge(sup, on=['hub_id', 'item_id'], how='left')
rem['cause'] = np.where(rem.qty_expected.isna(), 'no units of the item arrive at the site hub by 2026-11-01', 'hub supply below firm need')
rem_cause = rem.groupby('cause').agg(site_items=('firm_short', 'size'), units=('firm_short', 'sum'), priority_short=('prio_units', lambda s: int((rem.loc[s.index, 'prio_units'] - np.minimum(rem.loc[s.index, 'prio_units'], rem.loc[s.index, 'usable_ea'] + rem.loc[s.index, 'units'])).sum()))).reset_index()
rem.to_csv(OUT / 'q6_remaining_firm_shortfall.csv', index=False)

pending = [
    'Kestrel Components (KCL-2026-118 / R1): confirm revised quantities and 2026-10-28..31 ETAs for the 13,500 ASNs on 18 hubs; ASN table is not updated for revisions (SOP-114).',
    'Kestrel Components: confirm whether the 4,408 ASNs to the 12 hubs not named in the notice (HUB-*-19..30; 666,166 units due by 2026-11-01) ship as advised; the informal email (DOC-03750) suggests frames/sensors short generally.',
    'Expedite (decision for buyer, not executed): FRAME 517 @ USD 40 (Cobalt Supply 2, DOC-01531, valid to 2026-11-05) and DRIVE 660 @ USD 24 (Ember Manufacturing 4, DOC-02167, valid to 2026-11-05); confirm the suppliers can deliver to the hub-items in outputs/q5_expedite_placement.csv before 2026-11-02. Not included in the allocation file.',
    'Delta Industries 3 SENSOR quote (DOC-04007) expired 2026-10-25: request a fresh quote if sensor expedite is wanted; not used.',
    'Commercial: master data still lists Lumen Energy 4430, Cobalt Energy 5442, Cobalt Retail 2005 as STD; amendments (DOC-02910, DOC-05638, DOC-05792) make them priority-one from 2026-10-24 - update dim_customer.tier_cd. Iris Health 5652 (DOC-06113) becomes priority-one only on 2026-12-02 and was not prioritised.',
    'Planning: 339,965 arriving units (985 hub-items) have no site that stocks or sells the item and no line in plan v3; held at hub pending planner disposition.',
    'Planning: 74,589 firm units (2,636 site-items, incl. 7,435 priority units) cannot be covered from arrivals at the site hub by need-by; needs inter-site transfer or other sourcing decisions.',
    'Planning: replace release plan v3 (built 2026-10-23 on pre-notice ASN quantities); WIP v4 is a draft and was not used. BASE forecast (fcst_weekly) runs ~20% above history-based forecast for 2026-11-02 - demand planning to review.',
    'Data: usable stock uses status 10 only; 1.89M EA in transit (status 40) and 3.31M EA on QA hold/quarantine (20/30) have no release dates and are excluded.',
]
out = {'backend': BK, 'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q6_allocation_proposed.csv', 'file_checks': file_checks,
       'by_hub_family': by_hub_family, 'amended_priority_lines': amended[['cust_nm', 'so_id', 'line_no', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'stock', 'alloc', 'covered']].to_dict('records'),
       'remaining_firm_shortfall': rem_cause.to_dict('records'), 'pending_confirmations': pending}
write_json('q6_package.json', out)
import json
(OUT.parent / 'answers').mkdir(exist_ok=True)
(OUT.parent / 'answers' / 'q6.json').write_text(json.dumps({'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': out['allocation_file'],
                                                            'by_hub_family': by_hub_family, 'pending_confirmations': pending}, indent=2))
print(file_checks, out['amended_priority_lines'], out['remaining_firm_shortfall'], sep='\n')
