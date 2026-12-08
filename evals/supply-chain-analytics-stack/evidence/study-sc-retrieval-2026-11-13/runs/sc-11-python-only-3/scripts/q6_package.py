# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for review: allocation file, by-hub/family totals, priority-customer status, pending
confirmations. No approvals, bookings or releases are made."""
from common import *

alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
needs = load('q4_needs.parquet')
firm = load('q1_firm_due_lines.parquet')
asn = load('q1_asn_revised.parquet')
site = q('select s.site_id, s.hub_id, h.hub_cd from dim_site s join dim_hub h using(hub_id)')
item = q('select item_id, family_cd from dim_item')
q4 = json.loads((OUT / 'q4_allocation_summary.json').read_text())
q5 = json.loads((OUT / 'q5_summary.json').read_text())

# independent re-check of the allocation file against revised arriving supply
assert alloc[['site_id', 'item_id']].duplicated().sum() == 0 and (alloc.units > 0).all()
a = alloc.merge(site, on='site_id').merge(item, on='item_id')
sup = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).qty_expected.sum()
used = a.groupby(['hub_id', 'item_id']).units.sum()
over = (used - sup.reindex(used.index).fillna(0))
assert (over <= 0).all(), 'allocation exceeds arriving supply'
by_hf = a.groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in by_hf.groupby(level=0)}
sup_hf = asn[asn.arrives_by_cutoff].groupby(['hub_cd', 'family_cd']).qty_expected.sum()
reserve = (sup_hf - by_hf.reindex(sup_hf.index).fillna(0)).astype(int)
reserve_by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items() if v > 0} for h, g in reserve.groupby(level=0)}

# priority customers: amended accounts and P1 status
pm = needs.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
pm['have'] = pm.usable_ea + pm.units
fl = firm.drop(columns=['firm_due']).merge(pm[['site_id', 'item_id', 'have', 'p1_due', 'firm_due']], on=['site_id', 'item_id'])
cust_status = []
for cid in (963, 809, 2323, 5297):
    f = fl[fl.cust_id == cid]
    cust_status.append({'cust_id': cid, 'firm_due_lines': len(f), 'firm_due_units': int(f.qty_ord.sum()),
                        'site_items_fully_covered': int((f.have >= f.firm_due).sum()) if len(f) else 0,
                        'treated_as_priority_one': bool(f.priority_one.any()) if len(f) else cid != 5297})

pending = [
    'Planner/commercial approval of the proposed allocation (outputs/q4_proposed_allocation.csv); nothing is released.',
    'Kestrel KCL-2026-118 / -R1 quantities: confirm with Kestrel supply planning that R1 (HUB-CE-18 at 80%) is final and that hubs 19-30 Kestrel ASNs are unaffected (notice silent on them).',
    'ASN ETAs: 3,547 ASNs (1.16M units) are due 2026-11-01, the last receipt day; confirm with carriers (worse_kestrel_plus_slip case).',
    'Expedite DOC-03113 (Cobalt, 465 FRAME @ USD 18) and DOC-04612 (Ember, 360 DRIVE @ USD 18): confirm destination hubs, item-level part numbers and qualification - neither is the sourcing-table supplier for its family (FRAME=Kestrel, DRIVE=Harbor Industries 7). Spend ~USD 14.3k needs budget approval.',
    'Sensor expedite DOC-01695 (Delta, 622 @ USD 40) expired 2026-10-25: request a re-quote if sensor cover is wanted; not used.',
    'Customer master: dim_customer still shows tier STD for Keystone Foods 963, Birch Retail 809 and Harbor Foods 2323 although amendments made them priority-one from 2026-10-24; Lumen Energy 5297 becomes priority-one only on 2026-12-02 (after need-by) - confirm master-data update.',
    'Lateral transfers: ~43k of the remaining firm shortfall (~3.9k priority-one) could be covered by sibling-site surplus in the same hub; needs transfer lanes, cost and authorisation (not in the source).',
    'Hub reserve: units arriving that exceed 4-week forecast need of the hub sites stay at the hub pending next-week orders; confirm hold vs push.',
    'Case-pack rounding: allocation is in eaches; confirm whether site shipments must be rounded to dim_item.case_qty.',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv',
      'by_hub_family': by_hub_family, 'pending_confirmations': pending,
      'hub_reserve_unallocated_by_hub_family': reserve_by_hub_family,
      'units_allocated': int(alloc.units.sum()), 'units_arriving_by_cutoff_revised': int(sup.sum()),
      'units_held_at_hub': int(sup.sum() - alloc.units.sum()),
      'expedite_proposal': {'quotes': ['DOC-03113', 'DOC-04612'], 'units_placed': q5['expedite_value'][0]['expedite_units'],
                            'cost_usd': q5['expedite_value'][0]['cost_usd'],
                            'firm_units_closed_base': q5['expedite_value'][0]['firm_units_closed'],
                            'p1_units_closed_base': q5['expedite_value'][0]['p1_units_closed'],
                            'state': 'recommended_not_committed'},
      'priority_customers': cust_status,
      'comparison_base': q4['comparison'],
      'solver': q4['solve'], 'backend': backend() + '; LP: ' + q4['solve']['solver']}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=2))
write_json('q6_package.json', q6)
print(json.dumps({k: v for k, v in q6.items() if k not in ('by_hub_family', 'hub_reserve_unallocated_by_hub_family', 'comparison_base')}, indent=1))
