# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the proposal for review; sensitivity on which customers carry priority."""
import json

import pandas as pd

from alloc_lp import evaluate, load_inputs, proposed
from common import OUT, backend, q, write_json

BACKEND = backend('highs')
d, base_fc_sites, items = load_inputs()
asn = pd.read_csv(OUT / 'q1_asn_effective.csv')
supply = asn[asn.arrives_by_need_by].groupby(['hub_id', 'item_id'], as_index=False).qty_effective.sum().rename(columns={'qty_effective': 'qty'})
so = pd.read_csv(OUT / 'q1_order_lines_classified.csv')
firm = so[so.bucket == 'firm_due']
alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')


def cust_cov(e, mask, label):
    lines = firm[mask].groupby(['site_id', 'item_id']).qty_ord.sum().rename('cust_due').reset_index()
    x = lines.merge(e[['site_id', 'item_id', 'usable_ea', 'units', 'firm_due', 'firm_due_priority']], on=['site_id', 'item_id'], how='left').fillna(0)
    return {'group': label, 'due_units': int(x.cust_due.sum()), 'site_items': len(x),
            'site_items_where_stock_plus_alloc_lt_total_firm_due': int(((x.usable_ea + x.units) < x.firm_due).sum())}


m0, e0 = evaluate(d, alloc, 'proposed (contract priority = 3 amended accounts)')
# sensitivity: also treat dim_customer tier P1 as priority (record without a contract document in the corpus)
d1 = d.drop(columns=['firm_due_priority']).merge(
    firm[firm.contract_priority | (firm.tier_cd == 'P1')].groupby(['site_id', 'item_id']).qty_ord.sum().rename('firm_due_priority').reset_index(),
    on=['site_id', 'item_id'], how='left').fillna({'firm_due_priority': 0})
stock_after = (d1.usable_ea - d1.firm_due_priority).clip(lower=0)
d1['need_P'] = (d1.firm_due_priority - d1.usable_ea).clip(lower=0)
d1['need_F'] = ((d1.firm_due - d1.firm_due_priority) - stock_after).clip(lower=0)
a1, diag1, _ = proposed(d1, base_fc_sites, supply, tag='q6_sens_tierP1')
m1, e1 = evaluate(d1, a1, 'sensitivity: tier P1 also priority')
p1_mask = firm.tier_cd == 'P1'


def short_for(mask, e):
    lines = firm[mask].merge(e[['site_id', 'item_id', 'usable_ea', 'units']], on=['site_id', 'item_id'], how='left').fillna(0)
    lines = lines.sort_values(['site_id', 'item_id', 'so_id'])
    return lines


p1_lines_short_base = int(e0.merge(firm[p1_mask][['site_id', 'item_id']].drop_duplicates()).eval('firm_due - firm_cov').sum())
p1_prio_short_sens = int(e1.eval('firm_due_priority - prio_cov').sum())
sens = {'base_firm_short': m0['firm_short'], 'sens_firm_short': m1['firm_short'],
        'tier_P1_plus_contract_priority_due_units': m1['priority_firm_due'], 'tier_P1_priority_short_in_sensitivity': p1_prio_short_sens,
        'firm_short_at_site_items_with_P1_orders_base': p1_lines_short_base,
        'allocation_rows_changed': int((alloc.merge(a1[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='outer', suffixes=('', '_s')).fillna(0)
                                        .eval('units != units_s')).sum()),
        'lp_status': diag1['status']}

hub = q('select hub_id, hub_cd from dim_hub')
a = alloc.merge(d[['site_id', 'item_id', 'hub_id', 'family_cd']], on=['site_id', 'item_id']).merge(hub, on='hub_id')
by_hf = {h: {f: int(v) for f, v in g.groupby('family_cd').units.sum().items()} for h, g in a.groupby('hub_cd')}
assert sum(sum(v.values()) for v in by_hf.values()) == int(alloc.units.sum())

amend = pd.read_csv(OUT / 'q1_priority_amendments.csv')
contract = {r.cust_nm: cust_cov(e0, firm.cust_id == r.cust_id, r.cust_nm) for r in amend.itertuples()}
for r in amend.itertuples():
    contract[r.cust_nm].update({'effective': r.effective, 'in_force': bool(r.in_force_for_decision), 'doc_id': r.doc_id,
                                'firm_later_units': int(so[(so.cust_id == r.cust_id) & (so.bucket == 'firm_later')].qty_ord.sum()),
                                'tentative_units': int(so[(so.cust_id == r.cust_id) & (so.bucket == 'tentative_P')].qty_ord.sum())})
q5 = json.load(open(OUT / 'q5_scenarios.json'))
q4 = json.load(open(OUT / 'q4_allocation.json'))
pending = [
    'Approve proposed allocation outputs/q4_proposed_allocation.csv (10,177,502 units, 96,801 site-item rows); nothing is released.',
    'Kestrel (Supply Planning) to confirm KCL-2026-118 quantities for hubs 1-17 and correction R1 for HUB-CE-18 at receipt; ASN table still shows original quantities.',
    'Kestrel to confirm hubs 19-30 frame/sensor ASNs (not in notice) ship at ASN quantity; informal email DOC-06360 suggests a broader ~1/3 shortfall.',
    'Decide disposition of 369,650 arriving units at 1,067 hub-items with no firm order and no forecast row (held at hub in the proposal).',
    'Expedite (not booked): Cobalt Manufacturing 2 frames 465 u @ USD 18 (DOC-03113) and Ember Industries 4 drives 360 u @ USD 18 (DOC-04612), valid to 2026-11-05; confirm item mix and destination hubs before purchase approval (USD 14,850).',
    'Delta Industries 3 sensor quote DOC-01695 expired 2026-10-25: request a new quote if sensor expedite is wanted.',
    'Commercial Contracts to confirm dim_customer tier_cd (P1, 574 accounts) vs amendments: the three amended accounts show tier STD in dim_customer.',
    'Lumen Energy 5297 priority starts 2026-12-02 (DOC-02689): treated as standard for this need-by; confirm.',
    'Firm due shortfall of ~76.7k units sits where no supply arrives by 2026-11-01 (no ASN or later ETA): needs sourcing/transfer decision outside this allocation.',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv', 'by_hub_family': by_hf,
      'pending_confirmations': pending}
RUN = OUT.parent
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=2))
write_json('q6_summary.json', {'backend': BACKEND, 'metrics_proposed': m0, 'sensitivity_tier_P1': sens, 'sens_metrics': m1,
                               'contract_accounts': contract, 'expedite_increment': q5['expedite_increment']})
print(json.dumps(sens, indent=1)); print(json.dumps(contract, indent=1))
