# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: what to take forward. Validates the proposed allocation file and writes answers/q6.json (PROPOSED_FOR_REVIEW)."""
import json

import numpy as np
import pandas as pd

from common import OUT, RUN, pandas_backend, read, write_json

BACKEND = pandas_backend()


def main():
    alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
    pos = pd.read_csv(OUT / 'q1_site_item_position.csv')
    sup = pd.read_csv(OUT / 'q1_hub_item_supply.csv')
    site, hub, item = read('dim_site'), read('dim_hub'), read('dim_item')
    q4 = json.load(open(OUT / 'q4_allocation.json'))
    q5 = json.load(open(OUT / 'q5_scenarios.json'))
    amend = pd.read_csv(OUT / 'q1_priority_amendments.csv')

    # ---- independent validation of the allocation file ----
    v = {}
    v['columns'] = list(alloc.columns) == ['site_id', 'item_id', 'units']
    v['duplicate_site_item'] = int(alloc.duplicated(['site_id', 'item_id']).sum())
    v['non_positive_or_non_integer'] = int(((alloc.units <= 0) | (alloc.units != alloc.units.round())).sum())
    a = alloc.merge(site[['site_id', 'hub_id']], how='left').merge(item[['item_id', 'family_cd']], how='left')
    v['unknown_site_or_item'] = int(a.hub_id.isna().sum() + a.family_cd.isna().sum())
    hi = a.groupby(['hub_id', 'item_id']).units.sum().rename('alloc').reset_index().merge(sup, how='left')
    v['hub_items_over_supply'] = int((hi.alloc > hi.supply_expected.fillna(0)).sum())
    v['units_allocated'] = int(a.units.sum())
    v['units_arriving'] = int(sup.supply_expected.sum())
    v['units_not_allocated(no site carries item at hub)'] = v['units_arriving'] - v['units_allocated']
    v['passed'] = v['columns'] and v['duplicate_site_item'] == 0 and v['non_positive_or_non_integer'] == 0 \
        and v['unknown_site_or_item'] == 0 and v['hub_items_over_supply'] == 0

    a = a.merge(hub[['hub_id', 'hub_cd']], how='left')
    by_hf = {h: {f: int(u) for f, u in g.groupby('family_cd').units.sum().items()} for h, g in a.groupby('hub_cd')}
    assert sum(sum(d.values()) for d in by_hf.values()) == v['units_allocated']

    # ---- named contract accounts: line-level coverage (priority lines served first at each site-item) ----
    fl = pd.read_csv(OUT / 'q1_firm_lines.csv')
    d = pos[['site_id', 'item_id', 'stock', 'firm_due_priority']].merge(alloc, how='left').fillna({'units': 0})
    d['avail'] = d.stock + d.units
    d['pri_fill'] = np.where(d.firm_due_priority > 0, np.minimum(1, d.avail / d.firm_due_priority.where(d.firm_due_priority > 0, 1)), 1)
    acc = []
    for r in amend.itertuples():
        lines = fl[fl.cust_id == r.cust_id].merge(d[['site_id', 'item_id', 'pri_fill', 'avail']], how='left')
        due = int(lines.qty_ord.sum())
        cov = float((lines.qty_ord * lines.pri_fill.fillna(0)).sum()) if r.applies_by_need_by else None
        acc.append({'cust_id': int(r.cust_id), 'cust_nm': r.cust_nm, 'doc': r.doc, 'effective': r.effective,
                    'master_tier_cd': r.master_tier_cd, 'priority_applied': bool(r.applies_by_need_by),
                    'firm_due_lines': int(len(lines)), 'firm_due_units': due,
                    'projected_covered_units': None if cov is None else round(cov, 1)})

    s0 = next(c for c in q5['cases'] if c['case'] == 'S0_base_notices+expedite')
    pending = [
        'Kestrel Components (KCL-2026-118 / R1): confirm the 2,031 in-time Kestrel ASNs at hubs 19-30 (673,316 units) are unaffected; the notice and correction do not list them',
        'Kestrel: confirm R1 recovery quantities for HUB-CE-18 (750 ASNs) will ship by 2026-11-01',
        'Commercial Contracts: update dim_customer tier for Apex Retail 3254, Cobalt Retail 2672, Keystone Labs 3910 (P1 from 2026-10-24); Harbor Retail 3322 stays standard until 2026-12-02',
        f"Finance/procurement: decide expedite of 344 frame units (Cobalt Supply 2, USD 18, valid to 2026-11-05) and 749 drive units (Ember Supply 4, USD 31, valid to 2026-11-05): USD {s0['expedite_placed']['cost_usd']:,.0f} total, protects {s0['expedite_firm_units_protected(proposed)']:,} firm priority-account units; confirm SKU mix and destination hubs (outputs/q5_expedite_placement_S0_base_notices+expedite.csv)",
        'Sales/customer service: Apex Retail 3254 has 169 units on tentative (P) STD lines due by 2026-11-02 and Cobalt Retail 2672 has 79 firm units due 2026-11-10/11 (after need-by); if Apex lines are released they must be filled first as priority-one',
        'Delta Industries 3 sensor quote (548 units) expired 2026-10-25: re-quote needed before it can be considered',
        f"Logistics: {q5['indicative_redeploy_of_stranded_units']['stranded_units(no site at the hub carries the item)']:,} arriving units sit at hubs where no site carries the item; up to {q5['indicative_redeploy_of_stranded_units']['firm_short_units_same_item_other_hubs_coverable']:,} firm-short units of the same items at other hubs could be covered if inter-hub transfers by 2026-11-02 are feasible (no lane data)",
        'Planning: 76,883 firm-due units sit at site-items whose hub has no ASN arriving by 2026-11-01 (27,773 with an ASN landing 2026-11-02..11-07); needs customer promise-date review or lateral stock transfer, not this allocation',
        'Demand planning: advisory BASE forecast for 2026-11-02 does not track recent sales (site-item correlation ~0); model forecast used instead and should be reviewed',
        'Plan owner: the proposal replaces the equal-split REL plan v3 (built on pre-notice ASN quantities); approval and release are outside this analysis',
    ]
    q6 = {
        'status': 'PROPOSED_FOR_REVIEW',
        'allocation_file': 'outputs/q4_proposed_allocation.csv',
        'by_hub_family': by_hf,
        'pending_confirmations': pending,
        'basis': {'supply': 'ASN eta <= 2026-11-01 with KCL-2026-118 (DOC-05691) and correction R1 (DOC-01483) applied',
                  'rule': 'per hub-item: priority-account firm orders, then other firm orders, then advisory forecast for week 2026-11-02, each net of usable stock; proportional within tier',
                  'lp_certified_tiers': q4['lp_certifies_waterfall_tiers'], 'expedite_included': False},
        'headline': {'proposed': q4['proposed'], 'current_rule_same_supply': q4['current_rule_same_supply']},
        'named_contract_accounts': acc,
        'validation': v,
        'backend': BACKEND,
    }
    (RUN / 'answers').mkdir(exist_ok=True)
    with open(RUN / 'answers' / 'q6.json', 'w') as f:
        json.dump(q6, f, indent=2, default=str)
    write_json('q6_validation.json', {'backend': BACKEND, 'validation': v, 'named_contract_accounts': acc})
    print(json.dumps(v, indent=1), json.dumps(acc, indent=1))


if __name__ == '__main__':
    main()
