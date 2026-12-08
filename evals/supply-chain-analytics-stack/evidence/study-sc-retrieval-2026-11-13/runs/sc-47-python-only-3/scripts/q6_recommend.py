# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the proposal for review: allocation file, hub x family totals, contract-priority customer status,
lateral-stock options for priority shortfalls that arriving supply cannot reach, and pending confirmations."""
import json
import shutil

import pandas as pd

from alloc_lib import evaluate, load_base
from common import OUT, RUN, backend, con, q, write_json

c = con()
cust = q('select cust_id, cust_nm, tier_cd, home_site_id from dim_customer', c)
hub = q('select hub_id, hub_cd from dim_hub', c)
site = q('select site_id, site_cd, hub_id from dim_site', c)
d = load_base()
prop = pd.read_parquet(OUT / 'q4_allocation_detail.parquet')
alloc = pd.read_csv(OUT / 'q4_allocation_proposed.csv')
final = OUT / 'q6_allocation_proposed.csv'
shutil.copyfile(OUT / 'q4_allocation_proposed.csv', final)

ev, e = evaluate(d, prop)
firm_lines = pd.read_parquet(OUT / 'q1_firm_lines.parquet')
pl = firm_lines[firm_lines.contract_priority].merge(cust[['cust_id', 'cust_nm']], on='cust_id').merge(
    e[['site_id', 'item_id', 'family_cd', 'hub_id', 'usable_ea', 'units', 'covered_prio']], on=['site_id', 'item_id'], how='left')
pl['short'] = pl.qty_ord - pl.covered_prio.clip(upper=pl.qty_ord)
# arriving supply for that hub-item?
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
nxt = asn.groupby(['hub_id', 'item_id']).agg(next_eta=('eta_dt', 'min'), by_cutoff_ea=('qty_rev', lambda s: s[asn.loc[s.index, 'by_cutoff']].sum())).reset_index()
pl = pl.merge(nxt, on=['hub_id', 'item_id'], how='left')
# lateral options: same-hub sites with usable stock above their own firm due + next-week forecast need (not executed)
opts = []
for r in pl[pl.short > 0].itertuples():
    o = e[(e.hub_id == r.hub_id) & (e.item_id == r.item_id) & (e.site_id != r.site_id)].copy()
    o['surplus_after_firm'] = (o.usable_ea - o.firm_ea).clip(lower=0)
    o = o[o.surplus_after_firm > 0].sort_values('surplus_after_firm', ascending=False)
    opts.append(dict(cust_nm=r.cust_nm, site_id=int(r.site_id), item_id=int(r.item_id), short=int(r.short),
                     same_hub_sites_with_surplus=int(len(o)), same_hub_surplus_ea=int(o.surplus_after_firm.sum()),
                     top_donors=o.head(3)[['site_id', 'surplus_after_firm']].astype(int).to_dict('records')))
pl.to_csv(OUT / 'q6_priority_customer_lines.csv', index=False)

by_hf = prop.merge(hub, on='hub_id').groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in by_hf.groupby(level=0)}
assert sum(sum(v.values()) for v in by_hub_family.values()) == int(alloc.units.sum())
assert list(alloc.columns) == ['site_id', 'item_id', 'units']

scen = pd.read_csv(OUT / 'q5_scenarios.csv')
pending = [
    'Kestrel Components (KCL-2026-118): confirm quantities for the 4,545 Kestrel ASNs the notice does not list (all at hubs HUB-NE-19..HUB-CE-30, ETAs 2026-10-28..11-07; 2,116 of them arrive by the cutoff). Base case keeps their ASN quantities; S2/S3 test the same 40% cut.',
    'Kestrel Components: confirm that the R1 partial recovery for HUB-CE-18 (DOC-02853, ~80% of original) will ship as stated (S1 tests failure).',
    'Supply planning: confirm Kestrel receipts with ETA 2026-11-01 will be received and put away in time for 2026-11-02 need-by (S3 tests slip).',
    'Commercial Contracts: confirm priority-one status for Harbor Retail 137, Ember Retail 2445 and Ember Labs 1640 (amendments effective 2026-10-24; master data dim_customer.tier_cd still shows P2/P2/STD) and that Harbor Health 1313 is NOT priority until 2026-12-02.',
    'Contract-priority firm lines that arriving supply cannot reach (no ASN for that hub-item by cutoff): Harbor Retail 137 site 534 item 888 (11 units) and Ember Retail 2445 site 1225 item 904 (68 units). Need a decision on a same-hub stock transfer or the frame expedite; neither is booked.',
    'Expedite (frame, Cobalt Supply 2, DOC-07509, 445 units x USD 24 = USD 10,680, valid to 2026-11-05): confirm delivery hub, item mix and arrival by 2026-11-01; Cobalt Supply 2 is not in the FRAME sourcing table (qualification). If sent to HUB-NE-25 it would also cover Ember Retail 2445 68-unit priority shortfall (q5 scenario run); splitting 11 units to HUB-CE-24 would cover Harbor Retail 137. Not approved or booked.',
    'Expedite (drive, Ember Manufacturing 4, DOC-05942, 365 units x USD 24 = USD 8,760, valid to 2026-11-05): DRIVE is not a Kestrel family; optional spend on unrelated no-ASN shortfalls; confirm hub/item if wanted. Not approved or booked.',
    'Sensor expedite quote (DOC-01889, Delta Industries 3) expired 2026-10-25: a fresh quote is needed if wanted; not used.',
    'Master data: 1,010 hub-items (345,084 revised units) arrive by the cutoff at hubs where no site carries the item (no forecast row); they are left at the hub, unallocated, pending planner direction.',
    'Planner review: the proposed rule changes 92,527 site-item rows by >=5 units vs the current equal-split rule (2.21M units moved, mostly the post-forecast remainder); confirm the remainder rule (pro-rata to next-week forecast) or keep the current split for tier-4 units.',
]
out = {
    'status': 'PROPOSED_FOR_REVIEW',
    'allocation_file': 'outputs/q6_allocation_proposed.csv',
    'by_hub_family': by_hub_family,
    'pending_confirmations': pending,
    'basis': {
        'supply': 'asn ETA<=2026-11-01, Kestrel quantities from KCL-2026-118 (DOC-06881) as corrected by R1 (DOC-02853)',
        'demand': 'firm = so_hdr R/STD with req_dt<=2026-11-02 (SOP-114, DOC-06788); forecast advisory (q4_forecast)',
        'priority': 'contract amendments DOC-01407, DOC-01685, DOC-04571 (effective 2026-10-24); DOC-02553 not effective',
        'rule': 'per hub-item: contract-priority firm net need > other firm net need > next-week forecast net need > remainder pro-rata to forecast',
        'lp_certificate': 'HiGHS optimal, objective equal to waterfall (outputs/q4_allocation.json)',
    },
    'coverage_proposed': ev,
    'expedite_options_not_booked': scen[(scen.scenario == 'S0_base_formal_notices') & (scen.rule == 'proposed_waterfall')][
        ['expedite', 'cost_usd', 'firm_units_gained_vs_no_expedite', 'prio_covered']].to_dict('records'),
    'backend': backend(),
}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(out, indent=2, default=int))
write_json('q6_summary.json', dict(backend=backend(), priority_lines=pl.to_dict('records'), lateral_options=opts, coverage=ev,
                                   allocation_rows=len(alloc), allocation_units=int(alloc.units.sum())))
print(pl[['cust_nm', 'site_id', 'item_id', 'family_cd', 'hub_id', 'qty_ord', 'req_dt', 'usable_ea', 'units', 'covered_prio', 'short', 'next_eta', 'by_cutoff_ea']])
print(json.dumps(opts, indent=1)); print(ev, len(alloc))
