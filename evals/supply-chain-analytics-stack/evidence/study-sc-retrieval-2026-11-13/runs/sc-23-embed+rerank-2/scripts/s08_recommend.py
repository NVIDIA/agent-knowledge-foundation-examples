# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the proposal for review: allocation file, by-hub-family totals, priority-account status,
candidate lateral transfers for firm shortfalls the allocation cannot fix (candidates only: nothing is booked)."""
import json
import numpy as np
import pandas as pd
from common import read, OUT, backend, write_json, RUN

det = pd.read_csv(OUT / 'q4_allocation_detail.csv')
alloc = pd.read_csv(OUT / 'q4_allocation_proposed.csv')
hubs = read('dim_hub')[['hub_id', 'hub_cd']]; cust = read('dim_customer')
lines = pd.read_csv(OUT / 'q1_firm_lines.csv')
prio = pd.read_csv(OUT / 'priority_accounts.csv')
q5 = json.load(open(OUT / 'q5_scenarios.json'))
q4 = json.load(open(OUT / 'q4_allocation_summary.json'))

det['avail'] = det.usable_ea + det.units
det['firm_short'] = (det.firm_due - det.avail).clip(lower=0)
# candidate donors: same hub, same item, usable stock beyond the donor's own firm due orders (stock only, not new arrivals)
det['donor_surplus'] = (det.usable_ea - det.firm_due).clip(lower=0)
short = det[det.firm_short > 0][['site_id', 'item_id', 'hub_id', 'family_cd', 'firm_due', 'firm_prio', 'usable_ea', 'units', 'firm_short']]
don = det[det.donor_surplus > 0].groupby(['hub_id', 'item_id']).agg(donor_surplus=('donor_surplus', 'sum'), donors=('site_id', 'size')).reset_index()
short = short.merge(don, on=['hub_id', 'item_id'], how='left').fillna({'donor_surplus': 0, 'donors': 0})
need_hi = short.groupby(['hub_id', 'item_id']).firm_short.transform('sum')
short['transfer_candidate_units'] = np.minimum(short.firm_short, np.floor(short.donor_surplus * short.firm_short / need_hi)).astype(int)
short = short.merge(hubs, on='hub_id')
short.to_csv(OUT / 'q6_firm_short_transfer_candidates.csv', index=False)

# priority accounts
pl = lines[lines.priority].merge(det[['site_id', 'item_id', 'usable_ea', 'units']], on=['site_id', 'item_id'], how='left')
prio_status = []
for r in pl.itertuples():
    s = short[(short.site_id == r.site_id) & (short.item_id == r.item_id)]
    donors = det[(det.hub_id == (s.hub_id.iloc[0] if len(s) else -1)) & (det.item_id == r.item_id) & (det.donor_surplus > 0)]
    prio_status.append(dict(cust_id=r.cust_id, so_id=r.so_id, line_no=r.line_no, site_id=r.site_id, item_id=r.item_id, qty=r.qty_ord,
                            req_dt=r.req_dt, usable_ea=int(r.usable_ea), allocated=int(r.units),
                            short=int(s.firm_short.iloc[0]) if len(s) else 0,
                            same_hub_donor_sites=donors[['site_id', 'donor_surplus']].astype(int).to_dict('records')[:5]))
tier = cust.set_index('cust_id').tier_cd
p1_master = lines[lines.cust_id.map(tier) == 'P1']
hub_fam = alloc.merge(det[['site_id', 'item_id', 'hub_id', 'family_cd']], on=['site_id', 'item_id']).merge(hubs, on='hub_id') \
    .groupby(['hub_cd', 'family_cd']).units.sum()
by_hf = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in hub_fam.groupby(level=0)}
assert sum(sum(v.values()) for v in by_hf.values()) == int(alloc.units.sum())
s4 = next(s for s in q5['scenarios'] if s['scenario'] == 'S4_base_expedite')
s0 = next(s for s in q5['scenarios'] if s['scenario'] == 'S0_base')
pending = [
    'Approve proposed allocation outputs/q4_allocation_proposed.csv (PROPOSED_FOR_REVIEW; supersedes REL plan 2 v3 only after planner approval)',
    'Kestrel Components Ltd: confirm KCL-2026-118 / R1 quantities and that ASN ETAs 2026-10-28..31 still hold (ASN table not updated for revisions)',
    'Kestrel: status of 12 hubs not named in KCL-2026-118 (HUB-xx-19..30): ASN quantities used unchanged',
    'Priority account Keystone Foods 1151: SO 4102 line 1, item 2011 at site 344 short 63 EA (no inbound ASN for hub 14); approve a lateral transfer from a same-hub donor site or customer communication',
    'Commercial: confirm Juniper Labs 4866 has no firm due lines by 2026-11-02 (only P lines and one R line due 2026-11-13); Birch Foods 5694 priority starts 2026-12-02 (not applied)',
    'Master data: dim_customer.tier_cd shows STD for 1151/3683/4866 despite amendments (stale); confirm whether tier P1 in dim_customer carries any contractual priority (not applied here)',
    f"Expedite (not accepted): Cobalt Manufacturing 2 FRAME 763 EA @ USD 18 (valid to 2026-11-05) and Ember Manufacturing 4 DRIVE 600 EA @ USD 40 (valid to 2026-11-05); total USD {s4['expedite_cost_usd']:.0f} covers {s4['expedite_units_to_firm_need']} EA of firm shortfall; need item/hub mix and partial-acceptance confirmation from vendors",
    'Delta Industries 3 SENSOR quote expired 2026-10-25: request re-quote only if sensor shortfall emerges',
    'Demand planning: fcst_weekly BASE is uncorrelated with sales history; confirm it is not to be used; allocation uses history-based forecast (q4_forecast_site_item.csv)',
    f"Hub reserve: {int(q4['lp']['unallocated_hub_units'])} EA of arrivals at hub-items with planning sites exceed 4-week forecast need and are held at hubs, plus arrivals at hub-items with no planning site",
    f"Firm shortfall the allocation cannot fix: {s0['proposed']['firm_short_units']} EA at {s0['proposed']['firm_short_site_items']} site-items (no ASN or ASN after 2026-11-01); same-hub transfer candidates {int(short.transfer_candidate_units.sum())} EA need logistics approval",
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_allocation_proposed.csv', 'by_hub_family': by_hf,
      'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
json.dump(q6, open(RUN / 'answers' / 'q6.json', 'w'), indent=2)
write_json('q6_summary.json', dict(
    backend=backend(), allocation_rows=len(alloc), allocation_units=int(alloc.units.sum()),
    priority_status=prio_status, priority_accounts=prio.to_dict('records'),
    master_P1_tier_firm=dict(lines=len(p1_master), units=int(p1_master.qty_ord.sum()), note='not contract-backed; not prioritised'),
    firm_short_after_proposal=int(short.firm_short.sum()), transfer_candidate_units=int(short.transfer_candidate_units.sum()),
    transfer_candidate_site_items=int((short.transfer_candidate_units > 0).sum()),
    firm_short_by_family=short.groupby('family_cd').firm_short.sum().astype(int).to_dict(),
    transfer_by_family=short.groupby('family_cd').transfer_candidate_units.sum().astype(int).to_dict()))
print(json.dumps(prio_status, indent=1, default=str))
print('short', int(short.firm_short.sum()), 'transfer cand', int(short.transfer_candidate_units.sum()), 'P1 master', len(p1_master), int(p1_master.qty_ord.sum()))
