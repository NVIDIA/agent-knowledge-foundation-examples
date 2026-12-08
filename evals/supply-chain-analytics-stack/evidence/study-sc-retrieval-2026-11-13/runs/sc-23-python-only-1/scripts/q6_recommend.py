# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for review: allocation file (base case S0, confirmed arrivals only), hub x family totals,
priority-customer status, lateral-transfer potential for gaps arrivals cannot reach, pending confirmations."""
import json
import pandas as pd
from common import sql, OUT, backend, write_json
from alloc_lib import site_needs

site = sql('select site_id, site_cd, hub_id from dim_site'); item = sql('select item_id, item_cd, family_cd from dim_item'); hub = sql('select hub_id, hub_cd from dim_hub')
alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
assert list(alloc.columns) == ['site_id', 'item_id', 'units'] and not alloc.duplicated(['site_id', 'item_id']).any()
alloc.to_csv(OUT / 'q6_allocation_proposed.csv', index=False)
bhf = alloc.merge(site, on='site_id').merge(hub, on='hub_id').merge(item, on='item_id').groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in bhf.groupby(level=0)}

stock = pd.read_parquet(OUT / 'q1_usable_stock_site_item.parquet'); firm = pd.read_parquet(OUT / 'q1_firm_due_lines.parquet')
fc = pd.read_parquet(OUT / 'q4_forecast_site_item.parquet')
needs = site_needs(stock, firm, fc.rename(columns={'fcst_wk1': 'fcst'})).merge(site[['site_id', 'hub_id']], on='site_id')
needs = needs.merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
# remaining firm gap after proposal, and same-hub surplus stock (usable stock beyond own firm + wk1 forecast)
needs['firm_gap'] = (needs.need_prio + needs.need_firm - needs.units).clip(lower=0)
needs['surplus'] = (needs.usable_ea - needs.firm_prio - needs.firm_other - needs.fcst).clip(lower=0)
gap = needs[needs.firm_gap > 0].groupby(['hub_id', 'item_id'], as_index=False).firm_gap.sum()
sur = needs.groupby(['hub_id', 'item_id'], as_index=False).surplus.sum()
t = gap.merge(sur, on=['hub_id', 'item_id'], how='left').fillna({'surplus': 0})
t['transferable'] = t[['firm_gap', 'surplus']].min(axis=1)
transfer = dict(firm_gap_units=int(t.firm_gap.sum()), coverable_by_same_hub_surplus=int(t.transferable.sum()), hub_items=len(t),
                rule='surplus = usable stock minus own firm due minus own wk1 forecast; same hub only; not booked')
t.merge(hub, on='hub_id').merge(item, on='item_id').to_csv(OUT / 'q6_transfer_candidates.csv', index=False)

amend = pd.read_csv(OUT / 'q1_priority_amendments.csv')
pf = firm[firm.priority_contract].merge(needs[['site_id', 'item_id', 'usable_ea', 'need_prio', 'units', 'firm_gap']], on=['site_id', 'item_id'], how='left')
pf = pf.merge(site[['site_id', 'site_cd']], on='site_id').merge(item[['item_id', 'item_cd']], on='item_id')
pr = []
for r in pf.itertuples():
    tr = t[(t.hub_id == r.hub_id) & (t.item_id == r.item_id)]
    pr.append(dict(customer=r.cust_nm, so_id=int(r.so_id), line=int(r.line_no), site=r.site_cd, item=r.item_cd, family=r.family_cd, qty=int(r.qty_ord), req_dt=r.req_dt,
                   usable_stock=int(r.usable_ea), net_need_after_stock=int(r.need_prio), allocated=int(r.units), remaining_gap=int(r.firm_gap),
                   same_hub_surplus=int(tr.surplus.iloc[0]) if len(tr) else 0))
q5 = json.load(open(OUT / 'q5_summary.json')); q4 = json.load(open(OUT / 'q4_allocation_summary.json'))
pending = [
    'Kestrel Components (KCL-2026-118 / -R1): confirm whether the 1,964 arriving Kestrel ASNs at hubs 19-30 not listed in the notice ship at full ASN quantity (S1 tests a cut).',
    'Kestrel: confirm ETAs of revised ASNs; the notices revise quantities only (S3 tests a slip of 2026-11-01 ETAs).',
    'Planning: approve replacing the REL plan v3 (plan_id 2), which allocates pre-cut ASN quantities (3.05M units more than will arrive at the cut hub-items); WIP v4 is a draft and was not used.',
    'Commercial Contracts: confirm dim_customer tier for Keystone Foods 1151, Lumen Foods 3683, Juniper Labs 4866 (master shows STD; amendments effective 2026-10-24 make them priority-one). Birch Foods 5694 is effective 2026-12-02, so not prioritised now.',
    'Keystone Foods 1151 (priority-one), SO 4102 line 1 at S0344: 63 units of IT-CAB-02011 (due 2026-10-25, already past due) cannot be covered by arrivals and hub HUB-SE-14 has no surplus stock; needs a cross-hub transfer, a supplier pull-in or customer contact.',
    'Procurement: decision on frame expedite quote DOC-06981 (Cobalt Manufacturing 2, 763 units at USD 18, valid to 2026-11-05) - confirm item mix and delivery hubs; Cobalt is not in the sourcing table for FRAME (qualification check).',
    'Procurement: optional drive quote DOC-00658 (Ember Manufacturing 4, 600 units at USD 40, valid to 2026-11-05) - not related to the Kestrel cut; same item/hub and qualification checks.',
    'Juniper Labs 4866 (priority-one from 2026-10-24) has only tentative (P) lines due by need-by (144 units); if released they become priority firm demand - confirm with Sales.',
    'Sensor quote DOC-07726 (Delta Industries 3) expired 2026-10-25: request a re-quote if sensors are wanted.',
    'Logistics: same-hub lateral transfers for firm gaps the arrivals cannot reach (outputs/q6_transfer_candidates.csv) - not booked.',
    'Demand planning: review fcst_weekly BASE (advisory), which is ~20% above the history-based forecast for 2026-11-02 and misses the 13-week cycle drop.',
]
watch = []
for cid in (4866, 5694):
    sl = sql('select h.so_id, l.line_no, h.status_cd, h.ord_type_cd, l.req_dt, l.item_id, l.qty_ord, h.site_id from so_hdr h join so_line l using(so_id) where h.cust_id=? and l.req_dt<=?', (cid, '2026-11-02'))
    sl = sl.merge(needs[['site_id', 'item_id', 'usable_ea', 'need_firm', 'units', 'firm_gap']], on=['site_id', 'item_id'], how='left')
    watch.append(dict(cust_id=cid, lines=sl.to_dict('records')))
q6 = dict(status='PROPOSED_FOR_REVIEW', allocation_file='outputs/q6_allocation_proposed.csv', by_hub_family=by_hub_family, pending_confirmations=pending)
(OUT / '..' / 'answers').mkdir(exist_ok=True)
(OUT.parent / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=2))
out = dict(backend=backend('cuDF'), allocation_rows=len(alloc), allocated_units=int(alloc.units.sum()), held_at_hub_units=q4['totals']['held_at_hub'],
           arriving_expected=q4['totals']['arriving_expected'], priority_lines=pr, watch_accounts=watch, transfer_potential=transfer,
           base_metrics=q4['metrics'], scenario_table='outputs/q5_scenarios.csv')
write_json('q6_summary.json', out)
print(json.dumps(out, indent=1, default=str))
