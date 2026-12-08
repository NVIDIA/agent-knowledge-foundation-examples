# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: what to take forward. Priority-customer coverage under the proposal, final JSON for review."""
import json
import numpy as np
import pandas as pd
from common import *
from alloc_core import *

d = load_core()
alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
detail = pd.read_csv(OUT / 'q4_proposed_allocation_detail.csv')
s4 = json.loads((OUT / 'q4_allocation_summary.json').read_text())
s5 = json.loads((OUT / 'q5_summary.json').read_text())
# deliverable checks
assert list(alloc.columns) == ['site_id', 'item_id', 'units'] and not alloc.duplicated(['site_id', 'item_id']).any()
assert (alloc.units > 0).all() and alloc.units.dtype.kind == 'i'
asn = d['asn']
sup = asn[asn.arrives_by].groupby(['hub_id', 'item_id']).qty_expected.sum()
chk = alloc.merge(d['site'][['site_id', 'hub_id']]).groupby(['hub_id', 'item_id']).units.sum()
assert (chk <= sup.reindex(chk.index)).all(), 'allocation exceeds expected arrivals'

# priority customers: allocate each site-item's available units (stock + proposal) to priority lines by req_dt
f = d['firm'].merge(d['cust'][['cust_id', 'cust_nm']])
avail = d['stock'].merge(alloc, on=['site_id', 'item_id'], how='outer').fillna(0)
avail['avail'] = avail.usable_ea + avail.units
f = f.merge(avail[['site_id', 'item_id', 'avail']], on=['site_id', 'item_id'], how='left').fillna({'avail': 0})
f = f.sort_values(['site_id', 'item_id', 'priority', 'req_dt', 'so_id', 'line_no'], ascending=[True, True, False, True, True, True])
f['cum_before'] = f.groupby(['site_id', 'item_id']).qty_ord.cumsum() - f.qty_ord
f['filled'] = (f.avail - f.cum_before).clip(lower=0, upper=f.qty_ord)
pc = f[f.priority].groupby(['cust_id', 'cust_nm', 'priority_src'], as_index=False).agg(lines=('qty_ord', 'size'), ordered=('qty_ord', 'sum'), filled=('filled', 'sum'))
pc['short'] = pc.ordered - pc.filled
am = pc[pc.priority_src == 'contract amendment']
amend_lines = f[f.priority_src == 'contract amendment'][['so_id', 'line_no', 'cust_nm', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'avail', 'filled']]
# why are priority lines short: no supply at hub for that item by 11-01
gap = pd.read_csv(OUT / 'q5_structural_gap.csv')
short_lines = f[f.priority & (f.filled < f.qty_ord)].merge(gap[['site_id', 'item_id', 'late_qty', 'first_late_eta']], on=['site_id', 'item_id'], how='left')
write_csv('q6_priority_customers.csv', pc.sort_values('short', ascending=False))
write_csv('q6_amendment_customer_lines.csv', amend_lines)
write_csv('q6_priority_short_lines.csv', short_lines[['so_id', 'line_no', 'cust_nm', 'priority_src', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'filled', 'late_qty', 'first_late_eta']])

hf = detail.groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {fm: int(hf[h][fm]) for fm in hf[h].index} for h in sorted(hf.index.get_level_values(0).unique())}
assert sum(sum(v.values()) for v in by_hub_family.values()) == int(alloc.units.sum())
exp = {e['quote']: e for e in s5['expedite']}
pending = [
    'Kestrel Components: confirm quantities for 2,040 Kestrel ASNs arriving by 2026-11-01 that KCL-2026-118 does not revise (planned at ASN qty)',
    'Kestrel Components: confirm KCL-2026-118-R1 partial-recovery quantities at HUB-CE-18 (750 ASNs, ~80% of ASN)',
    'Commercial Contracts: confirm priority-one status of Lumen Energy 4430, Cobalt Energy 5442, Cobalt Retail 2005 (dim_customer.tier_cd still STD); Iris Health 5652 excluded (effective 2026-12-02)',
    f"Planning: approve expedite of 517 FRAME units from Cobalt Supply 2 (DOC-01531, USD {exp['DOC-01531']['cost_usd']:,.0f}, valid to 2026-11-05) - supplier not in sourcing for FRAME; confirm SKU/hub mix",
    f"Planning: approve expedite of 660 DRIVE units from Ember Manufacturing 4 (DOC-02167, USD {exp['DOC-02167']['cost_usd']:,.0f}, valid to 2026-11-05) - supplier not in sourcing for DRIVE; confirm SKU/hub mix",
    'Delta Industries 3 sensor quote DOC-04007 expired 2026-10-25: request a fresh quote if sensor expedite is wanted',
    f"Hub operations: {s4['held_at_hub_units_no_site_carries_item']:,} arriving units at {s4['held_hub_items']} hub-items have no site in the hub carrying the item - hold at hub pending disposition",
    f"Planning: {s5['structural_gap_context']['structural_firm_gap_units']:,.0f} firm-due units ({s5['structural_gap_context']['of_which_priority']:,.0f} priority) have no supply arriving at their hub by 2026-11-01 - review lateral transfers / late ASNs; not solvable by this allocation",
    'Demand planning: BASE forecast (fcst_weekly) is unvalidated and ~13% above the backtested model in week 2026-11-02, and far above recent sales on 9,064 phase-out series; review before using it',
    'Allocation owner: approve, amend or reject outputs/q4_proposed_allocation.csv; no plan has been released or booked',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_proposed_allocation.csv', 'by_hub_family': by_hub_family,
      'pending_confirmations': pending}
(RUN / 'answers').mkdir(exist_ok=True)
(RUN / 'answers' / 'q6.json').write_text(json.dumps(q6, indent=2))
write_json('q6_summary.json', {'allocation_rows': int(len(alloc)), 'allocation_units': int(alloc.units.sum()),
                               'priority_customers': int(len(pc)), 'priority_customers_fully_filled': int((pc.short == 0).sum()),
                               'priority_units_ordered': float(pc.ordered.sum()), 'priority_units_short': float(pc.short.sum()),
                               'amendment_customers': am.to_dict('records'),
                               'priority_short_lines': int(len(short_lines)),
                               'priority_short_lines_with_late_asn': int(short_lines.late_qty.notna().sum())})
print(pc.short.sum(), (pc.short == 0).sum(), len(pc)); print(am.to_string()); print(amend_lines.to_string())
