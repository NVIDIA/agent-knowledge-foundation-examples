# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: Package the proposal for review: allocation file (base scenario, arriving units only), hub x family totals,
contract-priority customer status, and pending confirmations. Nothing is approved, booked or released."""
import json

import numpy as np
import pandas as pd

from common import OUT, backend, sql, write_json

BK = backend()
alloc = pd.read_parquet(OUT / 'q4_allocation_detail.parquet')
sites = sql('select site_id, site_cd, hub_id from dim_site')
hubs = sql('select hub_id, hub_cd from dim_hub')
items = sql('select item_id, item_cd, family_cd from dim_item')
cust = sql('select cust_id, cust_nm, tier_cd from dim_customer')
amend = pd.read_csv(OUT / 'q1_contract_amendments.csv')
lines = pd.read_parquet(OUT / 'q1_firm_due_lines.parquet')
stock = pd.read_parquet(OUT / 'q1_stock_usable.parquet')
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')

final = alloc.loc[alloc.units > 0, ['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
final['units'] = final.units.astype(int)
final.to_csv(OUT / 'q6_allocation_proposed.csv', index=False)
bhf = (final.merge(sites, on='site_id').merge(hubs, on='hub_id').merge(items, on='item_id')
       .groupby(['hub_cd', 'family_cd']).units.sum())
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in bhf.groupby(level=0)}

# contract-priority customers: line-level coverage (stock + allocation at the site, priority lines first by req_dt)
avail = alloc[['site_id', 'item_id', 'units']].merge(stock, on=['site_id', 'item_id'], how='outer').fillna(0)
avail['avail'] = avail.units + avail.usable_units
pl = lines[lines.priority].merge(cust, on='cust_id').merge(avail[['site_id', 'item_id', 'avail']],
                                                           on=['site_id', 'item_id'], how='left').fillna({'avail': 0})
pl = pl.sort_values(['site_id', 'item_id', 'req_dt', 'so_id', 'line_no'])
pl['cum'] = pl.groupby(['site_id', 'item_id']).qty_ord.cumsum()
pl['covered'] = np.clip(pl.avail - (pl.cum - pl.qty_ord), 0, pl.qty_ord)
late = asn[~asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).agg(next_eta=('eta_dt', 'min'))
any_in = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).size()
pl = pl.merge(sites[['site_id', 'hub_id']], on='site_id').merge(late, on=['hub_id', 'item_id'], how='left').merge(
    any_in, on=['hub_id', 'item_id'], how='left')
pl['gap'] = pl.qty_ord - pl.covered
pl['gap_cause'] = np.select([pl.gap <= 0, pl['size'].notna(), pl.next_eta.notna()],
                            ['covered', 'arriving supply insufficient', 'inbound arrives after 2026-11-01 (next ETA shown)'],
                            'no inbound ASN for item at hub')
pl['source_of_priority'] = np.where(pl.cust_id.isin(amend.loc[amend.in_force_by_need_by, 'cust_id']),
                                    'contract amendment in force', 'tier P1 in dim_customer')
pl.drop(columns=['size']).to_csv(OUT / 'q6_priority_lines.csv', index=False)
amend_view = pl[pl.source_of_priority == 'contract amendment in force'].groupby('cust_nm').agg(
    lines=('qty_ord', 'size'), units=('qty_ord', 'sum'), covered=('covered', 'sum')).reset_index()
harbor = lines[lines.cust_id.isin(amend.loc[~amend.in_force_by_need_by, 'cust_id'])]
gap_cause = pl.groupby('gap_cause').agg(lines=('gap', 'size'), gap_units=('gap', 'sum')).reset_index()

q5 = json.loads((OUT / 'q5_summary.json').read_text())
q4 = json.loads((OUT / 'q4_allocation_summary.json').read_text())
pending = [
    'Kestrel (KCL-2026-118-R1, 2026-10-25): confirm HUB-CE-18 partial recovery quantities (80%) will ship; if not, '
    'S1 applies (proposal unchanged for firm/priority orders)',
    'Kestrel: confirm 2,031 frame/sensor ASNs at 12 hubs (HUB-*-19..30 group) not listed in KCL-2026-118 are unaffected '
    '(S2 stress shows firm/priority cover unchanged under the proposed rule)',
    'Kestrel: confirm ETAs; a 2-day slip (S3) removes ~1.5M arriving units and adds ~5.5k firm units short',
    'Cobalt Supply 2 frame expedite (DOC-02556, 344 units @ USD 18, valid to 2026-11-05): needs supplier '
    'qualification (not in sourcing table for FRAME), item-level mix and delivery hubs before any purchase decision',
    'Ember Supply 4 drive expedite (DOC-05578, 749 units @ USD 31, valid to 2026-11-05): drive is not affected by the '
    'Kestrel cut; optional for structural drive shortfalls; Ember is not in the sourcing table; needs approval',
    'Delta Industries 3 sensor quote (DOC-00109) expired 2026-10-25: request a re-quote if sensor expedite is wanted',
    f'Hold-at-hub: {q4["unallocated_units_at_hub"]:,} arriving units at {q4["hub_items_without_candidate_site"]} '
    'hub-items with no site demand, forecast or plan line: confirm disposition (cross-hub transfer needs lane data)',
    'Priority firm orders with no arriving supply at their hub (structural): confirm cross-hub transfer or customer '
    'communication with Commercial Contracts',
    'Hub-to-site transit times are not in the data: confirm allocated arrivals reach sites by 2026-11-02',
    'Harbor Retail 3322 amendment is effective 2026-12-02, so treated as standard for this need-by date: confirm',
    'Planner review of forecast for wk 2026-11-02 (quarter-start step; model biased about +6% on past step weeks)',
]
q6 = {'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q6_allocation_proposed.csv',
      'by_hub_family': by_hub_family, 'pending_confirmations': pending}
(OUT / 'q6_answer.json').write_text(json.dumps(q6, indent=2))
write_json('q6_summary.json', {
    'backend': BK, 'rows': len(final), 'units': int(final.units.sum()),
    'priority_lines': len(pl), 'priority_units': int(pl.qty_ord.sum()), 'priority_covered': int(pl.covered.sum()),
    'priority_gap_by_cause': gap_cause.to_dict('records'), 'amendment_customers': amend_view.to_dict('records'),
    'harbor_firm_due_lines': len(harbor), 'harbor_firm_due_units': int(harbor.qty_ord.sum())})
print(len(final), final.units.sum()); print(gap_cause); print(amend_view); print(len(harbor))
