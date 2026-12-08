# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the proposal for review: allocation file, hub x family totals, P1 contract customers, residual
structural shortfalls and where same-hub usable stock could cover them (information only, not proposed moves)."""
import hashlib
import json

import numpy as np
import pandas as pd

from alloc_model import evaluate, load_static, supply
from common import OUT, backend, q, read, write_json

static = load_static()
alloc = read('q4_allocation_proposed.csv')
detail = read('q4_allocation_proposed_detail.csv')
hubs = q('select hub_id, hub_cd from dim_hub')
cust = q('select cust_id, cust_nm, tier_cd from dim_customer')
hs, _ = supply({})

# independent re-check of the file against supply
chk = alloc.merge(static['sites'], on='site_id').groupby(['hub_id', 'item_id']).units.sum().reset_index().merge(hs, on=['hub_id', 'item_id'], how='left')
file_checks = {'rows': len(alloc), 'duplicate_keys': int(alloc.duplicated(['site_id', 'item_id']).sum()),
               'negative_units': int((alloc.units < 0).sum()), 'hub_items_over_supply': int((chk.units > chk.S).sum()),
               'hub_items_without_supply': int(chk.S.isna().sum()), 'units': int(alloc.units.sum()),
               'arriving_units': int(hs.S.sum()), 'held_at_hub_no_demand_signal': int(hs.S.sum() - alloc.units.sum())}

by = alloc.merge(static['sites'], on='site_id').merge(static['items'], on='item_id').merge(hubs, on='hub_id')
bhf = by.groupby(['hub_cd', 'family_cd']).units.sum().unstack(fill_value=0)
by_hub_family = {h: {f: int(v) for f, v in r.items()} for h, r in bhf.iterrows()}

# P1 customers: line-level fill using site-item coverage (P1 lines share the site-item P1 pool pro-rata)
firm = read('q1_firm_orders.csv')
n = static['needs'].merge(alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
n['p1_cov'] = np.minimum(n.firm_p1, n.usable_ea + n.units)
n['p1_fill'] = np.where(n.firm_p1 > 0, n.p1_cov / n.firm_p1.replace(0, np.nan), np.nan)
p1 = firm[firm.effective_tier == 'P1'].merge(n[['site_id', 'item_id', 'p1_fill', 'hub_id']], on=['site_id', 'item_id'], how='left')
p1['covered'] = p1.qty_ord * p1.p1_fill
amended = p1[p1.tier_source == 'contract amendment']
p1_cust = p1.groupby(['cust_id', 'cust_nm', 'tier_source']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum'), covered=('covered', 'sum')).reset_index()
p1_cust['short'] = p1_cust.units - p1_cust.covered
p1_cust.sort_values('short', ascending=False).to_csv(OUT / 'q6_p1_customers.csv', index=False)
iris = firm[firm.cust_nm == 'Iris Health 5652']

# residual firm shortfalls and same-hub usable stock above that site's own firm + need-by-week forecast
n['firm_short'] = (n.firm_p1 + n.firm_other - np.minimum(n.firm_p1 + n.firm_other, n.usable_ea + n.units))
n['p1_short'] = n.firm_p1 - n.p1_cov
n['spare_stock'] = (n.usable_ea - n.firm_p1 - n.firm_other - n.fc_wk1).clip(lower=0)
spare = n.groupby(['hub_id', 'item_id']).spare_stock.sum().rename('same_hub_spare')
res = n[n.firm_short > 0].merge(spare.reset_index(), on=['hub_id', 'item_id'], how='left')
res['spare_minus_own'] = res.same_hub_spare - res.spare_stock
res['coverable_by_same_hub_stock'] = np.minimum(res.firm_short, res.spare_minus_own.clip(lower=0))
res[['site_id', 'item_id', 'hub_id', 'family_cd', 'firm_p1', 'firm_other', 'usable_ea', 'units', 'firm_short', 'p1_short',
     'spare_minus_own', 'coverable_by_same_hub_stock']].to_csv(OUT / 'q6_residual_shortfalls.csv', index=False)

scen = pd.read_csv(OUT / 'q5_scenarios.csv')
pending = [
    'Kestrel Components: confirm that the 2,040 ASNs (666,166 units, hubs 19-30) not named in KCL-2026-118 ship at full quantity; the informal e-mail DOC-03750 said "roughly a third" short on frames and sensors (scenario W2 tests a 40% cut).',
    'Kestrel Components: confirm KCL-2026-118-R1 (DOC-02619) partial recovery for HUB-CE-18 (80% instead of 60%) holds (scenario W1 tests reversal).',
    'Commercial Contracts / master data: dim_customer still shows STD for Lumen Energy 4430, Cobalt Energy 5442 and Cobalt Retail 2005, which are P1 from 2026-10-24 (DOC-02910, DOC-05638, DOC-05792); confirm and update tier_cd. Iris Health 5652 becomes P1 only on 2026-12-02 (DOC-06113) and is treated as STD here.',
    'Supply planning: 7,435 P1 and 74,590 total firm due units sit at site-items whose hub has no inbound for that item by 2026-11-01; they cannot be met by this allocation. Decide on lateral transfers (see outputs/q6_residual_shortfalls.csv) or customer communication.',
    'Expedite (not booked): Cobalt Supply 2 frames (DOC-01531, 517 @ USD 40) and Ember Manufacturing 4 drives (DOC-02167, 660 @ USD 24) are valid to 2026-11-05; confirm destination hub/item split, that these suppliers (absent from the sourcing table) are approved, and the budget owner. Delta Industries 3 sensor quote (DOC-04007) expired 2026-10-25 and needs a re-quote.',
    'Planning: 985 arriving hub-items (339,965 units) have no site with sales history, forecast or firm orders in that hub; held at hub unassigned pending review of the ASN routing.',
    'Demand planning: BASE forecast (fcst_weekly) differs from the backtested 4-week moving average by ~55% WAPE on history-supported series and puts 375,449 units on 4,131 series with no sales in 8 weeks; confirm the forecast basis. Treatment of P2 tier is undocumented; treated as standard.',
    'Released plan v3 (plan 2) was built on pre-notice ASN quantities; the WIP v4 draft (plan 3) is not approved and was not used.',
]
write_json('q6_summary.json', {
    'backend': backend(), 'file_checks': file_checks, 'p1_customers_total': p1_cust[['units', 'covered', 'short']].sum().to_dict(),
    'amended_p1_customers': p1_cust[p1_cust.tier_source == 'contract amendment'].to_dict('records'),
    'iris_health_firm_lines_due': iris[['so_id', 'line_no', 'site_id', 'item_id', 'qty_ord', 'req_dt']].to_dict('records'),
    'p1_short_units': float(p1_cust.short.sum()), 'p1_customers_with_short': int((p1_cust.short > 0.5).sum()), 'p1_customers': len(p1_cust),
    'residual_firm_short': float(res.firm_short.sum()), 'residual_p1_short': float(res.p1_short.sum()),
    'residual_coverable_by_same_hub_spare_stock': float(res.coverable_by_same_hub_stock.sum()),
    'residual_p1_coverable_by_same_hub_spare_stock': float(np.minimum(res.p1_short, res.spare_minus_own.clip(lower=0)).sum()),
    'scenario_table': scen.to_dict('records'), 'pending_confirmations': pending,
})
write_json('../answers/q6.json', {
    'status': 'PROPOSED_FOR_REVIEW',
    'allocation_file': 'outputs/q4_allocation_proposed.csv',
    'allocation_sha256': hashlib.sha256(open(OUT / 'q4_allocation_proposed.csv', 'rb').read()).hexdigest(),
    'by_hub_family': by_hub_family,
    'pending_confirmations': pending,
})
print(json.dumps(file_checks), p1_cust[['units', 'covered', 'short']].sum(), p1_cust[p1_cust.tier_source == 'contract amendment'], iris, res[['firm_short', 'p1_short', 'coverable_by_same_hub_stock']].sum(), sep='\n')
