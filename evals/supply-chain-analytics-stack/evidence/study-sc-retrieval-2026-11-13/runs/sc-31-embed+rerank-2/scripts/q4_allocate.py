# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive (base = notice-revised arrivals by 2026-11-01)."""
import json
import pandas as pd
from common import *
from alloc_lp import solve, metrics

alloc, lp, reserve, exp_used, n, arr = solve('base', expedite=False)
alloc[['site_id', 'item_id', 'units']].to_csv(OUT / 'q4_proposed_allocation_base.csv', index=False)
alloc.to_csv(OUT / 'q4_proposed_allocation_base_detail.csv', index=False)
reserve[reserve.reserve > 0].to_csv(OUT / 'q4_hub_reserve_base.csv', index=False)
n.to_csv(OUT / 'q4_site_item_needs.csv', index=False)
cur = pd.read_csv(OUT / 'q2_current_rule_executed_base.csv')
m_new, mm = metrics(alloc, n, 'proposed_lp')
m_cur, mc = metrics(cur, n, 'current_rule_REL_v3_prorated')
sites = q('select site_id, hub_id from dim_site'); hubs = q('select hub_id, hub_cd from dim_hub'); items = q('select item_id, family_cd from dim_item')
bhf = alloc.merge(sites, on='site_id').merge(items, on='item_id').merge(hubs, on='hub_id').groupby(['hub_cd', 'family_cd']).units.sum()
tiers = n[['n1', 'n2', 'n3', 'n4']].sum().astype(int).to_dict()
res = {'backend': lp['solver'] + '; ' + backend(), 'lp': lp, 'tier_need_units_all_site_items': tiers,
       'metrics': [m_new, m_cur], 'by_family_units': alloc.merge(items, on='item_id').groupby('family_cd').units.sum().astype(int).to_dict(),
       'arrivals_by_family': arr.merge(items, on='item_id').groupby('family_cd').qty_expected.sum().astype(int).to_dict(),
       'reserve_by_family': reserve.merge(items, on='item_id').groupby('family_cd').reserve.sum().astype(int).to_dict()}
json.dump(res, open(OUT / 'q4_allocation_summary.json', 'w'), indent=1, default=float)
bhf.reset_index().to_csv(OUT / 'q4_by_hub_family_base.csv', index=False)
print(json.dumps(res, indent=1, default=float))
