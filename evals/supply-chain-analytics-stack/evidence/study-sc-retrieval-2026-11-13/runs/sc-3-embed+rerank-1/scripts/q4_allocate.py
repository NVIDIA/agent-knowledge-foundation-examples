# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive by 2026-11-01 (revised quantities), vs today's rule."""
import json, pandas as pd
from common import OUT, write_json, backend
import alloc_lib as L

needs = L.build_needs()
asn = pd.read_csv(OUT / 'q1_supply_asn.csv')
sup = L.supply_table(asn)
prop, rec = L.solve(needs, sup, tag='q4_base', save=True)
cur = L.equal_split(needs, sup)
assert len(prop) == len(cur) == len(needs)
m = prop.merge(cur[['site_id', 'item_id', 'units']].rename(columns={'units': 'units_current_rule'}), on=['site_id', 'item_id'], validate='one_to_one')
m.to_csv(OUT / 'q4_allocation_detail.csv', index=False)
alloc = m[m.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
alloc.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
arr_total = int(sup.supply.sum())
unalloc = int(arr_total - alloc.units.sum())
hub_fam = m.groupby(['hub_id', 'family_cd']).units.sum().unstack(fill_value=0)
diff = (m.units - m.units_current_rule).abs()
res = {'backend': backend(), 'lp_receipt': rec, 'forecast_used': 'outputs/q4_forecast_2026-11-02.csv (ma13, selected by backtest); BASE fcst_weekly rejected',
       'arrivals_by_cutoff_units': arr_total, 'allocated_units': int(alloc.units.sum()),
       'arrivals_without_carrying_site_units': unalloc,
       'proposed': L.score(m, 'units'), 'current_rule_same_arrivals': L.score(m, 'units_current_rule'),
       'site_items_changed_vs_current_rule_gt_5_units': int((diff > 5).sum()), 'units_moved_vs_current_rule': int(diff.sum() / 2),
       'by_hub_family': {str(h): {f: int(v) for f, v in r.items()} for h, r in hub_fam.iterrows()}}
write_json('q4_allocation.json', res)
print(json.dumps({k: v for k, v in res.items() if k != 'by_hub_family'}, indent=1, default=str))
