# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive by 2026-11-01 (ASNs after KCL-2026-118 + R1).

Decision: units x[site,item] of each arriving hub-item ASN given to stocking sites of that hub
(sites with a planning row for the item). LP (HiGHS via SciPy, CPU control for cuOpt LP), one supply row
per hub-item, lexicographic tier weights:
  1. firm due orders of priority-contract customers (DOC-04408 Keystone 1151, DOC-06192 Lumen 3683,
     DOC-07223 Juniper 4866; Birch 5694 DOC-05282 is effective only 2026-12-02 and is excluded),
  2. other firm due orders (R/STD, req_dt <= 2026-11-02),
  3. advisory forecast for week 2026-11-02 where history supports it (q4_forecast.csv, Ridge),
each net of usable stock (served in the same order); units left after all tiers are spread pro-rata to the
model forecast. Arrays are saved to outputs/lp_q4_base.npz for cuOpt.
"""
import json
import numpy as np
import pandas as pd
from common import load_base, supply, lp_allocate, current_rule, evaluate, OUT, LP_BACKEND, PD_BACKEND, PRIORITY_CUST

si, site, item, hub = load_base()
sup = supply('base')
alloc, info = lp_allocate(si, sup, tag='q4_base')
cur = current_rule(si, sup)

# independent checks
chk = alloc.merge(site[['site_id', 'hub_id']], on='site_id').groupby(['hub_id', 'item_id']).units.sum().reset_index()
chk = sup.merge(chk, on=['hub_id', 'item_id'], how='left').fillna({'units': 0})
no_sites = chk[chk.units == 0]
has_sites = si.groupby(['hub_id', 'item_id']).size().rename('n').reset_index()
chk = chk.merge(has_sites, on=['hub_id', 'item_id'], how='left').fillna({'n': 0})
checks = {'nonnegative_integer': bool((alloc.units >= 0).all() and np.issubdtype(alloc.units.dtype, np.integer)),
          'no_hub_item_over_allocated': bool((chk.units <= chk.supply).all()),
          'hub_items_fully_allocated': int(((chk.units == chk.supply) & (chk.n > 0)).sum()),
          'hub_items_with_stocking_sites': int((chk.n > 0).sum()),
          'arriving_hub_items_with_no_stocking_site': int((chk.n == 0).sum()),
          'units_unassignable_no_stocking_site': int(chk[chk.n == 0].supply.sum()),
          'site_item_keys_unique': bool(not alloc.duplicated(['site_id', 'item_id']).any())}
assert checks['no_hub_item_over_allocated'] and checks['site_item_keys_unique']

d_lp, m_lp = evaluate(si, alloc, sup)
d_cur, m_cur = evaluate(si, cur, sup)
out = alloc[alloc.units > 0].sort_values(['site_id', 'item_id'])
out.to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
chk[chk.n == 0].to_csv(OUT / 'q4_unassignable_hub_items.csv', index=False)

hf = out.merge(site[['site_id', 'hub_id']], on='site_id').merge(hub[['hub_id', 'hub_cd']], on='hub_id') \
        .merge(item[['item_id', 'family_cd']], on='item_id').groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in hf.groupby(level=0)}

def fam(d):
    g = d.groupby('family_cd').agg(firm=('firm', 'sum'), short=('short_firm', 'sum'), fcst=('fcst_used', lambda s: np.ceil(s).sum()), fcst_cov=('cov_fcst', 'sum'))
    g['firm_fill'] = (1 - g.short / g.firm).round(4); g['fcst_cover'] = (g.fcst_cov / g.fcst).round(4)
    return g
famc = pd.concat({'current_rule': fam(d_cur), 'proposed_lp': fam(d_lp)}, axis=1)
famc.to_csv(OUT / 'q4_family_comparison.csv')
site_diff = d_lp[['site_id', 'item_id', 'units', 'short_firm']].merge(d_cur[['site_id', 'item_id', 'units', 'short_firm']],
                                                                       on=['site_id', 'item_id'], suffixes=('_lp', '_cur'))
material = int((abs(site_diff.units_lp - site_diff.units_cur) >= 5).sum())
prio = d_lp[d_lp.firm_prio > 0][['site_id', 'item_id', 'family_cd', 'firm_prio', 'usable_ea', 'units', 'short_prio']]
res = {'backend': f'{LP_BACKEND}; {PD_BACKEND}', 'scenario': 'base: KCL-2026-118 + R1, ASN eta <= 2026-11-01',
       'priority_customers': PRIORITY_CUST, 'lp': info, 'checks': checks,
       'proposed': m_lp, 'current_rule_same_supply': m_cur,
       'site_items_material_difference_ge5_units': material,
       'priority_lines_after_lp': prio.to_dict('records'),
       'by_hub_family': by_hub_family, 'allocation_file': 'outputs/q4_allocation_proposed.csv', 'allocation_rows': int(len(out))}
json.dump(res, open(OUT / 'q4_allocation.json', 'w'), indent=1, default=int)
print(json.dumps({k: v for k, v in res.items() if k != 'by_hub_family'}, indent=1, default=int)); print(famc)
