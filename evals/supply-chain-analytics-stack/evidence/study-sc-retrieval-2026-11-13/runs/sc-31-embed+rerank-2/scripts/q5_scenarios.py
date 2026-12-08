# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse supply and paid expedite, proposed LP vs current rule on identical assumptions.

Fixed in every case: usable stock (2026-10-26 snapshot), firm due orders, contract priorities, Q4 forecast, tiers.
Changed: arrivals (base | worse) and expedite (none | valid quotes only: FRAME 344 @ $18 DOC-02556,
DRIVE 749 @ $31 DOC-05578; SENSOR quote DOC-00109 expired 2026-10-25 -> excluded).
Current rule = released plan v3 line shares pro-rated to the arriving quantity (it has no expedite mechanism).
"""
import json
import pandas as pd
from common import *
from alloc_lp import solve, metrics, needs

n = needs()
sites = q('select site_id, hub_id from dim_site')
items = q('select item_id, family_cd from dim_item')
plan = q("select site_id, item_id, qty_alloc from alloc_line where plan_id = (select plan_id from alloc_plan where status_cd='REL' order by version desc limit 1)")
plan = plan.merge(sites, on='site_id').merge(items, on='item_id')


def prorate(alloc, arr):
    import numpy as np
    a = alloc.merge(arr[['hub_id', 'item_id', 'qty_expected']], on=['hub_id', 'item_id'], how='left').fillna({'qty_expected': 0})
    tot = a.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    avail = np.minimum(a.qty_expected, tot)
    raw = a.qty_alloc * avail / tot
    a['units'] = np.floor(raw).astype(int)
    a['rem'] = raw - a.units
    short = (avail - a.groupby(['hub_id', 'item_id']).units.transform('sum')).astype(int)
    a['rk'] = a.sort_values(['rem', 'site_id'], ascending=[False, True]).groupby(['hub_id', 'item_id']).cumcount()
    a.loc[a.rk < short, 'units'] += 1
    return a[['site_id', 'item_id', 'units']]


rows, lps = [], []
for scen in ('base', 'worse', 'severe'):
    asn = arrivals(scen)
    arr = asn[asn.in_window].groupby(['hub_id', 'item_id'], as_index=False).qty_expected.sum()
    cur = prorate(plan, arr)
    m, _ = metrics(cur, n, 'current_rule')
    rows.append({'scenario': scen, 'expedite': False, 'arrivals': int(arr.qty_expected.sum()), 'expedite_cost_usd': 0, **m})
    for ex in (False, True):
        alloc, lp, reserve, exp_used, _, _ = solve(scen, ex, n=n)
        alloc[['site_id', 'item_id', 'units']].to_csv(OUT / f'q5_alloc_{lp["tag"]}.csv', index=False)
        if len(exp_used):
            exp_used.to_csv(OUT / f'q5_expedite_use_{lp["tag"]}.csv', index=False)
        m, mm = metrics(alloc, n, 'proposed_lp')
        rows.append({'scenario': scen, 'expedite': ex, 'arrivals': int(arr.qty_expected.sum()),
                     'expedite_units': lp['expedite_units_used'], 'expedite_cost_usd': lp['expedite_cost_usd'], **m})
        lps.append(lp)
tab = pd.DataFrame(rows)
tab.to_csv(OUT / 'q5_scenarios.csv', index=False)
# Marginal value of expedite: firm units closed per $
mv = []
for scen in ('base', 'worse', 'severe'):
    a = tab[(tab.scenario == scen) & (tab.policy == 'proposed_lp') & (~tab.expedite)].iloc[0]
    b = tab[(tab.scenario == scen) & (tab.policy == 'proposed_lp') & (tab.expedite)].iloc[0]
    mv.append({'scenario': scen, 'firm_units_gained': int(b.firm_covered - a.firm_covered), 'cost_usd': float(b.expedite_cost_usd),
               'usd_per_firm_unit_closed': float(b.expedite_cost_usd / max(b.firm_covered - a.firm_covered, 1))})
res = {'backend': lps[0]['solver'] + '; ' + backend(), 'scenarios': tab.to_dict('records'), 'lp_runs': lps, 'expedite_marginal': mv,
       'worse_definition': 'R1 recovery for HUB-CE-18 fails (back to KCL-2026-118 60%) and Kestrel ASNs not named in the notice (hubs 19-30, in window) are cut 40%',
       'severe_definition': 'hypothetical stress: every Kestrel ASN in window delivers 30% of original ASN quantity',
       'excluded_quote': 'DOC-00109 SENSOR 548 @ $18, valid until 2026-10-25 (expired before as-of 2026-10-26)'}
json.dump(res, open(OUT / 'q5_summary.json', 'w'), indent=1, default=float)
cols = ['scenario', 'expedite', 'policy', 'arrivals', 'units_allocated', 'p1_covered', 'firm_covered', 'firm_fill', 'firm_short_sites',
        'req_fill', 'frame_sensor_req_fill', 'frame_sensor_firm_fill', 'frame_sensor_site_fill_p10', 'frame_sensor_sites_below_80pct', 'expedite_cost_usd']
print(tab[cols].to_string())
print(json.dumps(mv, indent=1))
