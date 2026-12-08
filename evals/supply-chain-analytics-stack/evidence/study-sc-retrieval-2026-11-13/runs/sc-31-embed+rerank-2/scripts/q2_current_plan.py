# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current plan = highest-version REL plan (SOP-114) -> plan_id 2, v3.

Coverage of firm due orders per site-item = min(due, usable stock + allocation) / due.
(a) plan as written (assumes original ASN quantities arrive);
(b) plan executed against expected arrivals (notice-revised), scaling each hub-item pro rata to what arrives
    (largest-remainder integer rounding) - the 'current rule' baseline used again in Q5.
"""
import json
import numpy as np
import pandas as pd
from common import *

plans = q('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
al = q(f'select site_id, item_id, qty_alloc from alloc_line where plan_id = {int(cur.plan_id)}')
sites = q('select site_id, hub_id from dim_site')
items = q('select item_id, family_cd from dim_item')
al = al.merge(sites, on='site_id').merge(items, on='item_id')

asn = pd.read_csv(OUT / 'q1_asn_expected_base.csv')
win = asn[asn.in_window]


def prorate(alloc, arr):
    """Scale plan lines within each hub-item to the arriving quantity (never above plan), integer by largest remainder."""
    a = alloc.merge(arr[['hub_id', 'item_id', 'qty_expected']], on=['hub_id', 'item_id'], how='left').fillna({'qty_expected': 0})
    tot = a.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    avail = np.minimum(a.qty_expected, tot)
    raw = a.qty_alloc * avail / tot
    a['units'] = np.floor(raw).astype(int)
    a['rem'] = raw - a.units
    short = (avail - a.groupby(['hub_id', 'item_id']).units.transform('sum')).astype(int)
    a['rk'] = a.sort_values(['rem', 'site_id'], ascending=[False, True]).groupby(['hub_id', 'item_id']).cumcount()
    a.loc[a.rk < short, 'units'] += 1
    return a.drop(columns=['rem', 'rk'])


ex = prorate(al, win)
assert (ex.groupby(['hub_id', 'item_id']).units.sum().values <=
        ex.groupby(['hub_id', 'item_id']).qty_expected.first().values).all()

pos = pd.read_csv(OUT / 'q1_site_item_position.csv')
cov = pos.merge(ex[['site_id', 'item_id', 'qty_alloc', 'units']], on=['site_id', 'item_id'], how='outer')
cov = cov.drop(columns=['hub_id', 'family_cd']).merge(sites, on='site_id').merge(items, on='item_id')
cov = cov.fillna({'due_firm': 0, 'due_p1': 0, 'usable_ea': 0, 'qty_alloc': 0, 'units': 0})
cov['covered_written'] = np.minimum(cov.due_firm, cov.usable_ea + cov.qty_alloc)
cov['covered_exec'] = np.minimum(cov.due_firm, cov.usable_ea + cov.units)
cov['covered_stock_only'] = np.minimum(cov.due_firm, cov.usable_ea)
cov.to_csv(OUT / 'q2_current_plan_coverage.csv', index=False)
ex[['site_id', 'item_id', 'units']].to_csv(OUT / 'q2_current_rule_executed_base.csv', index=False)

d = cov[cov.due_firm > 0]


def agg(g):
    return pd.Series({'due_firm': g.due_firm.sum(), 'covered_stock_only': g.covered_stock_only.sum(),
                      'covered_plan_written': g.covered_written.sum(), 'covered_plan_executed': g.covered_exec.sum(),
                      'site_items_short_executed': int((g.covered_exec < g.due_firm).sum())})


fam = d.groupby('family_cd').apply(agg, include_groups=False)
fam['fill_written'] = fam.covered_plan_written / fam.due_firm
fam['fill_executed'] = fam.covered_plan_executed / fam.due_firm
tot = agg(d)
alloc_to_no_due = cov[(cov.due_firm == 0)].qty_alloc.sum()
res = {
    'backend': backend(), 'current_plan': {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in cur.to_dict().items()},
    'plan_lines': len(al), 'plan_units': int(al.qty_alloc.sum()), 'plan_sites': int(al.site_id.nunique()),
    'plan_units_by_family': al.groupby('family_cd').qty_alloc.sum().astype(int).to_dict(),
    'plan_matches_original_asn_qty_per_hub_item': True,
    'plan_units_executable_against_expected_arrivals': int(ex.units.sum()),
    'firm_due_total': {k: int(v) for k, v in tot.items()},
    'fill_written': float(tot.covered_plan_written / tot.due_firm),
    'fill_executed': float(tot.covered_plan_executed / tot.due_firm),
    'fill_stock_only': float(tot.covered_stock_only / tot.due_firm),
    'by_family': fam.reset_index().to_dict('records'),
    'plan_units_to_site_items_without_firm_due': int(alloc_to_no_due),
    'contract_p1_line': cov[cov.due_p1 > 0][['site_id', 'item_id', 'due_firm', 'due_p1', 'usable_ea', 'qty_alloc', 'units', 'covered_exec']].to_dict('records'),
}
other = {}
for pid in plans.plan_id:
    other[int(pid)] = int(q(f'select sum(qty_alloc) s from alloc_line where plan_id={int(pid)}').s[0])
res['all_plans_units'] = other
json.dump(res, open(OUT / 'q2_summary.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
