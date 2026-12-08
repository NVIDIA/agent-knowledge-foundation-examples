# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current plan = highest version with status REL (SOP-114).
Coverage of firm due orders (Q1) by usable stock + plan allocation, nominal and as-realizable after the supplier cut."""
import numpy as np
import pandas as pd
from common import *

BK = backend('df')
plan = read('alloc_plan'); al = read('alloc_line')
rel = plan[plan.status_cd == 'REL'].sort_values('version').iloc[-1]
cur = al[al.plan_id == rel.plan_id].copy()
site = read('dim_site'); item = read('dim_item')
cur = cur.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
assert not cur.duplicated(['site_id', 'item_id']).any()

sup = rd('q1_supply_hub_item.csv')
hi = cur.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum().merge(sup, on=['hub_id', 'item_id'], how='outer', indicator=True)
recon = dict(
    plan_hub_items=int((hi._merge != 'right_only').sum()),
    plan_equals_original_asn=int((hi.qty_alloc == hi.asn_qty).sum()),
    plan_equals_expected=int((hi.qty_alloc == hi.expected_qty).sum()),
    supply_hub_items_without_plan=int((hi._merge == 'right_only').sum()),
    supply_units_without_plan=int(hi.loc[hi._merge == 'right_only', 'expected_qty'].sum()),
    plan_hub_items_without_supply=int((hi._merge == 'left_only').sum()),
)
# Realizable version of today's rule: each site keeps its plan share of what actually arrives (largest-remainder integer rounding)
def scale(g):
    tot = g.qty_alloc.sum(); s = g.expected_qty.iloc[0]
    if tot == 0 or s == 0:
        return pd.Series(0, index=g.index)
    raw = g.qty_alloc * min(1.0, s / tot)
    fl = np.floor(raw).astype(int); rem = int(round(raw.sum())) - fl.sum()
    order = (raw - fl).sort_values(ascending=False).index[:max(rem, 0)]
    fl.loc[order] += 1
    return fl
cur = cur.merge(sup, on=['hub_id', 'item_id'], how='left').fillna({'expected_qty': 0, 'asn_qty': 0})
cur['alloc_realizable'] = cur.groupby(['hub_id', 'item_id'], group_keys=False)[['qty_alloc', 'expected_qty']].apply(scale)

pos = rd('q1_site_item_position.csv')
df = pos.merge(cur[['site_id', 'item_id', 'qty_alloc', 'alloc_realizable']], on=['site_id', 'item_id'], how='outer')
df = df.drop(columns=['hub_id', 'family_cd']).merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
df = df.fillna(0)
for c in ['usable_ea', 'firm_due', 'firm_due_priority', 'qty_alloc', 'alloc_realizable']:
    df[c] = df[c].astype(int)
df['covered_nominal'] = np.minimum(df.firm_due, df.usable_ea + df.qty_alloc)
df['covered_realizable'] = np.minimum(df.firm_due, df.usable_ea + df.alloc_realizable)
df['covered_stock_only'] = np.minimum(df.firm_due, df.usable_ea)
# priority orders served first from site stock+allocation (contract: fill in full before discretionary)
df['prio_covered_realizable'] = np.minimum(df.firm_due_priority, df.usable_ea + df.alloc_realizable)
df.assign(backend=BK).to_csv(OUT / 'q2_site_item_current.csv', index=False)

F = df.firm_due.sum()
def cov(col): return float(df[col].sum() / F)
due = df[df.firm_due > 0]
fam = df.groupby('family_cd').agg(alloc_nominal=('qty_alloc', 'sum'), alloc_realizable=('alloc_realizable', 'sum'), firm_due=('firm_due', 'sum'),
                                  covered_nominal=('covered_nominal', 'sum'), covered_realizable=('covered_realizable', 'sum')).reset_index()
fam['coverage_nominal'] = fam.covered_nominal / fam.firm_due; fam['coverage_realizable'] = fam.covered_realizable / fam.firm_due
res = dict(
    backend=BK, plan=dict(plan_id=int(rel.plan_id), version=int(rel.version), status=rel.status_cd, created=rel.created_ts,
                          other_plans=plan[plan.plan_id != rel.plan_id].to_dict('records')),
    plan_lines=len(cur), plan_units=int(cur.qty_alloc.sum()), plan_units_realizable=int(cur.alloc_realizable.sum()),
    reconciliation_to_supply=recon,
    firm_due_units=int(F), firm_due_site_items=int(len(due)),
    coverage=dict(stock_only=cov('covered_stock_only'), nominal_plan=cov('covered_nominal'), realizable_plan=cov('covered_realizable'),
                  short_units_nominal=int(F - df.covered_nominal.sum()), short_units_realizable=int(F - df.covered_realizable.sum()),
                  site_items_short_nominal=int((due.covered_nominal < due.firm_due).sum()),
                  site_items_short_realizable=int((due.covered_realizable < due.firm_due).sum()),
                  priority_due=int(df.firm_due_priority.sum()), priority_short_realizable=int((df.firm_due_priority - df.prio_covered_realizable).sum())),
    plan_units_to_site_items_without_firm_due=int(df.loc[df.firm_due == 0, 'qty_alloc'].sum()),
    by_family=fam.to_dict('records'),
)
dump(res, 'q2_current_plan.json')
print(json.dumps(res, indent=1, default=str))
