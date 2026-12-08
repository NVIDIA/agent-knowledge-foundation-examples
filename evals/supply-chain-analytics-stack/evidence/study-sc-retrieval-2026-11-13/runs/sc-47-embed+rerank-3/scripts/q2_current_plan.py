# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: the current allocation plan (highest-version REL per SOP-114) and its projected firm due-order coverage.

Coverage at site x item: covered = min(firm_qty, usable_stock + allocated receipts); fill = sum(covered)/sum(firm).
Two views of the same plan:
  * as_planned  - plan quantities as written (built on the original ASN quantities)
  * executable  - plan scaled down pro-rata within each hub x item to the supply that will actually arrive
                  (revised by formal notice KCL-2026-118 + correction R1); plan cannot ship more than arrives.
Outputs: outputs/q2_plan_coverage.csv (site x item), outputs/q2_summary.json
"""
import numpy as np
from common import *

plans = table('alloc_plan')
rel = plans[plans.status_cd == 'REL'].sort_values('version')
cur = rel.iloc[-1]
al = table('alloc_line')
al = al[al.plan_id == cur.plan_id]
site, item = table('dim_site'), table('dim_item')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
fd = pd.read_csv(OUT / 'q1_firm_demand.csv')
sup = pd.read_csv(OUT / 'q1_supply.csv')
sup = sup[sup.arrives_by_cutoff]
hs = sup.groupby(['hub_id', 'item_id'])[['qty_ship', 'revised_qty']].sum().reset_index()

al = al.merge(site[['site_id', 'hub_id']], on='site_id').merge(hs, on=['hub_id', 'item_id'], how='left')
al['plan_hub_total'] = al.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
al['scale'] = (al.revised_qty / al.plan_hub_total).clip(upper=1).fillna(0)
al['exec_alloc'] = al.qty_alloc * al.scale  # fractional pro-rata; units reported rounded

df = (fd[['site_id', 'item_id', 'firm_qty']].merge(stock[['site_id', 'item_id', 'usable_ea']], on=['site_id', 'item_id'], how='left')
      .merge(al[['site_id', 'item_id', 'qty_alloc', 'exec_alloc']], on=['site_id', 'item_id'], how='left').fillna(0))
df = df[df.firm_qty > 0]
df = df.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
df['cov_stock_only'] = df[['firm_qty', 'usable_ea']].min(axis=1)
df['cov_as_planned'] = (df.usable_ea + df.qty_alloc).clip(upper=df.firm_qty)
df['cov_executable'] = (df.usable_ea + df.exec_alloc).clip(upper=df.firm_qty)
df.to_csv(OUT / 'q2_plan_coverage.csv', index=False)

F = df.firm_qty.sum()
unplanned = sup.merge(al[['hub_id', 'item_id']].drop_duplicates(), on=['hub_id', 'item_id'], how='left', indicator=True)
unplanned = unplanned[unplanned._merge == 'left_only']
by_fam = df.groupby('family_cd')[['firm_qty', 'cov_stock_only', 'cov_as_planned', 'cov_executable']].sum()
by_fam = (by_fam[['cov_stock_only', 'cov_as_planned', 'cov_executable']].div(by_fam.firm_qty, axis=0)).round(4)
summary = {
    'backend': backend(),
    'plans': plans.to_dict('records'), 'current_plan': {k: (v.item() if hasattr(v, 'item') else v) for k, v in cur.items()},
    'why': 'SOP-114: current plan = highest version with status REL; WIP v4 is a draft, ARC v2 archived',
    'plan_lines': len(al), 'plan_units': int(al.qty_alloc.sum()), 'plan_sites': int(al.site_id.nunique()),
    'plan_hub_items': int(al.groupby(['hub_id', 'item_id']).ngroups),
    'plan_equals_original_asn_by_cutoff_for_planned_hub_items': bool((al.groupby(['hub_id', 'item_id']).apply(lambda g: g.qty_alloc.sum() == g.qty_ship.iloc[0])).all()),
    'plan_units_executable_after_revision': round(float(al.exec_alloc.sum()), 1),
    'arriving_asns_not_in_plan': {'count': len(unplanned), 'units_revised': int(unplanned.revised_qty.sum())},
    'plan_lines_without_firm_due_demand': int((~al.set_index(['site_id', 'item_id']).index.isin(df.set_index(['site_id', 'item_id']).index)).sum()),
    'plan_units_to_site_items_without_firm_due_demand': int(al[~al.set_index(['site_id', 'item_id']).index.isin(df.set_index(['site_id', 'item_id']).index)].qty_alloc.sum()),
    'firm_due_units': int(F),
    'fill_stock_only': round(df.cov_stock_only.sum() / F, 4),
    'fill_as_planned': round(df.cov_as_planned.sum() / F, 4),
    'fill_executable_revised_supply': round(df.cov_executable.sum() / F, 4),
    'short_units_as_planned': round(float(F - df.cov_as_planned.sum()), 1),
    'short_units_executable': round(float(F - df.cov_executable.sum()), 1),
    'site_items_short_executable': int((df.cov_executable < df.firm_qty - 1e-9).sum()),
    'fill_by_family': by_fam.to_dict('index'),
}
write_json('q2_summary.json', summary)
print(json.dumps(summary, indent=1, default=str))
