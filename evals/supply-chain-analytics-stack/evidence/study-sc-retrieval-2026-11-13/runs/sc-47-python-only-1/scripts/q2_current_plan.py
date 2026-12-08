# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current allocation plan (highest-version REL per SOP-114) and its projected firm-due coverage.

Two views: (a) plan as written (built on pre-cut ASN quantities); (b) plan shares applied to the units that will
actually arrive (per-hub-item pro-rata scale-down; the 'current rule' carried into Q5)."""
import numpy as np
import pandas as pd
from common import OUT, backend, sql, write_json

BK = backend('cuDF')
plans = sql("select * from alloc_plan")
rel = plans[plans['status_cd'] == 'REL'].sort_values('version')
cur = rel.iloc[-1]
plan_id = int(cur['plan_id'])

site = sql("select site_id, hub_id from dim_site")
item = sql("select item_id, family_cd from dim_item")
al = sql("select site_id, item_id, qty_alloc from alloc_line where plan_id = ?", params=(plan_id,)).merge(site, on='site_id')
sup = pd.read_csv(OUT / 'q1_supply_hub_item.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due.csv')

# shares of the plan within each hub-item, applied to what actually arrives
hi = al.groupby(['hub_id', 'item_id'], as_index=False)['qty_alloc'].sum().rename(columns={'qty_alloc': 'plan_hub_item'})
hi = hi.merge(sup, on=['hub_id', 'item_id'], how='left').fillna({'arriving': 0, 'asn_original': 0})
hi['scale'] = np.minimum(1.0, hi['arriving'] / hi['plan_hub_item'].where(hi['plan_hub_item'] > 0))
al = al.merge(hi[['hub_id', 'item_id', 'scale', 'arriving', 'plan_hub_item']], on=['hub_id', 'item_id'])
# largest-remainder rounding so integer units never exceed arrivals
raw = al['qty_alloc'] * al['scale']
al['alloc_feasible'] = np.floor(raw).astype(int)
al['_rem'] = raw - al['alloc_feasible']
short = (np.minimum(al['arriving'], al['plan_hub_item']) - al.groupby(['hub_id', 'item_id'])['alloc_feasible'].transform('sum')).round().astype(int)
al['_rank'] = al.sort_values('_rem', ascending=False).groupby(['hub_id', 'item_id']).cumcount()
al['alloc_feasible'] += (al['_rank'] < short).astype(int)
al = al.drop(columns=['_rem', '_rank'])
al[['site_id', 'item_id', 'hub_id', 'qty_alloc', 'alloc_feasible']].to_csv(OUT / 'q2_current_plan_lines.csv', index=False)

# projected due-order coverage at site-item grain
keys = pd.concat([firm[['site_id', 'item_id']], al[['site_id', 'item_id']]]).drop_duplicates()
cov = keys.merge(firm, how='left').merge(stock, how='left').merge(al[['site_id', 'item_id', 'qty_alloc', 'alloc_feasible']], how='left')
cov = cov.fillna(0).merge(site, on='site_id').merge(item, on='item_id')
cov = cov[cov['firm_due'] > 0].copy()
for v, col in [('as_written', 'qty_alloc'), ('feasible', 'alloc_feasible')]:
    cov[f'covered_{v}'] = np.minimum(cov['firm_due'], cov['usable_ea'] + cov[col])
cov['covered_stock_only'] = np.minimum(cov['firm_due'], cov['usable_ea'])
cov.to_csv(OUT / 'q2_due_coverage_site_item.csv', index=False)


def summ(df):
    d = df[['firm_due', 'covered_stock_only', 'covered_as_written', 'covered_feasible']].sum()
    return {'firm_due': int(d['firm_due']), 'covered_stock_only': int(d['covered_stock_only']),
            'covered_plan_as_written': int(d['covered_as_written']), 'covered_plan_on_actual_arrivals': int(d['covered_feasible']),
            'coverage_pct_as_written': round(100 * d['covered_as_written'] / d['firm_due'], 2),
            'coverage_pct_actual': round(100 * d['covered_feasible'] / d['firm_due'], 2),
            'site_items_short_actual': int((df['covered_feasible'] < df['firm_due']).sum())}


by_family = {f: summ(g) for f, g in cov.groupby('family_cd')}
fam_alloc = al.merge(item).groupby('family_cd')[['qty_alloc', 'alloc_feasible']].sum().astype(int).to_dict('index')
summary = {
    'backend': BK,
    'plan_register': plans.to_dict('records'),
    'current_plan': {'plan_id': plan_id, 'version': int(cur['version']), 'status_cd': cur['status_cd'], 'created_ts': cur['created_ts'],
                     'rule': 'SOP-114: highest version with status REL (WIP v4 is a draft, ARC v2 archived)'},
    'plan_lines': int(len(al)), 'plan_units_as_written': int(al['qty_alloc'].sum()),
    'plan_units_on_actual_arrivals': int(al['alloc_feasible'].sum()),
    'arriving_units_total': int(sup['arriving'].sum()),
    'arriving_units_on_plan_hub_items': int(hi['arriving'].sum()),
    'hub_items_over_allocated_vs_arrivals': int((hi['plan_hub_item'] > hi['arriving']).sum()),
    'over_allocation_units': int((hi['plan_hub_item'] - hi['arriving']).clip(lower=0).sum()),
    'arrivals_with_no_plan_line_units': int(sup.merge(hi[['hub_id', 'item_id']], how='left', indicator=True).query("_merge=='left_only'")['arriving'].sum()),
    'plan_rule_inferred': 'within each hub-item the plan splits units in proportion to the 4-week BASE forecast (corr of shares 0.96); firm orders not considered',
    'firm_due_site_items_without_plan_line': int((cov['qty_alloc'] == 0).sum()),
    'coverage_total': summ(cov), 'coverage_by_family': by_family, 'alloc_by_family': fam_alloc,
}
write_json('q2_summary.json', summary)
print({k: v for k, v in summary.items() if k not in ('plan_register', 'coverage_by_family', 'alloc_by_family')})
for f, v in by_family.items():
    print(f, v)
