# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current allocation plan (highest-version REL per SOP-114) and projected firm-due coverage,
on paper (plan qty) and realized (plan scaled pro rata to quantities that will actually arrive)."""
import pandas as pd
from common import sql, write_json, write_csv, largest_remainder, coverage

plans = sql('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
al = sql('select a.site_id,a.item_id,a.qty_alloc,s.hub_id from alloc_line a join dim_site s using(site_id) where plan_id=?', (int(cur.plan_id),))
asn = pd.read_csv('outputs/q1_supply_asn.csv')
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).agg(asn_qty=('qty_ship', 'sum'), arriving=('qty_planning', 'sum'))
stock = pd.read_csv('outputs/q1_usable_stock.csv')[['site_id', 'item_id', 'usable_stock']]
due = pd.read_csv('outputs/q1_firm_due.csv')[['site_id', 'item_id', 'firm_due', 'priority_due']]
items = sql('select item_id,family_cd from dim_item')

hp = al.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum().merge(arr, on=['hub_id', 'item_id'], how='outer')
rule = {'plan_eq_asn_qty_hub_items': int((hp.qty_alloc == hp.asn_qty).sum()), 'plan_hub_items': int(hp.qty_alloc.notna().sum()),
        'arriving_hub_items_without_plan_lines': int((hp.qty_alloc.isna() & hp.arriving.notna()).sum()),
        'arriving_units_without_plan_lines': int(hp[hp.qty_alloc.isna()].arriving.sum()),
        'plan_lines_without_arrival': int((hp.arriving.isna() & hp.qty_alloc.notna()).sum())}
# Observed split rule: lines within a hub-item differ by at most 1 unit -> equal split
spread = al.groupby(['hub_id', 'item_id']).qty_alloc.agg(lambda s: s.max() - s.min())
rule['hub_items_equal_split_within_1_unit'] = float((spread <= 1).mean())

al = al.merge(arr, on=['hub_id', 'item_id'], how='left').fillna({'arriving': 0, 'asn_qty': 0})
al['w'] = al.qty_alloc.astype(float)
al = largest_remainder(al, ['hub_id', 'item_id'], 'w', 'arriving', 'realized')
al['realized'] = al[['realized', 'qty_alloc']].min(axis=1)
write_csv('q2_current_plan_realized.csv', al[['site_id', 'hub_id', 'item_id', 'qty_alloc', 'realized']])

paper = coverage(al, stock, due, 'qty_alloc')
real = coverage(al, stock, due, 'realized')
stock_only = coverage(al.assign(z=0), stock, due, 'z')
def summ(c):
    return {'firm_due': int(c.firm_due.sum()), 'covered': int(c.covered.sum()), 'coverage_pct': round(100 * c.covered.sum() / c.firm_due.sum(), 3),
            'short_units': int(c.short.sum()), 'short_site_items': int((c.short > 0).sum()), 'short_sites': int(c[c.short > 0].site_id.nunique()),
            'priority_due': int(c.priority_due.sum()), 'priority_short': int(c.prio_short.sum()),
            'priority_coverage_pct': round(100 * (1 - c.prio_short.sum() / c.priority_due.sum()), 3)}
write_csv('q2_coverage_realized_site_item.csv', real.merge(items, on='item_id'))
fam = real.merge(items, on='item_id').groupby('family_cd')[['firm_due', 'covered', 'short']].sum()
fam['coverage_pct'] = (100 * fam.covered / fam.firm_due).round(2)
fam_paper = paper.merge(items, on='item_id').groupby('family_cd')[['short']].sum().rename(columns={'short': 'short_on_paper'})
fam = fam.join(fam_paper)
write_csv('q2_coverage_by_family.csv', fam.reset_index())
bys = al.groupby('site_id')[['qty_alloc', 'realized']].sum().reset_index()
write_csv('q2_current_plan_by_site.csv', bys)
out = {'current_plan': cur.to_dict(), 'plans': plans.to_dict('records'), 'rule_observed': rule,
       'plan_units_paper': int(al.qty_alloc.sum()), 'plan_units_realized': int(al.realized.sum()),
       'plan_lines': len(al), 'plan_sites': int(al.site_id.nunique()), 'plan_items': int(al.item_id.nunique()),
       'coverage_stock_only': summ(stock_only), 'coverage_paper_plan': summ(paper), 'coverage_realized_plan': summ(real),
       'coverage_by_family_realized': fam.reset_index().to_dict('records'),
       'firm_due_site_items_with_plan_line': float(due.merge(al[['site_id', 'item_id']], how='inner').shape[0] / len(due))}
write_json('q2_current_plan.json', out)
import json; print(json.dumps(out, indent=1, default=str))
