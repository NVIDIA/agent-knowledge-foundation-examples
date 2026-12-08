# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what today's plan does. Current plan = highest version with status REL (SOP-114). Coverage of firm due orders
by usable stock + planned allocation, (a) as written (assumes original ASN quantities arrive) and (b) as it would
execute on revised arrivals (each hub-item's planned split scaled pro-rata to the revised quantity, floored)."""
import numpy as np
import pandas as pd

from common import OUT, sql, write_csv, write_json

plans = sql('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
plan = sql('select site_id, item_id, qty_alloc from alloc_line where plan_id = ?', (int(cur.plan_id),))
sites = sql('select site_id, hub_id from dim_site')
items = sql('select item_id, family_cd from dim_item')
plan = plan.merge(sites, on='site_id').merge(items, on='item_id')

sup = pd.read_csv(OUT / 'q1_expected_supply.csv')
win = sup[sup.arrives_in_window]
hi = win[['hub_id', 'item_id', 'sup_id', 'qty_ship', 'qty_rev']]
chk = plan.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum().merge(hi, on=['hub_id', 'item_id'], how='outer', indicator=True)
recon = {'plan_hub_items': int((chk._merge != 'right_only').sum()), 'arriving_hub_items': int(len(hi)),
         'plan_hub_items_equal_to_asn_qty': int((chk.qty_alloc == chk.qty_ship).sum()),
         'arriving_hub_items_without_plan': int((chk._merge == 'right_only').sum()),
         'plan_hub_items_without_arrival': int((chk._merge == 'left_only').sum())}

# rule as executed: scale each site's planned share by revised/asn for the hub-item, floor, hand out remainders by largest fraction
plan = plan.merge(hi, on=['hub_id', 'item_id'], how='left')
plan['exact'] = plan.qty_alloc * plan.qty_rev / plan.qty_ship


def round_keep_total(df, exact_col, total_col, keys):
    base = np.floor(df[exact_col]).astype(int)
    frac = df[exact_col] - base
    out = df.assign(_base=base, _frac=frac)
    short = (out.groupby(keys)[total_col].first() - out.groupby(keys)._base.sum()).rename('_short').reset_index()
    out = out.merge(short, on=keys)
    out['_rank'] = out.sort_values('_frac', ascending=False).groupby(keys).cumcount()
    return base + (out['_rank'] < out['_short']).astype(int).values


plan = plan.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
plan['qty_exec'] = round_keep_total(plan, 'exact', 'qty_rev', ['hub_id', 'item_id'])
write_csv('q2_current_plan_rule_on_revised.csv', plan[['site_id', 'hub_id', 'item_id', 'family_cd', 'sup_id', 'qty_alloc', 'qty_exec']])

usable = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
due = firm.groupby(['site_id', 'hub_id', 'item_id', 'family_cd'], as_index=False).agg(
    due=('qty_ord', 'sum'), due_priority=('qty_ord', lambda s: s[firm.loc[s.index, 'priority']].sum()))
cov = due.merge(usable, on=['site_id', 'item_id'], how='left').merge(
    plan[['site_id', 'item_id', 'qty_alloc', 'qty_exec']], on=['site_id', 'item_id'], how='left').fillna(
    {'units': 0, 'qty_alloc': 0, 'qty_exec': 0})
cov = cov.rename(columns={'units': 'stock'})
kest = set(win[win.sup_id == 1].item_id)
cov['kestrel_item'] = cov.family_cd.isin(['FRAME', 'SENSOR'])
for tag, col in [('written', 'qty_alloc'), ('exec', 'qty_exec')]:
    avail = cov.stock + cov[col]
    cov[f'covered_{tag}'] = np.minimum(cov.due, avail)
    # priority lines are served first at a site-item
    cov[f'covered_priority_{tag}'] = np.minimum(cov.due_priority, avail)
cov['covered_stock_only'] = np.minimum(cov.due, cov.stock)
write_csv('q2_due_coverage_current.csv', cov)


def summ(g):
    return pd.Series({'due': g.due.sum(), 'stock_only': g.covered_stock_only.sum(), 'covered_as_written': g.covered_written.sum(),
                      'covered_on_revised': g.covered_exec.sum(), 'short_on_revised': (g.due - g.covered_exec).sum(),
                      'site_items_short_on_revised': int((g.covered_exec < g.due).sum()), 'site_items': len(g)})


tot = summ(cov)
by_fam = cov.groupby('family_cd').apply(summ, include_groups=False).reset_index()
by_fam['coverage_written'] = by_fam.covered_as_written / by_fam.due
by_fam['coverage_revised'] = by_fam.covered_on_revised / by_fam.due
write_csv('q2_coverage_by_family.csv', by_fam)
write_json('q2_summary.json', {
    'current_plan': cur.to_dict(), 'other_plans_ignored': plans[plans.plan_id != cur.plan_id].to_dict('records'),
    'reconciliation_plan_vs_asn': recon,
    'plan_units_total': int(plan.qty_alloc.sum()), 'plan_units_on_revised_arrivals': int(plan.qty_exec.sum()),
    'plan_overpromise_units': int(plan.qty_alloc.sum() - plan.qty_exec.sum()),
    'plan_site_items': int(len(plan)), 'plan_sites': int(plan.site_id.nunique()),
    'plan_by_family': plan.groupby('family_cd')[['qty_alloc', 'qty_exec']].sum().reset_index().to_dict('records'),
    'due_site_items_with_plan_line': int((cov.qty_alloc > 0).sum()), 'due_site_items': int(len(cov)),
    'coverage_total': {k: float(v) for k, v in tot.items()},
    'coverage_rate_as_written': float(tot.covered_as_written / tot.due), 'coverage_rate_on_revised': float(tot.covered_on_revised / tot.due),
    'coverage_rate_stock_only': float(tot.stock_only / tot.due),
    'priority_due': float(cov.due_priority.sum()), 'priority_covered_on_revised': float(cov.covered_priority_exec.sum()),
    'by_family': by_fam.to_dict('records'),
})
print(recon)
print(tot)
print(by_fam)
