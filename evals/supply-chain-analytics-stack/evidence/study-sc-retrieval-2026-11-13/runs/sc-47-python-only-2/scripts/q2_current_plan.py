# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current allocation (highest-version REL plan) and its projected firm-due coverage."""
import pandas as pd

from common import (OUT, backend, equal_split, expected_supply, firm_due, hub_item_supply, need_table, site_items,
                    sql, write_json)

res = {'backend': backend('cuDF')}
plans = sql('select * from alloc_plan')
rel = plans[plans['status_cd'] == 'REL'].sort_values('version').iloc[-1]
pid = int(rel['plan_id'])
res['plan_selected'] = rel.to_dict()
res['plans_not_used'] = plans[plans['plan_id'] != pid].to_dict('records')
al = sql(f'select site_id, item_id, qty_alloc from alloc_line where plan_id={pid}')
carry = site_items()
al = al.merge(carry, on=['site_id', 'item_id'], how='left')
res['plan_lines'] = len(al)
res['plan_lines_not_in_carry_set'] = int(al['hub_id'].isna().sum())
res['plan_units'] = int(al['qty_alloc'].sum())

# what the plan was built on: compare per hub-item totals with ASN quantities
asn = expected_supply()
rec = hub_item_supply(asn, 'qty_ship').rename(columns={'supply': 'asn_recorded'})
bnd = hub_item_supply(asn, 'qty_expected').rename(columns={'supply': 'asn_binding'})
hi = al.groupby(['hub_id', 'item_id'], as_index=False)['qty_alloc'].sum().merge(rec, how='outer').merge(bnd, how='outer')
res['plan_vs_asn'] = {
    'hub_items_in_plan': int(hi['qty_alloc'].notna().sum()),
    'hub_items_with_in_window_asn': int(hi['asn_recorded'].notna().sum()),
    'plan_total_equals_recorded_asn': int((hi['qty_alloc'] == hi['asn_recorded']).sum()),
    'asn_hub_items_without_any_carrying_site': int(hi['qty_alloc'].isna().sum()),
    'orphan_units_recorded': int(hi.loc[hi['qty_alloc'].isna(), 'asn_recorded'].sum()),
    'orphan_units_binding': int(hi.loc[hi['qty_alloc'].isna(), 'asn_binding'].sum()),
    'plan_units_not_backed_by_binding_supply': int((hi['qty_alloc'] - hi['asn_binding']).clip(lower=0).sum()),
}
hi[hi['qty_alloc'].isna()].to_csv(OUT / 'q2_orphan_asn_hub_items.csv', index=False)

# rule inference: equal split of recorded ASN across carrying sites
eq_rec = equal_split(rec.rename(columns={'asn_recorded': 'supply'}), carry)
cmp_ = al.merge(eq_rec[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left')
res['rule_inference'] = {'rule': 'equal split of recorded ASN qty across sites carrying the item in the hub',
                         'lines_exact_match': int((cmp_['units'] == cmp_['qty_alloc']).sum()),
                         'lines_within_1_unit': int(((cmp_['units'] - cmp_['qty_alloc']).abs() <= 1).sum()),
                         'lines': len(cmp_)}

# coverage
need = need_table()
firm_keys = firm_due().groupby(['site_id', 'item_id']).size().reset_index()
res['firm_due_site_items_outside_carry_set'] = int(len(firm_keys.merge(carry, how='left').query('hub_id.isna()')))

cur_actual = equal_split(bnd.rename(columns={'asn_binding': 'supply'}), carry).rename(columns={'units': 'alloc_rule_on_binding'})
t = need.merge(al[['site_id', 'item_id', 'qty_alloc']], on=['site_id', 'item_id'], how='left') \
        .merge(cur_actual[['site_id', 'item_id', 'alloc_rule_on_binding']], on=['site_id', 'item_id'], how='left')
t[['qty_alloc', 'alloc_rule_on_binding']] = t[['qty_alloc', 'alloc_rule_on_binding']].fillna(0).astype('int64')


def cov(alloc_col):
    covered = t[['firm_due']].join((t['stock'] + t[alloc_col]).rename('avail'))
    c = covered[['firm_due', 'avail']].min(axis=1)
    short = t['firm_due'] - c
    p1c = (t['stock'] + t[alloc_col]).clip(upper=t['firm_due_p1'])
    return {'firm_due_units': int(t['firm_due'].sum()), 'covered_units': int(c.sum()),
            'coverage_pct': round(100 * c.sum() / t['firm_due'].sum(), 2),
            'short_units': int(short.sum()), 'short_site_items': int((short > 0).sum()),
            'short_sites': int(t.loc[short > 0, 'site_id'].nunique()),
            'p1_contract_due': int(t['firm_due_p1'].sum()), 'p1_contract_short': int((t['firm_due_p1'] - p1c).sum()),
            'allocated_units': int(t[alloc_col].sum()),
            'allocated_to_site_items_with_no_net_firm_need': int(t.loc[t['net_firm'] == 0, alloc_col].sum())}


t['zero'] = 0
res['coverage_stock_only'] = cov('zero')
res['coverage_plan_as_released_assumes_recorded_asn'] = cov('qty_alloc')
res['coverage_plan_rule_on_binding_supply'] = cov('alloc_rule_on_binding')
t['short_plan_released'] = t['firm_due'] - t[['firm_due']].join((t['stock'] + t['qty_alloc']).rename('a')).min(axis=1)
t['short_plan_binding'] = t['firm_due'] - t[['firm_due']].join((t['stock'] + t['alloc_rule_on_binding']).rename('a')).min(axis=1)
t.drop(columns='zero').to_csv(OUT / 'q2_site_item_coverage.csv', index=False)
fam = t.groupby('family_cd')[['firm_due', 'stock', 'net_firm', 'qty_alloc', 'alloc_rule_on_binding',
                                'short_plan_released', 'short_plan_binding']].sum()
res['by_family'] = fam.reset_index().to_dict('records')
write_json('q2_current_plan.json', res)
print(fam)
