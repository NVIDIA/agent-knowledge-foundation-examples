# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: today's plan = highest-version REL plan (SOP-114). Projected firm-due coverage on paper (original ASN qty)
and as it would actually land (same equal-split rule applied to revised arrivals). CPU control for cuDF."""
import pandas as pd
from common import q, OUT, write_json, backend, largest_remainder

plans = q('select * from alloc_plan order by version')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
al = q('select a.site_id, a.item_id, a.qty_alloc, s.hub_id from alloc_line a join dim_site s using(site_id) where plan_id=?', (int(cur.plan_id),))
panel = pd.read_csv(OUT / 'q1_site_item_panel.csv')
asn = pd.read_csv(OUT / 'q1_supply_asn.csv')
on = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).agg(asn_qty=('qty_ship', 'sum'), expected=('qty_expected', 'sum'), kestrel=('sup_id', lambda s: bool((s == 1).any())))

# rule check: plan = equal split of on-time ASN qty across sites carrying the item
chk = al.merge(on, on=['hub_id', 'item_id'], how='left')
g = chk.groupby(['hub_id', 'item_id'])
rule = {'plan_hub_item_total_equals_ontime_asn': bool((g.qty_alloc.sum() == g.asn_qty.first()).all()),
        'max_abs_dev_from_equal_split': float((chk.qty_alloc - g.qty_alloc.transform('sum') / g.qty_alloc.transform('size')).abs().max())}

carry = panel[panel.fcst_wk_2026_11_02.notna()][['site_id', 'item_id', 'hub_id', 'family_cd', 'usable_ea', 'firm_due', 'firm_contract_p1', 'firm_tier_p1', 'fcst_wk_2026_11_02']]
m = carry.merge(al[['site_id', 'item_id', 'qty_alloc']], on=['site_id', 'item_id'], how='left').fillna({'qty_alloc': 0})
m = m.merge(on, on=['hub_id', 'item_id'], how='left').fillna({'asn_qty': 0, 'expected': 0, 'kestrel': False})
# current rule realized on revised arrivals: equal split among carrying sites that have an on-time ASN
m['expected'] = m.expected.astype('int64')
m['one'] = 1
m = largest_remainder(m, ['hub_id', 'item_id'], 'one', 'expected', 'alloc_current_rule_revised')
m['short_paper'] = (m.firm_due - m.usable_ea - m.qty_alloc).clip(lower=0)
m['short_revised'] = (m.firm_due - m.usable_ea - m.alloc_current_rule_revised).clip(lower=0)
m['short_stock_only'] = (m.firm_due - m.usable_ea).clip(lower=0)
m.drop(columns='one').to_csv(OUT / 'q2_current_plan_site_item.csv', index=False)
pd.DataFrame({'site_id': m.site_id, 'item_id': m.item_id, 'units': m.alloc_current_rule_revised}).query('units>0').to_csv(OUT / 'q2_current_rule_on_revised_arrivals.csv', index=False)

F = m.firm_due.sum()
def cov(short):
    return {'firm_due_units': int(F), 'covered_units': int(F - short.sum()), 'coverage_pct': round(100 * (1 - short.sum() / F), 3),
            'site_items_with_firm_due': int((m.firm_due > 0).sum()), 'site_items_short': int((short > 0).sum()), 'short_units': int(short.sum())}
fam = m.groupby('family_cd').agg(plan_alloc=('qty_alloc', 'sum'), revised_alloc=('alloc_current_rule_revised', 'sum'), firm_due=('firm_due', 'sum'),
                                 short_paper=('short_paper', 'sum'), short_revised=('short_revised', 'sum')).reset_index()
res = {'backend': backend(), 'plans': plans.to_dict('records'), 'current_plan': cur.to_dict(), 'rule_check': rule,
       'plan_lines': len(al), 'plan_units': int(al.qty_alloc.sum()),
       'plan_units_not_arriving_by_cutoff_after_revision': int(m.qty_alloc.sum() - m.alloc_current_rule_revised.sum()),
       'coverage_stock_only': cov(m.short_stock_only), 'coverage_plan_on_paper': cov(m.short_paper), 'coverage_plan_realized_revised': cov(m.short_revised),
       'contract_p1_firm_units': int(m.firm_contract_p1.sum()),
       'contract_p1_short_revised_upper_bound': int(m[m.firm_contract_p1 > 0].short_revised.sum()),
       'by_family': fam.to_dict('records')}
write_json('q2_current_plan.json', res)
print(json_out := {k: v for k, v in res.items() if k not in ('plans', 'by_family')}); print(fam)
