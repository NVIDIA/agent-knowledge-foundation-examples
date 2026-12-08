# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current plan (highest-version REL per SOP-114) and its projected firm-due coverage, on paper and on revised supply."""
import pandas as pd
from common import q, OUT, save_json, backend
from rules import equal_split, coverage

plans = q("select * from alloc_plan")
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
al = q("select l.site_id,l.item_id,l.qty_alloc,s.hub_id,i.family_cd from alloc_line l join dim_site s using(site_id) join dim_item i using(item_id) where plan_id=?", (int(cur.plan_id),))
asn = pd.read_csv(OUT / 'q1_supply_asn_revised.csv')
arr = asn[asn.arrives_by_cutoff]

# rule inference: does the plan split each hub-item's ASN qty equally?
g = al.groupby(['hub_id', 'item_id']).qty_alloc.agg(['sum', 'max', 'min']).reset_index().merge(asn, on=['hub_id', 'item_id'], how='left')
rule = {'hub_items_in_plan': len(g), 'plan_total_equals_asn_qty_ship': int((g['sum'] == g.qty_ship).sum()),
        'plan_total_equals_revised_qty': int((g['sum'] == g.qty_expected).sum()),
        'max_minus_min_le_1': int(((g['max'] - g['min']) <= 1).sum()),
        'plan_hub_items_arriving_by_cutoff': int(g.arrives_by_cutoff.sum()),
        'arriving_hub_items_without_plan_lines': int(len(arr) - arr.merge(g[['hub_id', 'item_id']], on=['hub_id', 'item_id']).shape[0]),
        'arriving_qty_without_plan_lines_revised': int(arr.merge(g[['hub_id', 'item_id']], on=['hub_id', 'item_id'], how='left', indicator=True).query("_merge=='left_only'").qty_expected.sum())}
check = equal_split(al[['site_id', 'item_id', 'hub_id']], g[['hub_id', 'item_id']].assign(qty=g['sum']))
chk = check.merge(al, on=['site_id', 'item_id'])
rule['equal_split_reproduces_plan_lines'] = int((chk.units == chk.qty_alloc).sum())
rule['plan_lines'] = len(al)

# plan on revised supply (same rule, same sites)
rev = equal_split(al[['site_id', 'item_id', 'hub_id']], arr[['hub_id', 'item_id']].assign(qty=arr.qty_expected))
rev.to_csv(OUT / 'q2_current_rule_on_revised_supply.csv', index=False)
paper = al.rename(columns={'qty_alloc': 'units'})

firm = pd.read_csv(OUT / 'q1_firm_due.csv'); usable = pd.read_csv(OUT / 'q1_usable_stock.csv')
cp = coverage(firm, usable, paper); cr = coverage(firm, usable, rev)
items = q("select item_id,family_cd from dim_item"); sites = q("select site_id,hub_id from dim_site")

def summ(x):
    return {'firm_due_units': int(x.firm_due.sum()), 'covered_by_stock_only': int(x.covered_stock.sum()),
            'covered_stock_plus_alloc': int(x.covered_total.sum()), 'coverage_pct': round(100 * x.covered_total.sum() / x.firm_due.sum(), 2),
            'short_units': int(x.short.sum()), 'short_site_items': int((x.short > 0).sum()),
            'firm_site_items': len(x), 'firm_site_items_with_plan_line': int((x.units > 0).sum())}

by_fam = lambda x: x.merge(items, on='item_id').groupby('family_cd')[['firm_due', 'covered_total', 'short']].sum().astype(int).to_dict('index')
out = {'backend': backend(), 'current_plan': cur.to_dict(), 'plans_seen': plans.to_dict('records'),
       'rule_inference': rule,
       'plan_totals': {'paper_units': int(al.qty_alloc.sum()), 'revised_units_same_rule': int(rev.units.sum()),
                       'paper_by_family': al.groupby('family_cd').qty_alloc.sum().astype(int).to_dict(),
                       'revised_by_family': rev.merge(items, on='item_id').groupby('family_cd').units.sum().astype(int).to_dict()},
       'coverage_paper_stale_asn': summ(cp), 'coverage_revised_supply_same_rule': summ(cr),
       'coverage_by_family_revised': by_fam(cr)}
paper.merge(rev[['site_id', 'item_id', 'units']].rename(columns={'units': 'units_revised'}), on=['site_id', 'item_id'], how='left').to_csv(OUT / 'q2_current_plan_lines.csv', index=False)
save_json('q2_current_plan.json', out)
print(out)
