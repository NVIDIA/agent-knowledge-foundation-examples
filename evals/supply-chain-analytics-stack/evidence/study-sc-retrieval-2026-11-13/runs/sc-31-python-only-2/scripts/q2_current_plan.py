# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do?  Current plan = highest-version REL plan (SOP-114) = plan_id 2 (v3, 2026-10-23).
Reconstruct its rule, then project firm due-order coverage (a) on paper and (b) with what will actually arrive."""
import pandas as pd

from common import OUT, backend, q, write_json
from core import KEY, base_frame, current_rule, evaluate, supply_frame

plans = q('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
lines = q(f'select site_id, item_id, qty_alloc as alloc from alloc_line where plan_id = {int(cur.plan_id)}')
other = q('select plan_id, sum(qty_alloc) units, count(*) n from alloc_line group by 1')

df = base_frame()
sup_rec = supply_frame('asn_as_recorded')       # quantities the plan was built on (ASN table, pre-notice)
sup_rev = supply_frame('base')                  # KCL-2026-118 + R1, receipts by 2026-11-01

# 1. verify the reconstructed rule reproduces the released plan exactly
rec = current_rule(df, sup_rec)
cmp = lines.merge(rec, on=KEY, how='outer', suffixes=('_plan', '_rule')).fillna(0)
rule_check = {'plan_lines': len(lines), 'rule_lines': len(rec), 'lines_differing': int((cmp.alloc_plan != cmp.alloc_rule).sum()),
              'plan_units': int(lines.alloc.sum()), 'rule_units': int(rec.alloc.sum())}

# 2. paper coverage (plan as released) and realizable coverage (same rule on revised arrivals)
paper, e_paper = evaluate(df, lines, sup_rec, 'base_fcst_wk1', 'REL v3 on paper (pre-cut ASN quantities)')
realiz_alloc = current_rule(df, sup_rev)
real, e_real = evaluate(df, realiz_alloc, sup_rev, 'base_fcst_wk1', 'REL v3 rule applied to what will arrive')
none, _ = evaluate(df, lines.iloc[0:0], sup_rev, 'base_fcst_wk1', 'stock only (no allocation)')

# plan lines by item family / hub and their realizability
lp = lines.merge(df[KEY + ['hub_cd', 'family_cd', 'firm_due', 'usable_ea']], on=KEY, how='left')
lp = lp.merge(realiz_alloc.rename(columns={'alloc': 'alloc_realizable'}), on=KEY, how='left')
by_fam = lp.groupby('family_cd').agg(plan_units=('alloc', 'sum'), realizable_units=('alloc_realizable', 'sum')).reset_index()
waste = {'plan_units_to_site_items_without_firm_due': int(lp.loc[lp.firm_due == 0, 'alloc'].sum()),
         'plan_units_beyond_firm_net_need': int((lp.alloc - (lp.firm_due - lp.usable_ea).clip(lower=0)).clip(lower=0).sum()),
         'firm_site_items_with_no_plan_line': int(((df.firm_due > 0) & ~df.set_index(KEY).index.isin(lines.set_index(KEY).index)).sum()),
         'arriving_hub_items_not_in_plan': int(len(sup_rev) - lp.merge(df[KEY + ['hub_id']], on=KEY)[['hub_id', 'item_id']].drop_duplicates().shape[0]),
         'arriving_units_not_in_plan': int(sup_rev.supply.sum() - realiz_alloc.alloc.sum())}

e_real[['site_id', 'site_cd', 'hub_cd', 'item_id', 'family_cd', 'usable_ea', 'firm_due', 'firm_due_p1', 'alloc', 'firm_covered', 'firm_short']] \
    .to_parquet(OUT / 'q2_current_plan_realizable_by_site_item.parquet', index=False)
lp.to_csv(OUT / 'q2_current_plan_lines.csv', index=False)
by_site = e_real.groupby(['site_id', 'site_cd', 'hub_cd']).agg(alloc=('alloc', 'sum'), firm_due=('firm_due', 'sum'),
                                                               firm_short=('firm_short', 'sum')).reset_index()
by_site.to_csv(OUT / 'q2_current_plan_by_site.csv', index=False)

res = {'backend': backend('cuDF'), 'current_plan': cur.to_dict(), 'all_plans': plans.merge(other).to_dict('records'),
       'rule': 'equal split of each hub x item ASN quantity over sites with a BASE forecast row; remainder to lowest site_id; '
               'stock, firm orders and customer priority not considered',
       'rule_reconstruction_check': rule_check, 'coverage': [none, paper, real], 'plan_by_family': by_fam.to_dict('records'),
       'plan_diagnostics': waste}
write_json('q2_current_plan.json', res)
print(rule_check, '\n', pd.DataFrame([none, paper, real]).T, '\n', by_fam, '\n', waste)
