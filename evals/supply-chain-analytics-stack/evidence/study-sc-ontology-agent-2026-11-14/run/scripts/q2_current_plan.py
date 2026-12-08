# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what today's plan does. Current plan = highest version with status REL (SOP-114) -> alloc_plan.plan_id 2 (v3).
Projected firm-due coverage = min(firm_due, usable stock + allocation) per site-item, (a) as written on the
stale ASN quantities and (b) with the same rule applied to what will actually arrive (Kestrel notice + R1)."""
import numpy as np
import pandas as pd

from common import OUT, backend, load, save_csv, save_json

BK = backend('cuDF')
plans = load('alloc_plan')
rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
PLAN = int(rel.plan_id)
site = load('dim_site')
item = load('dim_item')
al = load('alloc_line')
al = al[al.plan_id == PLAN].merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']],
                                                                                   on='item_id')
supply = pd.read_csv(OUT / 'q1_supply_asn.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock_site_item.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_site_item.csv')

# --- what rule does the plan follow? compare with forecast-pair sites and equal split
fc = load('fcst_weekly', usecols=['site_id', 'item_id', 'wk_start', 'qty_fcst'])
f1 = fc[fc.wk_start == '2026-11-02'][['site_id', 'item_id', 'qty_fcst']]
hi = al.groupby(['hub_id', 'item_id']).agg(plan_qty=('qty_alloc', 'sum'), n_sites=('site_id', 'size'),
                                           mx=('qty_alloc', 'max'), mn=('qty_alloc', 'min')).reset_index()
fpairs = f1.merge(site[['site_id', 'hub_id']], on='site_id').groupby(['hub_id', 'item_id']).size().rename('fc_sites')
hi = hi.merge(fpairs.reset_index(), on=['hub_id', 'item_id'], how='left')
s = supply[supply.arrives_by_cutoff]
hi = hi.merge(s[['hub_id', 'item_id', 'asn_id', 'qty_ship', 'qty_expected', 'kestrel', 'family_cd']],
              on=['hub_id', 'item_id'], how='left')
rule = {'plan_lines': int(len(al)), 'plan_units': int(al.qty_alloc.sum()),
        'hub_items_in_plan': int(len(hi)),
        'plan_qty_equals_asn_qty_ship': int((hi.plan_qty == hi.qty_ship).sum()),
        'equal_split_(max-min<=1)': int(((hi.mx - hi.mn) <= 1).sum()),
        'plan_sites_equal_forecast_sites': int((hi.n_sites == hi.fc_sites).sum())}
missing = s.merge(hi[['hub_id', 'item_id']], on=['hub_id', 'item_id'], how='left', indicator=True)
missing = missing[missing._merge == 'left_only']
rule['arriving_asns_without_plan_lines'] = int(len(missing))
rule['arriving_units_without_plan_lines_expected'] = int(missing.qty_expected.sum())
rule['missing_have_forecast_sites'] = int(missing.merge(fpairs.reset_index(), on=['hub_id', 'item_id']).shape[0])

# --- current rule on actual arrivals: same equal split, of the revised quantity (largest remainder)
al = al.merge(hi[['hub_id', 'item_id', 'qty_expected', 'n_sites']], on=['hub_id', 'item_id'])
al = al.sort_values(['hub_id', 'item_id', 'qty_alloc', 'site_id'], ascending=[True, True, False, True])
al['rank'] = al.groupby(['hub_id', 'item_id']).cumcount()
base = al.qty_expected // al.n_sites
al['alloc_actual'] = (base + (al['rank'] < (al.qty_expected - base * al.n_sites))).astype(int)
assert al.groupby(['hub_id', 'item_id']).alloc_actual.sum().eq(hi.set_index(['hub_id', 'item_id']).qty_expected
                                                                  .reindex(al.groupby(['hub_id', 'item_id']).size().index)).all()

cur = al[['site_id', 'item_id', 'hub_id', 'family_cd', 'qty_alloc', 'alloc_actual']]
save_csv(cur, 'q2_current_plan_lines.csv', BK)

# --- coverage of firm due orders
cov = firm.merge(stock, on=['site_id', 'item_id'], how='left').merge(cur[['site_id', 'item_id', 'qty_alloc',
                                                                         'alloc_actual']], on=['site_id', 'item_id'],
                                                                    how='left').fillna(0)
cov = cov.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
cov['cov_stock_only'] = np.minimum(cov.firm_due, cov.usable_ea)
cov['cov_plan_written'] = np.minimum(cov.firm_due, cov.usable_ea + cov.qty_alloc)
cov['cov_plan_actual'] = np.minimum(cov.firm_due, cov.usable_ea + cov.alloc_actual)
# P1 orders served first from what the site holds
cov['p1_cov_plan_actual'] = np.minimum(cov.firm_due_p1, cov.usable_ea + cov.alloc_actual)
cov['short_plan_actual'] = cov.firm_due - cov.cov_plan_actual
cov['has_plan_line'] = cov.site_id.astype(str) + '_' + cov.item_id.astype(str)
cov['has_plan_line'] = cov.has_plan_line.isin(cur.site_id.astype(str) + '_' + cur.item_id.astype(str))
save_csv(cov.drop(columns=[]), 'q2_firm_coverage_site_item.csv', BK)

tot = cov[['firm_due', 'firm_due_p1', 'cov_stock_only', 'cov_plan_written', 'cov_plan_actual',
           'p1_cov_plan_actual']].sum()
fam = cov.groupby('family_cd')[['firm_due', 'cov_stock_only', 'cov_plan_written', 'cov_plan_actual']].sum()
for c in ['cov_stock_only', 'cov_plan_written', 'cov_plan_actual']:
    fam[c + '_pct'] = (100 * fam[c] / fam.firm_due).round(2)
by_hub_fam = cur.groupby(['hub_id', 'family_cd'])[['qty_alloc', 'alloc_actual']].sum().reset_index()
save_csv(by_hub_fam, 'q2_plan_by_hub_family.csv', BK)
out = {'backend': BK, 'plan': {'plan_id': PLAN, 'version': int(rel.version), 'status': rel.status_cd,
                               'created': rel.created_ts},
       'other_plans': plans[plans.plan_id != PLAN].to_dict('records'),
       'rule_inferred': rule,
       'plan_units_by_family': cur.groupby('family_cd')[['qty_alloc', 'alloc_actual']].sum().astype(int).reset_index().to_dict('records'),
       'coverage_totals': {k: int(v) for k, v in tot.items()},
       'coverage_pct': {k: round(100 * tot[k] / tot.firm_due, 2) for k in ['cov_stock_only', 'cov_plan_written',
                                                                          'cov_plan_actual']},
       'p1_coverage_pct_actual': round(100 * tot.p1_cov_plan_actual / tot.firm_due_p1, 2),
       'site_items_with_firm_due': int(len(cov)),
       'site_items_fully_covered_written': int((cov.cov_plan_written >= cov.firm_due).sum()),
       'site_items_fully_covered_actual': int((cov.cov_plan_actual >= cov.firm_due).sum()),
       'short_site_items_without_plan_line': int(((cov.short_plan_actual > 0) & ~cov.has_plan_line).sum()),
       'coverage_by_family': fam.reset_index().to_dict('records')}
save_json('q2_summary.json', out)
print(pd.Series(rule)); print(out['coverage_totals'], out['coverage_pct'], out['p1_coverage_pct_actual'])
print(fam); print(out['site_items_fully_covered_written'], out['site_items_fully_covered_actual'],
                  out['short_site_items_without_plan_line'])
