# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current allocation (highest-version REL plan per SOP-114) and projected firm due-order coverage.
Two views: (a) the plan as recorded (built on original ASN quantities), (b) the plan's own rule (equal split over
the plan's sites per hub-item) replayed on what is now expected to arrive (KCL-2026-118 / R1)."""
import numpy as np
import pandas as pd
from common import OUT, sql, dump, to_csv

plans = sql('select * from alloc_plan')
rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
sites = sql('select site_id, hub_id from dim_site')
items = sql('select item_id, family_cd from dim_item')
al = sql('select site_id, item_id, qty_alloc from alloc_line where plan_id = ?', (int(rel.plan_id),)).merge(sites)
sup = pd.read_csv(OUT / 'q1_supply_asn_revised.csv')
arr = sup[sup.arrives_by]
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv').groupby(['site_id', 'item_id'], as_index=False).qty_ord.sum().rename(columns={'qty_ord': 'firm'})

# rule identification: within each hub-item the REL plan splits the original ASN qty equally (max-min <= 1)
g = al.groupby(['hub_id', 'item_id']).qty_alloc
rule_check = {'hub_items': int(g.ngroups), 'equal_split_max_minus_min_le_1': bool(((g.max() - g.min()) <= 1).all())}
fc_sites = sql('select distinct site_id, item_id from fcst_weekly').merge(sites)
cnt = fc_sites.groupby(['hub_id', 'item_id']).size().rename('fc_sites')
hi = al.groupby(['hub_id', 'item_id']).agg(plan_sites=('site_id', 'size'), plan_units=('qty_alloc', 'sum')).join(cnt)
hi = hi.join(arr.set_index(['hub_id', 'item_id'])[['qty_ship', 'qty_expected', 'sup_id']], how='left')
rule_check['plan_sites_equal_forecast_sites'] = bool((hi.plan_sites == hi.fc_sites).all())
rule_check['plan_units_equal_original_asn'] = bool((hi.plan_units == hi.qty_ship).all())
ah = arr.set_index(['hub_id', 'item_id'])
missing = ah[~ah.index.isin(hi.index)].join(cnt)
rule_check['arriving_hub_items_not_in_plan'] = len(missing)
rule_check['arriving_units_not_in_plan_expected'] = int(missing.qty_expected.sum())
rule_check['not_in_plan_with_forecast_sites'] = int(missing.fc_sites.notna().sum())


def equal_split(df, qty_col, keys=('hub_id', 'item_id')):
    """Equal split with largest-remainder rounding (lowest site_id gets the extra unit), integer output."""
    df = df.sort_values(list(keys) + ['site_id']).copy()
    n = df.groupby(list(keys)).site_id.transform('size')
    q = df[qty_col]
    base = q // n
    rank = df.groupby(list(keys)).cumcount()
    df['units'] = (base + (rank < (q - base * n))).astype(int)
    return df


rep = al.merge(arr[['hub_id', 'item_id', 'qty_expected']], on=['hub_id', 'item_id'])
rep = equal_split(rep, 'qty_expected').rename(columns={'units': 'alloc_replay'})
x = al.merge(rep[['site_id', 'item_id', 'alloc_replay']], how='left').fillna({'alloc_replay': 0})
x = x.merge(stock, how='outer', on=['site_id', 'item_id']).merge(firm, how='outer', on=['site_id', 'item_id'])
x = x.drop(columns='hub_id').merge(sites).merge(items)
x = x.fillna({'qty_alloc': 0, 'alloc_replay': 0, 'usable_ea': 0, 'firm': 0})
x['covered_recorded'] = np.minimum(x.firm, x.usable_ea + x.qty_alloc)
x['covered_replay'] = np.minimum(x.firm, x.usable_ea + x.alloc_replay)
x['covered_stock_only'] = np.minimum(x.firm, x.usable_ea)
to_csv(x[['site_id', 'hub_id', 'item_id', 'family_cd', 'usable_ea', 'firm', 'qty_alloc', 'alloc_replay',
          'covered_stock_only', 'covered_recorded', 'covered_replay']], 'q2_current_plan_site_item.csv')
to_csv(x[x.alloc_replay > 0][['site_id', 'item_id', 'alloc_replay']].rename(columns={'alloc_replay': 'units'}), 'q2_current_rule_on_expected_arrivals.csv')

f = x[x.firm > 0]
def cov(d, c): return round(float(d[c].sum() / d.firm.sum()), 4)
summary = {'firm_units': int(f.firm.sum()), 'firm_site_items': len(f),
           'coverage_stock_only': cov(f, 'covered_stock_only'), 'coverage_plan_as_recorded': cov(f, 'covered_recorded'),
           'coverage_plan_rule_on_expected_arrivals': cov(f, 'covered_replay'),
           'short_units_recorded': int((f.firm - f.covered_recorded).sum()), 'short_units_replay': int((f.firm - f.covered_replay).sum()),
           'short_site_items_replay': int((f.firm > f.covered_replay).sum()),
           'plan_units_recorded': int(x.qty_alloc.sum()), 'plan_units_replay': int(x.alloc_replay.sum()),
           'plan_units_to_firm_site_items_replay': int(f.alloc_replay.sum()),
           'phantom_units_in_recorded_plan': int(x.qty_alloc.sum() - x.alloc_replay.sum())}
fam = f.groupby('family_cd').agg(firm=('firm', 'sum'), cov_stock=('covered_stock_only', 'sum'), cov_recorded=('covered_recorded', 'sum'),
                                  cov_replay=('covered_replay', 'sum'), plan_recorded=('qty_alloc', 'sum'), plan_replay=('alloc_replay', 'sum'))
for c in ['cov_stock', 'cov_recorded', 'cov_replay']:
    fam[c + '_pct'] = (fam[c] / fam.firm).round(4)
allfam = x.groupby('family_cd').agg(plan_recorded=('qty_alloc', 'sum'), plan_replay=('alloc_replay', 'sum'))
dump('q2_current_plan_summary.json', {'plan_used': rel.to_dict(), 'plans': plans.to_dict('records'), 'rule_check': rule_check,
                                      'summary': summary, 'firm_coverage_by_family': fam.reset_index().to_dict('records'),
                                      'plan_units_by_family_all_sites': allfam.reset_index().to_dict('records')})
print(rule_check, summary, fam, allfam, sep='\n')
