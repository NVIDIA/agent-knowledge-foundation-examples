# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: today's plan (highest-version REL plan per SOP-114) and its projected firm due-order coverage.

Coverage at site x item = min(firm_due, usable_stock + allocation). Two supply views:
  A. plan as written (it was built on the ASN table, i.e. pre-revision quantities);
  B. the plan's own rule re-applied to the revised arriving quantities (what the current rule actually delivers).
"""
import numpy as np
import pandas as pd
from common import OUT, q, dump, backend

plans = q('select * from alloc_plan')
rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
plan_id = int(rel.plan_id)
site = q('select site_id,hub_id from dim_site')
item = q('select item_id,family_cd from dim_item')
alloc = q(f'select site_id,item_id,qty_alloc from alloc_line where plan_id={plan_id}').merge(site, on='site_id')
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
arr = asn[asn.arrives].groupby(['hub_id', 'item_id']).agg(asn_qty=('qty_ship', 'sum'), exp_qty=('qty_expected', 'sum')).reset_index()

# --- infer the rule behind the plan: equal split of arriving ASN qty across hub sites that carry the item (forecast row)
carry = q("select distinct site_id,item_id from fcst_weekly").merge(site, on='site_id')
g = alloc.groupby(['hub_id', 'item_id']).qty_alloc.agg(['size', 'min', 'max', 'sum']).reset_index().merge(arr, on=['hub_id', 'item_id'], how='left')
nc = carry.groupby(['hub_id', 'item_id']).size().rename('n_carry').reset_index()
g = g.merge(nc, on=['hub_id', 'item_id'], how='left')
rule = {'plan_id': plan_id, 'version': int(rel.version), 'status': rel.status_cd, 'created': rel.created_ts,
        'hub_items': len(g), 'sum_equals_arriving_asn_qty': float((g['sum'] == g.asn_qty).mean()),
        'max_minus_min_le_1': float(((g['max'] - g['min']) <= 1).mean()),
        'sites_equal_carrying_sites': float((g['size'] == g.n_carry).mean())}


def equal_split(supply, keys):
    """Equal split of each hub-item supply across carrying sites; remainder +1 to lowest site_ids (matches plan)."""
    d = carry.merge(supply, on=['hub_id', 'item_id']).sort_values(['hub_id', 'item_id', 'site_id'])
    d['n'] = d.groupby(['hub_id', 'item_id']).site_id.transform('size')
    d['k'] = d.groupby(['hub_id', 'item_id']).cumcount()
    q_ = d[keys]
    d['units'] = q_ // d.n + (d.k < q_ % d.n).astype(int)
    return d[['site_id', 'hub_id', 'item_id', 'units']]


replay = equal_split(arr, 'asn_qty').merge(alloc, on=['site_id', 'hub_id', 'item_id'], how='outer')
rule['replay_exact_match_rows'] = float((replay.units == replay.qty_alloc).mean())
rule['arriving_hub_items_without_plan'] = int(len(arr) - len(g))
rule['their_arriving_units_asn'] = int(arr.merge(g[['hub_id', 'item_id']], how='left', indicator=True).query('_merge=="left_only"').asn_qty.sum())
rule['arriving_hub_items_without_any_carrying_site'] = int(len(arr.merge(nc, how='left').query('n_carry.isna()')))

current_rule_revised = equal_split(arr, 'exp_qty')
current_rule_revised.to_parquet(OUT / 'q2_current_rule_on_revised_supply.parquet')

stock = pd.read_parquet(OUT / 'q1_stock_by_status.parquet')[['site_id', 'item_id', 'usable']]
dem = pd.read_parquet(OUT / 'q1_firm_demand.parquet')
base = dem.merge(site, on='site_id').merge(item, on='item_id').merge(stock, on=['site_id', 'item_id'], how='left').fillna({'usable': 0})
base = base.merge(alloc[['site_id', 'item_id', 'qty_alloc']], on=['site_id', 'item_id'], how='left') \
           .merge(current_rule_revised[['site_id', 'item_id', 'units']].rename(columns={'units': 'alloc_rule_revised'}), on=['site_id', 'item_id'], how='left') \
           .fillna({'qty_alloc': 0, 'alloc_rule_revised': 0})
base['carried'] = base.set_index(['site_id', 'item_id']).index.isin(carry.set_index(['site_id', 'item_id']).index)
for tag, col in [('as_written', 'qty_alloc'), ('rule_on_revised', 'alloc_rule_revised')]:
    base[f'cov_{tag}'] = np.minimum(base.firm_due, base.usable + base[col])
    base[f'cov_p1_{tag}'] = np.minimum(base.firm_due_p1, base.usable + base[col])  # P1 not prioritised by plan; upper bound
base['cov_stock_only'] = np.minimum(base.firm_due, base.usable)
base.to_parquet(OUT / 'q2_site_item_coverage.parquet')


def summ(df, by=None):
    agg = dict(firm_due=('firm_due', 'sum'), firm_due_p1=('firm_due_p1', 'sum'), cov_stock_only=('cov_stock_only', 'sum'),
               cov_as_written=('cov_as_written', 'sum'), cov_rule_on_revised=('cov_rule_on_revised', 'sum'),
               short_site_items_rule_on_revised=('cov_rule_on_revised', lambda s: int((s < df.loc[s.index, 'firm_due']).sum())))
    r = df.groupby(by).agg(**agg).reset_index() if by else df.assign(_=1).groupby('_').agg(**agg).reset_index(drop=True)
    for c in ['cov_stock_only', 'cov_as_written', 'cov_rule_on_revised']:
        r['pct_' + c] = (r[c] / r.firm_due).round(4)
    return r


tot = summ(base)
fam = summ(base, 'family_cd')
alloc_tot = {'plan_units_total': int(alloc.qty_alloc.sum()), 'plan_units_on_revised_asns': int(
    alloc.merge(arr, on=['hub_id', 'item_id']).query('exp_qty<asn_qty').qty_alloc.sum()),
    'plan_units_exceeding_revised_arrivals': int((arr.asn_qty - arr.exp_qty).sum()),
    'plan_units_to_site_items_with_firm_due': int(base.qty_alloc.sum()),
    'firm_due_site_items_not_carried(no forecast row, get no allocation)': int((~base.carried).sum()),
    'their_firm_due_units': int(base.loc[~base.carried, 'firm_due'].sum())}
fam.to_csv(OUT / 'q2_coverage_by_family.csv', index=False)
alloc.merge(item, on='item_id').groupby(['hub_id', 'family_cd']).qty_alloc.sum().unstack().to_csv(OUT / 'q2_plan_by_hub_family.csv')
dump('q2_summary.json', {'backend': backend(), 'plan_selection': plans.to_dict('records'), 'rule_inference': rule,
                         'allocation': alloc_tot, 'coverage_total': tot.to_dict('records')[0], 'coverage_by_family': fam.to_dict('records')})
print(rule); print(alloc_tot); print(tot.T); print(fam.to_string())
