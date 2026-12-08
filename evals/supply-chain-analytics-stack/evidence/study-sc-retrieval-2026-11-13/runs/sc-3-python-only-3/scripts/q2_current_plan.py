# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current plan = highest-version REL plan (SOP-114) -> plan_id 2 / v3 (2026-10-23).

Two views of the same plan:
  paper    : qty_alloc as released (built on original ASN quantities, before KCL-2026-118 on 2026-10-24)
  realized : what the plan's sites actually get when the revised arrivals at each hub-item are shared pro rata
             to the plan's own quantities (the plan has no rule for a cut; pro rata is the neutral reading of
             'current rules'), integerised by largest remainder within each hub-item.
Due-order coverage = min(firm due, usable stock + allocation) / firm due, per site-item, then summed.
"""
import numpy as np
import pandas as pd

from common import OUT, backend, read, sql, write_json

BK = backend('cuDF')
site = sql('select site_id, hub_id from dim_site')
item = sql('select item_id, family_cd from dim_item')
hub = sql('select hub_id, hub_cd from dim_hub')
plans = sql('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
al = sql('select plan_id, site_id, item_id, qty_alloc from alloc_line')
plan = al[al.plan_id == cur.plan_id].drop(columns='plan_id').merge(site, on='site_id').merge(item, on='item_id')

asn = read('q1_asn_revised.parquet')
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).agg(asn_units=('qty_ship', 'sum'), expected_units=('qty_expected', 'sum'), kestrel=('kestrel', 'max'))


def largest_remainder(df, total_col, weight_col, group):
    """Integer split of a group total proportional to weights; deterministic tie-break by site_id."""
    df = df.copy()
    w = df.groupby(group)[weight_col].transform('sum')
    raw = np.where(w > 0, df[total_col] * df[weight_col] / w.where(w > 0, 1), 0.0)
    base = np.floor(raw + 1e-9)
    df['_base'], df['_frac'] = base, raw - base
    left = (df.groupby(group)[total_col].transform('first') - df.groupby(group)['_base'].transform('sum')).round().astype(int)
    df = df.sort_values(group + ['_frac', 'site_id'], ascending=[True] * len(group) + [False, True])
    rank = df.groupby(group).cumcount()
    df['units'] = (df._base + (rank < left.loc[df.index]).astype(int)).astype(int)
    return df.drop(columns=['_base', '_frac']).sort_index()


plan = plan.merge(arr, on=['hub_id', 'item_id'], how='left')
recon = {'plan_units': int(plan.qty_alloc.sum()),
         'plan_hub_items': int(plan[['hub_id', 'item_id']].drop_duplicates().shape[0]),
         'asn_units_by_cutoff_same_hub_items': int(arr.asn_units.sum()),
         'hub_items_where_plan_equals_original_asn': int((plan.groupby(['hub_id', 'item_id']).qty_alloc.sum().values ==
                                                          plan.groupby(['hub_id', 'item_id']).asn_units.first().values).sum())}
plan = largest_remainder(plan, 'expected_units', 'qty_alloc', ['hub_id', 'item_id']).rename(columns={'units': 'realized_units'})
assert (plan.groupby(['hub_id', 'item_id']).realized_units.sum().values == plan.groupby(['hub_id', 'item_id']).expected_units.first().values).all()
plan[['site_id', 'item_id', 'hub_id', 'family_cd', 'qty_alloc', 'realized_units', 'kestrel']].to_parquet(OUT / 'q2_plan_realized.parquet', index=False)

# ---- due-order coverage
firm = read('q1_firm_due.parquet').merge(read('q1_usable_stock.parquet'), on=['site_id', 'item_id'], how='left').fillna({'usable_ea': 0})
cov = firm.merge(plan[['site_id', 'item_id', 'qty_alloc', 'realized_units']], on=['site_id', 'item_id'], how='left').fillna({'qty_alloc': 0, 'realized_units': 0})
cov = cov.merge(site, on='site_id').merge(item, on='item_id').merge(hub, on='hub_id')
cov['kestrel_item'] = cov.family_cd.isin(['FRAME', 'SENSOR'])
cov['net_need'] = (cov.firm_units - cov.usable_ea).clip(lower=0)
for v, col in [('paper', 'qty_alloc'), ('realized', 'realized_units')]:
    cov[f'covered_{v}'] = np.minimum(cov.firm_units, cov.usable_ea + cov[col])
    cov[f'short_{v}'] = cov.firm_units - cov[f'covered_{v}']
    # priority units are served first within a site-item (contract rule), so priority short = max(0, prio - covered)
    cov[f'prio_short_{v}'] = (cov.prio_units - cov[f'covered_{v}']).clip(lower=0)
cov.to_parquet(OUT / 'q2_coverage.parquet', index=False)


def summarize(g):
    s = cov.groupby(g).agg(firm_units=('firm_units', 'sum'), usable_ea=('usable_ea', 'sum'), net_need=('net_need', 'sum'),
                           plan_paper=('qty_alloc', 'sum'), plan_realized=('realized_units', 'sum'),
                           covered_paper=('covered_paper', 'sum'), covered_realized=('covered_realized', 'sum'),
                           short_paper=('short_paper', 'sum'), short_realized=('short_realized', 'sum'),
                           prio_units=('prio_units', 'sum'), prio_short_realized=('prio_short_realized', 'sum')).reset_index()
    s['coverage_paper'] = (s.covered_paper / s.firm_units).round(4)
    s['coverage_realized'] = (s.covered_realized / s.firm_units).round(4)
    return s


fam = summarize('family_cd')
fam.to_csv(OUT / 'q2_coverage_by_family.csv', index=False)
by_hub_fam_plan = plan.merge(hub, on='hub_id').groupby(['hub_cd', 'family_cd'], as_index=False).agg(paper=('qty_alloc', 'sum'), realized=('realized_units', 'sum'))
by_hub_fam_plan.to_csv(OUT / 'q2_plan_by_hub_family.csv', index=False)

need_items = cov[cov.net_need > 0]
T = lambda c: int(cov[c].sum())
out = {
    'backend': BK,
    'current_plan': cur.to_dict(), 'other_plans': plans[plans.plan_id != cur.plan_id].to_dict('records'),
    'wip_v4_vs_rel_v3_ratio': float((al[al.plan_id == 3].qty_alloc.sum() / al[al.plan_id == cur.plan_id].qty_alloc.sum()).round(4)),
    'reconciliation': recon,
    'plan_lines': int(len(plan)), 'plan_sites': int(plan.site_id.nunique()), 'plan_items': int(plan.item_id.nunique()),
    'plan_units_paper': int(plan.qty_alloc.sum()), 'plan_units_realized': int(plan.realized_units.sum()),
    'paper_minus_realized_kestrel': int(plan.loc[plan.kestrel, 'qty_alloc'].sum() - plan.loc[plan.kestrel, 'realized_units'].sum()),
    'by_family_plan': plan.groupby('family_cd').agg(paper=('qty_alloc', 'sum'), realized=('realized_units', 'sum')).astype(int).reset_index().to_dict('records'),
    'coverage': {
        'firm_site_items': int(len(cov)), 'firm_units': T('firm_units'),
        'covered_by_stock_alone': int(np.minimum(cov.firm_units, cov.usable_ea).sum()),
        'site_items_needing_supply': int(len(need_items)), 'net_need_units': int(need_items.net_need.sum()),
        'site_items_needing_supply_with_any_plan_alloc': int((need_items.qty_alloc > 0).sum()),
        'covered_paper': T('covered_paper'), 'coverage_paper': round(T('covered_paper') / T('firm_units'), 4),
        'covered_realized': T('covered_realized'), 'coverage_realized': round(T('covered_realized') / T('firm_units'), 4),
        'short_paper': T('short_paper'), 'short_realized': T('short_realized'),
        'priority_units': T('prio_units'), 'priority_short_realized': T('prio_short_realized'),
        'site_items_short_realized': int((cov.short_realized > 0).sum()),
        'plan_units_landing_on_firm_net_need_realized': int(np.minimum(need_items.net_need, need_items.realized_units).sum()),
    },
    'coverage_by_family': fam.to_dict('records'),
    'files': ['outputs/q2_plan_realized.parquet', 'outputs/q2_coverage.parquet', 'outputs/q2_coverage_by_family.csv', 'outputs/q2_plan_by_hub_family.csv'],
}
write_json('q2_current_plan.json', out)
print(out['coverage'])
