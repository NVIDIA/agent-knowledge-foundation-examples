# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current plan = highest-version REL plan (SOP-114, DOC-00762).

Projected firm due-order coverage per site-item = min(firm due, usable stock + allocation), with P1 orders served first
from the site's stock. Two views:
  as_written : plan quantities as released (built on the ASN table's original quantities)
  as_arrives : the same released rule re-applied to what will actually arrive (formal Kestrel notice + R1)
"""
import json

import numpy as np
import pandas as pd

from common import OUT, backend, q, read, write_json

summary = json.load(open(OUT / 'q1_summary.json'))
plan_id = int(summary['current_plan']['plan_id'])

sites = q('select site_id, hub_id from dim_site')
items = q('select item_id, family_cd from dim_item')
plan = q('select site_id, item_id, qty_alloc from alloc_line where plan_id = ?', (plan_id,)).merge(sites, on='site_id')
allplans = q('select plan_id, sum(qty_alloc) units, count(*) lines from alloc_line group by plan_id')

sup = read('q1_supply_asn.csv')
arr = sup[sup.arrives_by_need_by]
hub_sup = arr.groupby(['hub_id', 'item_id']).agg(asn_qty=('qty_ship', 'sum'), eff_qty=('qty_effective', 'sum')).reset_index()

# ---- infer the released rule: equal split of the hub-item ASN quantity across the plan's sites ----
g = plan.groupby(['hub_id', 'item_id'])
plan['n_sites'] = g.qty_alloc.transform('size')
plan['hub_total'] = g.qty_alloc.transform('sum')
plan['equal_split'] = plan.hub_total / plan.n_sites
rule_fit = {'max_abs_dev_from_equal_split': float((plan.qty_alloc - plan.equal_split).abs().max()),
            'share_lines_within_1_unit': float(((plan.qty_alloc - plan.equal_split).abs() < 1).mean())}
chk = plan.groupby(['hub_id', 'item_id']).qty_alloc.sum().reset_index().merge(hub_sup, on=['hub_id', 'item_id'], how='outer')
rule_fit['plan_hub_items'] = int(chk.qty_alloc.notna().sum())
rule_fit['plan_total_equals_asn_qty_hub_items'] = int((chk.qty_alloc == chk.asn_qty).sum())
rule_fit['arriving_hub_items_not_in_plan'] = int((chk.qty_alloc.isna() & chk.asn_qty.notna()).sum())
rule_fit['arriving_units_not_in_plan_asn'] = int(chk.loc[chk.qty_alloc.isna(), 'asn_qty'].sum())
rule_fit['arriving_units_not_in_plan_effective'] = int(chk.loc[chk.qty_alloc.isna(), 'eff_qty'].sum())


def apply_rule(plan, hub_supply, col):
    """Current rule on a given supply: pro-rata to the released plan's site shares, integer largest remainder."""
    p = plan[['site_id', 'item_id', 'hub_id', 'qty_alloc']].merge(hub_supply[['hub_id', 'item_id', col]], on=['hub_id', 'item_id'], how='left')
    p[col] = p[col].fillna(0)
    share = p.qty_alloc / p.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    raw = share * p[col]
    base = np.floor(raw)
    rem = (p.assign(base=base).groupby(['hub_id', 'item_id']).base.transform('sum'))
    left = (p[col] - rem).round().astype(int)
    frac = raw - base
    rank = p.assign(frac=frac).sort_values(['frac', 'site_id'], ascending=[False, True]).groupby(['hub_id', 'item_id']).cumcount()
    p['units'] = (base + (rank.reindex(p.index) < left).astype(int)).astype(int)
    return p[['site_id', 'item_id', 'units']]


def coverage(alloc, label):
    """Firm due-order coverage at site-item level; P1 served first from stock and allocation."""
    firm = read('q1_firm_orders.csv')
    firm['p1'] = firm.effective_tier == 'P1'
    dem = firm.pivot_table(index=['site_id', 'item_id'], columns='p1', values='qty_ord', aggfunc='sum', fill_value=0)
    dem = dem.rename(columns={True: 'firm_p1', False: 'firm_other'}).reset_index()
    for c in ['firm_p1', 'firm_other']:
        if c not in dem:
            dem[c] = 0
    stock = read('q1_usable_stock.csv')
    d = dem.merge(stock, on=['site_id', 'item_id'], how='left').merge(alloc, on=['site_id', 'item_id'], how='left')
    d = d.fillna({'usable_ea': 0, 'units': 0}).merge(sites, on='site_id').merge(items, on='item_id')
    avail = d.usable_ea + d.units
    d['cov_p1'] = np.minimum(d.firm_p1, avail)
    d['cov_other'] = np.minimum(d.firm_other, avail - d.cov_p1)
    d['firm'] = d.firm_p1 + d.firm_other
    d['covered'] = d.cov_p1 + d.cov_other
    d['short'] = d.firm - d.covered
    d['short_p1'] = d.firm_p1 - d.cov_p1
    d['scenario'] = label
    return d


plan_as_written = plan[['site_id', 'item_id', 'qty_alloc']].rename(columns={'qty_alloc': 'units'})
plan_as_arrives = apply_rule(plan, hub_sup, 'eff_qty')
plan_as_arrives.to_csv(OUT / 'q2_current_rule_as_arrives.csv', index=False)
cw, ca = coverage(plan_as_written, 'as_written'), coverage(plan_as_arrives, 'as_arrives')
cov = pd.concat([cw, ca])
cov.to_csv(OUT / 'q2_firm_coverage_site_item.csv', index=False)


def summarize(d):
    return {'firm_units': int(d.firm.sum()), 'covered_units': int(d.covered.sum()), 'short_units': int(d.short.sum()),
            'coverage_pct': round(100 * d.covered.sum() / d.firm.sum(), 2),
            'p1_firm_units': int(d.firm_p1.sum()), 'p1_short_units': int(d.short_p1.sum()),
            'site_items_with_firm': len(d), 'site_items_short': int((d.short > 0).sum()),
            'sites_short': int(d.loc[d.short > 0, 'site_id'].nunique()),
            'covered_by_stock_alone_units': int(np.minimum(d.firm, d.usable_ea).sum())}


by_family = cov.groupby(['scenario', 'family_cd']).agg(firm=('firm', 'sum'), covered=('covered', 'sum'), short=('short', 'sum')).reset_index()
by_family['coverage_pct'] = (100 * by_family.covered / by_family.firm).round(2)
by_family.to_csv(OUT / 'q2_coverage_by_family.csv', index=False)
in_plan = cw.merge(plan[['site_id', 'item_id']].assign(has_line=True), on=['site_id', 'item_id'], how='left').has_line.fillna(False)
pa = plan_as_written.merge(sites, on='site_id').merge(items, on='item_id')
write_json('q2_summary.json', {
    'backend': backend(), 'current_plan': summary['current_plan'], 'all_plans_units': allplans.to_dict('records'),
    'released_rule_inferred': rule_fit,
    'plan_units_as_written': int(plan.qty_alloc.sum()), 'plan_units_as_arrives': int(plan_as_arrives.units.sum()),
    'plan_lines': len(plan), 'plan_sites': int(plan.site_id.nunique()), 'plan_items': int(plan.item_id.nunique()),
    'plan_units_by_family_as_written': pa.groupby('family_cd').units.sum().astype(int).to_dict(),
    'firm_site_items_with_plan_line': int(in_plan.sum()), 'firm_site_items_without_plan_line': int((~in_plan).sum()),
    'coverage_as_written': summarize(cw), 'coverage_as_arrives': summarize(ca),
    'coverage_by_family': by_family.to_dict('records'),
})
print(json.dumps({'w': summarize(cw), 'a': summarize(ca), 'rule': rule_fit}, indent=1))
