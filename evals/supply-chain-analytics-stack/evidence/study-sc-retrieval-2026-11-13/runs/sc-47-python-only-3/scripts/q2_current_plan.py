# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current plan = highest REL version (SOP-114). Infer its rule, and project
firm due-order coverage (a) as written (original ASN qty) and (b) as it would land once the formal Kestrel
revisions are applied with the same rule (equal split of each hub-item arrival across the hub's sites carrying it)."""
import numpy as np
import pandas as pd

from common import OUT, backend, con, q, write_json

c = con()
site = q('select site_id, hub_id from dim_site', c)
item = q('select item_id, family_cd from dim_item', c)
plans = q('select * from alloc_plan', c)
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
pid = int(cur.plan_id)
al = q(f'select site_id, item_id, qty_alloc from alloc_line where plan_id={pid}', c).merge(site, on='site_id')
stock = pd.read_parquet(OUT / 'q1_usable_stock.parquet')
firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
arr = asn[asn.by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).agg(asn_ea=('qty_ship', 'sum'), rev_ea=('qty_rev', 'sum'),
                                                                          sup_id=('sup_id', 'first'))

# --- infer the plan's rule: plan total per hub-item == ASN qty (pre-cut); split equally across carrying sites
g = al.groupby(['hub_id', 'item_id']).qty_alloc.agg(['sum', 'size', 'min', 'max']).reset_index().merge(arr, on=['hub_id', 'item_id'], how='left')
rule = dict(hub_items_in_plan=len(g), plan_total_equals_original_asn=int((g['sum'] == g.asn_ea).sum()),
            plan_total_equals_revised=int((g['sum'] == g.rev_ea).sum()),
            max_minus_min_within_hub_item_le_1=int(((g['max'] - g['min']) <= 1).sum()),
            plan_total_ea=int(al.qty_alloc.sum()), arriving_by_cutoff_original_ea=int(arr.asn_ea.sum()),
            arriving_by_cutoff_revised_ea=int(arr.rev_ea.sum()))
# hub-items arriving but no carrying site in the plan
noplan = arr.merge(g[['hub_id', 'item_id']], how='left', indicator=True).query('_merge=="left_only"')
rule['arriving_hub_items_without_carrying_site'] = len(noplan)
rule['arriving_ea_without_carrying_site_revised'] = int(noplan.rev_ea.sum())


def equal_split(carry, supply_col):
    """Current rule re-implemented: integer equal split, remainder to the lowest site_ids (matches plan +/-1)."""
    d = carry.merge(arr[['hub_id', 'item_id', supply_col]], on=['hub_id', 'item_id'], how='inner').sort_values(['hub_id', 'item_id', 'site_id'])
    n = d.groupby(['hub_id', 'item_id']).site_id.transform('size')
    rank = d.groupby(['hub_id', 'item_id']).cumcount()
    base = d[supply_col] // n
    rem = d[supply_col] - base * n
    d['units'] = (base + (rank < rem)).astype(int)
    return d[['site_id', 'item_id', 'hub_id', 'units']]


carry = al[['site_id', 'item_id', 'hub_id']]
replay = equal_split(carry, 'asn_ea').merge(al, on=['site_id', 'item_id', 'hub_id'])
rule['replay_equal_split_matches_plan_rows'] = int((replay.units == replay.qty_alloc).sum())
rule['replay_abs_diff_total'] = int((replay.units - replay.qty_alloc).abs().sum())
landed = equal_split(carry, 'rev_ea').rename(columns={'units': 'alloc_landed'})
landed.to_parquet(OUT / 'q2_current_rule_revised_alloc.parquet', index=False)


def coverage(alloc_df, col):
    keys = pd.concat([firm[['site_id', 'item_id']], alloc_df[['site_id', 'item_id']]]).drop_duplicates()
    d = keys.merge(firm, how='left').merge(stock, how='left').merge(alloc_df[['site_id', 'item_id', col]], how='left')
    d = d.fillna(0).merge(site, on='site_id').merge(item, on='item_id')
    d['avail'] = d.usable_ea + d[col]
    d['covered'] = np.minimum(d.firm_ea, d.avail)
    d['short'] = d.firm_ea - d.covered
    d['covered_stock_only'] = np.minimum(d.firm_ea, d.usable_ea)
    return d


as_written = coverage(al, 'qty_alloc')
as_landed = coverage(landed, 'alloc_landed')
as_landed.to_parquet(OUT / 'q2_coverage_current_rule_revised.parquet', index=False)


def summ(d):
    f = d[d.firm_ea > 0]
    return dict(firm_due_ea=int(f.firm_ea.sum()), covered_ea=int(f.covered.sum()), short_ea=int(f.short.sum()),
                unit_fill_rate=round(f.covered.sum() / f.firm_ea.sum(), 4),
                site_items_with_firm=len(f), site_items_short=int((f.short > 0).sum()),
                covered_by_stock_alone_ea=int(f.covered_stock_only.sum()))


fam = lambda d: d[d.firm_ea > 0].groupby('family_cd').agg(firm=('firm_ea', 'sum'), covered=('covered', 'sum'), short=('short', 'sum')).assign(fill=lambda x: (x.covered / x.firm).round(4))
res = dict(backend=backend(), current_plan=dict(plan_id=pid, version=int(cur.version), status=cur.status_cd, created=cur.created_ts),
           other_plans=plans[plans.plan_id != pid].to_dict('records'),
           rule_inference=rule,
           coverage_as_written_original_asn=summ(as_written),
           coverage_as_landed_revised_supply_same_rule=summ(as_landed),
           firm_due_in_plan_scope=int(as_written[(as_written.firm_ea > 0) & as_written.site_id.isin(al.site_id)].merge(al[['site_id','item_id']]).firm_ea.sum()),
           by_family_as_written=fam(as_written).reset_index().to_dict('records'),
           by_family_as_landed=fam(as_landed).reset_index().to_dict('records'))
# overallocation of Kestrel items vs what will arrive
k = g[g.sup_id == 1]
res['kestrel_plan_vs_revised'] = dict(plan_ea=int(k['sum'].sum()), revised_arrival_ea=int(k.rev_ea.sum()),
                                      plan_exceeds_arrival_ea=int((k['sum'] - k.rev_ea).sum()))
al.merge(item, on='item_id').groupby(['hub_id', 'family_cd']).qty_alloc.sum().unstack().to_csv(OUT / 'q2_plan_by_hub_family.csv')
write_json('q2_current_plan.json', res)
print(pd.Series(rule)); print(res['coverage_as_written_original_asn']); print(res['coverage_as_landed_revised_supply_same_rule'])
print(fam(as_written)); print(fam(as_landed)); print(res['kestrel_plan_vs_revised'])
