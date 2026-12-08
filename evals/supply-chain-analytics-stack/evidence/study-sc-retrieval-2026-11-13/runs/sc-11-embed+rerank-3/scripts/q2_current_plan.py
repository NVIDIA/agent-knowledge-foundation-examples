# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current allocation plan (highest-version REL plan per SOP-114) and its projected firm due-order coverage.
Coverage is computed twice: (a) the plan as written (it allocates original ASN quantities), and (b) the same
rule (observed: near-equal split of each hub-item ASN across the hub's stocking sites) applied to the
governing arriving quantities after KCL-2026-118 / R1. Outputs: outputs/q2_plan_site_item.parquet, outputs/q2_summary.json"""
import numpy as np
import pandas as pd

from common import OUT, backend, read, write_json

plans = read('alloc_plan'); al = read('alloc_line')
rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
plan_id = int(rel.plan_id)
base = pd.read_parquet(OUT / 'q1_site_item.parquet')
sup = pd.read_parquet(OUT / 'q1_hub_item_supply.parquet')
site = read('dim_site')

pl = al[al.plan_id == plan_id].merge(site[['site_id', 'hub_id']], on='site_id')
chk = pl.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum().merge(sup, on=['hub_id', 'item_id'], how='left')
rule = {'plan_total_equals_original_asn_share': float((chk.qty_alloc == chk.asn_qty).mean()),
        'plan_hub_items': len(chk), 'in_window_hub_items': len(sup),
        'in_window_hub_items_without_plan_lines': int(len(sup) - len(chk)),
        'units_in_window_without_plan_lines': int(sup.arriving.sum() - sup.merge(chk[['hub_id', 'item_id']]).arriving.sum())}
g = pl.groupby(['hub_id', 'item_id']).qty_alloc
dev = (pl.qty_alloc - g.transform('sum') / g.transform('size')).abs()
rule['max_abs_deviation_from_equal_split'] = float(dev.max())
rule['inferred_rule'] = 'equal split of the original ASN quantity across the hub\'s stocking sites (largest remainder), independent of orders, stock or forecast'


def equal_split(df, qty_col):
    """Current rule re-applied to a quantity: equal integer split with largest remainder, deterministic by site_id."""
    df = df.sort_values(['hub_id', 'item_id', 'site_id']).copy()
    n = df.groupby(['hub_id', 'item_id']).site_id.transform('size')
    q = df[qty_col]
    floor = (q // n).astype(int)
    rank = df.groupby(['hub_id', 'item_id']).cumcount()
    df['alloc'] = floor + (rank < (q - floor * n)).astype(int)
    return df


u = pl[['site_id', 'item_id', 'hub_id', 'qty_alloc']].merge(sup[['hub_id', 'item_id', 'arriving', 'asn_qty']], on=['hub_id', 'item_id'], how='left')
u = equal_split(u, 'arriving').rename(columns={'alloc': 'alloc_rule_on_arrivals'})
u['rule_replay_matches_plan'] = equal_split(u, 'asn_qty')['alloc'].values == u.sort_values(['hub_id', 'item_id', 'site_id']).qty_alloc.values
rule['rule_replay_exact_match_share'] = float(u.rule_replay_matches_plan.mean())
d = base.merge(u[['site_id', 'item_id', 'qty_alloc', 'alloc_rule_on_arrivals']], on=['site_id', 'item_id'], how='left')
d[['qty_alloc', 'alloc_rule_on_arrivals']] = d[['qty_alloc', 'alloc_rule_on_arrivals']].fillna(0).astype(int)


def coverage(d, col):
    f = d[d.firm_due > 0]
    covered = np.minimum(f.firm_due, f.usable_ea + f[col])
    short = f.firm_due - covered
    fam = f.assign(covered=covered, short=short).groupby('family_cd').agg(firm_due=('firm_due', 'sum'), covered=('covered', 'sum'), short=('short', 'sum'))
    fam['coverage'] = (fam.covered / fam.firm_due).round(4)
    return {'firm_due_units': int(f.firm_due.sum()), 'covered_units': int(covered.sum()), 'short_units': int(short.sum()),
            'coverage': round(float(covered.sum() / f.firm_due.sum()), 4),
            'site_items_with_firm_due': len(f), 'site_items_short': int((short > 0).sum()),
            'sites_short': int(f[short > 0].site_id.nunique()),
            'stock_only_coverage': round(float(np.minimum(f.firm_due, f.usable_ea).sum() / f.firm_due.sum()), 4),
            'allocated_units_total': int(d[col].sum()),
            'allocated_to_site_items_without_firm_need': int(d.loc[d.net_firm_need == 0, col].sum()),
            'by_family': fam.reset_index().to_dict('records')}


d['short_as_written'] = (d.firm_due - np.minimum(d.firm_due, d.usable_ea + d.qty_alloc))
d['short_rule_on_arrivals'] = (d.firm_due - np.minimum(d.firm_due, d.usable_ea + d.alloc_rule_on_arrivals))
d.to_parquet(OUT / 'q2_plan_site_item.parquet', index=False)
by_site = d.groupby('site_id').agg(alloc=('qty_alloc', 'sum'), firm_due=('firm_due', 'sum')).reset_index()
out = {'backend': backend('cuDF'),
       'plan_status_table': plans.to_dict('records'),
       'current_plan': {'plan_id': plan_id, 'version': int(rel.version), 'status': rel.status_cd, 'created': rel.created_ts,
                        'why': 'SOP-114: current plan = highest version with status REL; plan 3 v4 is WIP (draft), plan 1 v2 is ARC'},
       'plan_lines': int(len(pl)), 'plan_units': int(pl.qty_alloc.sum()), 'plan_sites': int(pl.site_id.nunique()), 'plan_items': int(pl.item_id.nunique()),
       'rule': rule,
       'coverage_as_written': coverage(d, 'qty_alloc'),
       'coverage_rule_on_governing_arrivals': coverage(d, 'alloc_rule_on_arrivals'),
       'plan_units_not_arriving': int(d.qty_alloc.sum() - d.alloc_rule_on_arrivals.sum()),
       'other_plans_units': {int(k): int(v) for k, v in al.groupby('plan_id').qty_alloc.sum().items()}}
write_json('q2_summary.json', out)
import json; print(json.dumps({k: v for k, v in out.items() if k not in ('plan_status_table',)}, indent=1, default=str)[:4000])
