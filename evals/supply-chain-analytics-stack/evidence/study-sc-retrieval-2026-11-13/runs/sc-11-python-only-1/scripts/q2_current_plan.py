# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current allocation plan (highest-version REL plan) and projected firm-due coverage."""
import numpy as np
import pandas as pd
from common import *

plans = sql('select * from alloc_plan')
rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
plan_id = int(rel.plan_id)
al = sql('select plan_id, site_id, item_id, qty_alloc from alloc_line')
base = pd.read_csv(OUT / 'q1_site_item_base.csv')
supply = pd.read_csv(OUT / 'q1_supply_hub_item.csv')
plan_totals = al.groupby('plan_id').qty_alloc.agg(['size', 'sum']).reset_index().merge(plans, on='plan_id')

cur = al[al.plan_id == plan_id].drop(columns='plan_id').merge(base[['site_id', 'item_id', 'hub_id', 'family_cd']], on=['site_id', 'item_id'], how='left')
# rule detection: plan qty per hub-item vs ASN arriving, and equal split among plan sites
hi = cur.groupby(['hub_id', 'item_id']).agg(plan_qty=('qty_alloc', 'sum'), n_sites=('site_id', 'size'), spread=('qty_alloc', lambda s: s.max() - s.min())).reset_index()
hi = hi.merge(supply, on=['hub_id', 'item_id'], how='left')
rule = {'hub_items': int(len(hi)), 'plan_equals_asn_arriving': int((hi.plan_qty == hi.qty_asn).sum()),
        'equal_split_max_spread_le_1': int((hi.spread <= 1).sum()),
        'hub_items_with_arriving_supply': int(len(supply)), 'supply_hub_items_not_in_plan': int(len(supply) - supply.merge(hi[['hub_id', 'item_id']]).shape[0])}


def equal_split(df, qty_col):
    """Current rule re-applied: equal split of hub-item qty across the plan's sites, remainder to lowest site_id."""
    df = df.sort_values(['hub_id', 'item_id', 'site_id']).copy()
    df['n'] = df.groupby(['hub_id', 'item_id']).site_id.transform('size')
    df['rank'] = df.groupby(['hub_id', 'item_id']).cumcount()
    q = df[qty_col].astype(int)
    df['units'] = q // df.n + (df['rank'] < q % df.n).astype(int)
    return df.drop(columns=['n', 'rank'])

check = equal_split(cur.merge(hi[['hub_id', 'item_id', 'qty_asn']]), 'qty_asn')
rule['equal_split_rule_reproduces_plan_rows'] = int((check.units == check.qty_alloc).sum())
rule['plan_rows'] = int(len(check))

proj = equal_split(cur.merge(hi[['hub_id', 'item_id', 'qty_revised', 'qty_notice_only']]), 'qty_revised').rename(columns={'units': 'alloc_current_rule_revised'})
out = base.merge(proj[['site_id', 'item_id', 'qty_alloc', 'alloc_current_rule_revised']], on=['site_id', 'item_id'], how='left')
out[['qty_alloc', 'alloc_current_rule_revised']] = out[['qty_alloc', 'alloc_current_rule_revised']].fillna(0).astype(int)


def coverage(df, alloc_col):
    avail = df.usable_stock + df[alloc_col]
    cov = np.minimum(df.firm_due, avail)
    short = df.firm_due - cov
    return cov, short

out['covered_plan_paper'], out['short_plan_paper'] = coverage(out, 'qty_alloc')
out['covered_current_rule_revised'], out['short_current_rule_revised'] = coverage(out, 'alloc_current_rule_revised')
out['covered_stock_only'], out['short_stock_only'] = coverage(out.assign(z=0), 'z')
out = out.rename(columns={'qty_alloc': 'alloc_rel_plan'})
write_csv(out, 'q2_current_plan_site_item.csv')

fd = out.firm_due.sum()
dem = out[out.firm_due > 0]
summ = {
    'plans': plan_totals.to_dict('records'), 'current_plan': {'plan_id': plan_id, 'version': int(rel.version), 'status': rel.status_cd, 'created': rel.created_ts,
                                                              'reason': 'highest version with status REL per SOP-114 (DOC-05444); plan 3 v4 is WIP draft, plan 1 v2 ARC'},
    'rule_detection': rule,
    'plan_units_total': int(out.alloc_rel_plan.sum()),
    'plan_units_kestrel_families': int(out.loc[out.family_cd.isin(['FRAME', 'SENSOR']), 'alloc_rel_plan'].sum()),
    'current_rule_on_revised_supply_units': int(out.alloc_current_rule_revised.sum()),
    'firm_due_units': int(fd), 'firm_due_site_items': int(len(dem)),
    'firm_due_site_items_without_plan_line': int(((dem.alloc_rel_plan == 0)).sum()),
    'coverage': {
        'stock_only': {'units_covered': int(out.covered_stock_only.sum()), 'pct': float(out.covered_stock_only.sum() / fd), 'site_items_short': int((out.short_stock_only > 0).sum()), 'units_short': int(out.short_stock_only.sum())},
        'rel_plan_as_written_(ASN_qty, not achievable)': {'units_covered': int(out.covered_plan_paper.sum()), 'pct': float(out.covered_plan_paper.sum() / fd), 'site_items_short': int((out.short_plan_paper > 0).sum()), 'units_short': int(out.short_plan_paper.sum())},
        'current_rule_on_revised_supply_(projected)': {'units_covered': int(out.covered_current_rule_revised.sum()), 'pct': float(out.covered_current_rule_revised.sum() / fd), 'site_items_short': int((out.short_current_rule_revised > 0).sum()), 'units_short': int(out.short_current_rule_revised.sum())},
    },
    'by_family': out.groupby('family_cd')[['firm_due', 'usable_stock', 'alloc_rel_plan', 'alloc_current_rule_revised', 'short_plan_paper', 'short_current_rule_revised']].sum().reset_index().to_dict('records'),
}
write_json('q2_summary.json', summ)
print(json.dumps(summ, indent=1, default=str))
