# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current allocation plan (highest-version REL per SOP-114) and its projected firm due-order coverage,
(a) as written (it allocates ASN quantities, which SOP-114 says are not updated for supplier revisions) and
(b) under the same rule applied to what will actually arrive (formal revisions)."""
import json
import numpy as np
import pandas as pd
from common import read, OUT, backend, write_json

plans = read('alloc_plan')
rel = plans[plans.status_cd == 'REL'].sort_values('version')
cur = int(rel.iloc[-1].plan_id)
al = read('alloc_line'); al = al[al.plan_id == cur][['site_id', 'item_id', 'qty_alloc']]
panel = pd.read_csv(OUT / 'q1_site_item_panel.csv')
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).agg(
    qty_asn=('qty_ship', 'sum'), qty_rev=('qty_rev', 'sum'), sup_id=('sup_id', 'first'))


def equal_split(sites, supply_col):
    """Current rule inferred from the REL plan: each hub-item arrival split equally over the planning sites that
    carry the item in that hub (fcst_weekly population); integer remainder to the lowest site_ids."""
    s = sites.sort_values(['hub_id', 'item_id', 'site_id']).copy()
    n = s.groupby(['hub_id', 'item_id']).site_id.transform('size')
    r = s.groupby(['hub_id', 'item_id']).cumcount()
    q = s[supply_col] // n; rem = s[supply_col] - q * n
    s['alloc'] = (q + (r < rem)).astype(int)
    return s


pop = panel[['site_id', 'item_id', 'hub_id']].merge(arr, on=['hub_id', 'item_id'])
rule_asn = equal_split(pop, 'qty_asn')
chk = rule_asn.merge(al, on=['site_id', 'item_id'], how='outer')
rule_reproduces = bool((chk.alloc == chk.qty_alloc).all() and len(chk) == len(al))
rule_rev = equal_split(pop, 'qty_rev')[['site_id', 'item_id', 'alloc']].rename(columns={'alloc': 'alloc_rule_revised'})

p = panel.merge(al.rename(columns={'qty_alloc': 'alloc_plan'}), on=['site_id', 'item_id'], how='left') \
         .merge(rule_rev, on=['site_id', 'item_id'], how='left') \
         .merge(arr[['hub_id', 'item_id', 'sup_id']], on=['hub_id', 'item_id'], how='left')
p[['alloc_plan', 'alloc_rule_revised']] = p[['alloc_plan', 'alloc_rule_revised']].fillna(0).astype(int)
for tag, col in [('plan', 'alloc_plan'), ('rev', 'alloc_rule_revised')]:
    p[f'firm_cov_{tag}'] = np.minimum(p.firm_due, p.usable_ea + p[col])
p.to_csv(OUT / 'q2_plan_site_item.csv', index=False)

F = p[p.firm_due > 0]


def cov(df, tag):
    return dict(firm_due=int(df.firm_due.sum()), covered=int(df[f'firm_cov_{tag}'].sum()),
                coverage=round(df[f'firm_cov_{tag}'].sum() / max(df.firm_due.sum(), 1), 4),
                site_items_short=int((df[f'firm_cov_{tag}'] < df.firm_due).sum()),
                units_short=int((df.firm_due - df[f'firm_cov_{tag}']).sum()))


fam = []
for fc, g in F.groupby('family_cd'):
    fam.append(dict(family=fc, plan_as_written=cov(g, 'plan'), rule_on_actual_arrivals=cov(g, 'rev')))
stock_only = dict(covered=int(np.minimum(F.firm_due, F.usable_ea).sum()))
kest = p[p.sup_id == 1]
summary = dict(
    backend=backend(), plan_versions=plans.to_dict('records'), current_plan_id=cur,
    current_plan_reason='highest version with status REL (SOP-114); plan_id 3 v4 is WIP draft, plan_id 1 v2 ARC',
    plan_lines=len(al), plan_units=int(al.qty_alloc.sum()), plan_sites=int(al.site_id.nunique()),
    rule_inferred='equal split of each hub-item ASN qty (eta<=2026-11-01) over planning sites carrying the item; remainder to lowest site_id',
    rule_reproduces_plan_exactly=rule_reproduces,
    plan_units_vs_arrivals=dict(asn_units_by_cutoff=int(arr.qty_asn.sum()), revised_units_by_cutoff=int(arr.qty_rev.sum()),
                                plan_units_at_kestrel_hub_items=int(kest.alloc_plan.sum()),
                                arriving_units_at_kestrel_hub_items=int(kest.alloc_rule_revised.sum()),
                                hub_items_arriving_without_planning_sites=int(len(arr) - pop[['hub_id', 'item_id']].drop_duplicates().shape[0]),
                                units_arriving_without_planning_sites=int(arr.qty_rev.sum() - pop.drop_duplicates(['hub_id', 'item_id']).qty_rev.sum())),
    firm_coverage=dict(stock_only=stock_only, plan_as_written=cov(F, 'plan'), rule_on_actual_arrivals=cov(F, 'rev'), by_family=fam),
    firm_need_without_arrival_by_cutoff=dict(
        site_items=int(((F.firm_due > F.usable_ea) & (F.sup_id.isna())).sum()),
        units=int((F.firm_due - F.usable_ea).clip(lower=0)[F.sup_id.isna()].sum())),
    allocation_to_sites_without_firm_need_units=int(p[(p.firm_due <= p.usable_ea)].alloc_rule_revised.sum()),
)
write_json('q2_summary.json', summary)
print(json.dumps({k: v for k, v in summary.items() if k != 'plan_versions'}, indent=1))
