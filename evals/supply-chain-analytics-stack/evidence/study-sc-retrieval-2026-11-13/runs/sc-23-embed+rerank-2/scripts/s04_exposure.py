# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's rule on actual arrivals, why, and dependence on Kestrel (sup_id 1).
Firm (observed orders) and advisory forecast exposure are reported separately."""
import json
import numpy as np
import pandas as pd
from common import read, OUT, backend, write_json, NEED_BY

p = pd.read_csv(OUT / 'q2_plan_site_item.csv')
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
hub = read('dim_hub'); site = read('dim_site')
any_asn = asn.groupby(['hub_id', 'item_id'], as_index=False).agg(eta=('eta_dt', 'min'), asn_sup=('sup_id', 'first'))
p = p.merge(any_asn, on=['hub_id', 'item_id'], how='left')
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).qty_rev.sum().rename(columns={'qty_rev': 'hub_arrival'})
p = p.merge(arr, on=['hub_id', 'item_id'], how='left')
p['hub_arrival'] = p.hub_arrival.fillna(0)
hub_firm_net = p.groupby(['hub_id', 'item_id']).firm_net_need.transform('sum')

p['short_rev'] = p.firm_due - p.firm_cov_rev
p['short_plan'] = p.firm_due - p.firm_cov_plan


def reason(r):
    if r.short_rev <= 0:
        return 'covered'
    if pd.isna(r.eta):
        return 'no_ASN_for_hub_item'
    if r.eta > '2026-11-01':
        return 'ASN_arrives_after_cutoff'
    if r.short_plan == 0:
        return 'kestrel_cut' if r.asn_sup == 1 else 'other'
    return 'equal_split_ignores_need' if r.hub_arrival >= r.hub_firm_net else 'hub_arrival_below_firm_net_need'


p['hub_firm_net'] = hub_firm_net
F = p[p.firm_due > 0].copy()
F['reason'] = F.apply(reason, axis=1)
F[F.short_rev > 0].to_csv(OUT / 'q3_firm_short_site_items.csv', index=False)

# forecast-week exposure (advisory BASE wk 2026-11-02 — kept separate from firm)
p['avail_after_firm_rev'] = (p.usable_ea + p.alloc_rule_revised - p.firm_due).clip(lower=0)
p['avail_after_firm_plan'] = (p.usable_ea + p.alloc_plan - p.firm_due).clip(lower=0)

# Kestrel dependence per site: share of arriving units (current rule, revised) and of planned units from sup 1
p['kest'] = p.asn_sup == 1
site_dep = p.groupby('site_id').apply(lambda g: pd.Series(dict(
    planned_units=g.alloc_plan.sum(), planned_kestrel=g.alloc_plan[g.kest].sum(),
    revised_units=g.alloc_rule_revised.sum(), revised_kestrel=g.alloc_rule_revised[g.kest].sum(),
    firm_due=g.firm_due.sum(), firm_short_rev=g.short_rev.sum(), firm_short_plan=g.short_plan.sum(),
    firm_due_kestrel_families=g.firm_due[g.family_cd.isin(['FRAME', 'SENSOR'])].sum(),
    firm_short_kestrel_families=g.short_rev[g.family_cd.isin(['FRAME', 'SENSOR'])].sum()))).reset_index()
site_dep = site_dep.merge(site[['site_id', 'site_cd', 'hub_id', 'region_cd']], on='site_id').merge(hub[['hub_id', 'hub_cd']], on='hub_id')
site_dep['kestrel_share_planned'] = site_dep.planned_kestrel / site_dep.planned_units.where(site_dep.planned_units > 0)
site_dep['units_cut'] = site_dep.planned_units - site_dep.revised_units
site_dep['firm_coverage_rev'] = 1 - site_dep.firm_short_rev / site_dep.firm_due.where(site_dep.firm_due > 0)
site_dep.to_csv(OUT / 'q3_site_exposure.csv', index=False)

hub_x = F.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), short=('short_rev', 'sum'), short_plan=('short_plan', 'sum')).reset_index() \
    .merge(hub[['hub_id', 'hub_cd']])
cut = p.groupby('hub_id').agg(plan=('alloc_plan', 'sum'), rev=('alloc_rule_revised', 'sum')).reset_index()
hub_x = hub_x.merge(cut, on='hub_id'); hub_x['units_cut'] = hub_x.plan - hub_x.rev
hub_x['in_notice'] = hub_x.hub_cd.isin(asn[asn.revised].hub_cd.unique())
hub_x.to_csv(OUT / 'q3_hub_exposure.csv', index=False)
hf = F.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), short=('short_rev', 'sum')).reset_index()
hf.to_csv(OUT / 'q3_hub_family_exposure.csv', index=False)
fam = F.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short_rev=('short_rev', 'sum'), short_plan=('short_plan', 'sum')).reset_index()
fam_cut = p.groupby('family_cd').agg(plan=('alloc_plan', 'sum'), rev=('alloc_rule_revised', 'sum'),
                                     fcst_wk1=('fcst_base_wk1', 'sum'), avail_rev=('avail_after_firm_rev', 'sum'),
                                     avail_plan=('avail_after_firm_plan', 'sum')).reset_index()
fam = fam.merge(fam_cut, on='family_cd')
fam['base_wk1_cover_rev'] = np.minimum(1, fam.avail_rev / fam.fcst_wk1)
reasons = F[F.short_rev > 0].groupby('reason').agg(site_items=('site_id', 'size'), units=('short_rev', 'sum')).reset_index()
prio = F[F.firm_prio > 0][['site_id', 'item_id', 'family_cd', 'hub_id', 'firm_due', 'firm_prio', 'usable_ea', 'alloc_plan',
                           'alloc_rule_revised', 'short_rev', 'eta', 'reason']]
top_sites = site_dep.sort_values('firm_short_rev', ascending=False).head(15)
# with the same arrivals, how much firm shortfall is avoidable within the hub (supply exists, rule mis-splits)
avoidable = F[F.reason.isin(['equal_split_ignores_need', 'kestrel_cut', 'hub_arrival_below_firm_net_need'])]
summary = dict(
    backend=backend(), population='site-items with firm due orders (R/STD, req_dt<=2026-11-02)',
    firm_short_reasons=reasons.to_dict('records'), by_family=fam.to_dict('records'),
    hubs_most_short=hub_x.sort_values('short', ascending=False).head(10).to_dict('records'),
    hubs_in_notice=int(hub_x.in_notice.sum()),
    units_cut_in_notice_hubs=int(hub_x[hub_x.in_notice].units_cut.sum()), units_cut_other_hubs=int(hub_x[~hub_x.in_notice].units_cut.sum()),
    sites_with_firm_short=int((site_dep.firm_short_rev > 0).sum()), sites_total=len(site_dep),
    sites_kestrel_share_planned=site_dep.kestrel_share_planned.describe().round(4).to_dict(),
    sites_losing_units=int((site_dep.units_cut > 0).sum()),
    top_sites=top_sites.to_dict('records'), priority_firm_items=prio.to_dict('records'),
    firm_short_fixable_with_same_hub_arrivals_units=int(avoidable.short_rev.sum()),
)
write_json('q3_summary.json', summary)
print(json.dumps({k: summary[k] for k in ['firm_short_reasons', 'by_family', 'hubs_in_notice', 'units_cut_in_notice_hubs',
                                          'units_cut_other_hubs', 'sites_with_firm_short', 'sites_kestrel_share_planned',
                                          'sites_losing_units', 'priority_firm_items', 'firm_short_fixable_with_same_hub_arrivals_units']}, indent=1, default=str))
print(hub_x.sort_values('short', ascending=False).head(8).to_string())
print(top_sites[['site_cd', 'hub_cd', 'firm_due', 'firm_short_rev', 'firm_short_plan', 'kestrel_share_planned', 'units_cut']].to_string())
