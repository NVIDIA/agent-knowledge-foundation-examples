# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under the realized current plan, why, and dependence on Kestrel (sup_id 1)."""
import numpy as np
import pandas as pd
from common import sql, write_json, write_csv

cov = pd.read_csv('outputs/q2_coverage_realized_site_item.csv')
plan = pd.read_csv('outputs/q2_current_plan_realized.csv')[['site_id', 'item_id', 'qty_alloc', 'realized']]
asn = pd.read_csv('outputs/q1_supply_asn.csv')
sites = sql('select s.site_id,s.site_nm,s.region_cd,s.hub_id,h.hub_cd from dim_site s join dim_hub h using(hub_id)')
src = sql('select hub_id,family_cd,sup_id from sourcing')

hub_item = asn.groupby(['hub_id', 'item_id']).apply(lambda g: pd.Series({
    'arriving': g.loc[g.arrives_by_cutoff, 'qty_planning'].sum(), 'asn_qty_arriving': g.loc[g.arrives_by_cutoff, 'qty_ship'].sum(),
    'late_qty': g.loc[~g.arrives_by_cutoff, 'qty_planning'].sum(), 'sup_id': g.sup_id.iloc[0],
    'revised': (g.qty_source != 'ASN table (no revision)').any()}), include_groups=False).reset_index()
c = cov.merge(sites, on='site_id').merge(plan, on=['site_id', 'item_id'], how='left').merge(hub_item, on=['hub_id', 'item_id'], how='left')
c = c.fillna({'arriving': 0, 'late_qty': 0, 'qty_alloc': 0, 'realized': 0, 'asn_qty_arriving': 0})
c['kestrel'] = c.family_cd.isin(['FRAME', 'SENSOR'])
s = c[c.short > 0].copy()

def reason(r):
    if r.arriving == 0:
        return 'no supply arriving by 2026-11-01 (ETA later)' if r.late_qty > 0 else 'no ASN for hub-item'
    if r.qty_alloc == 0:
        return 'supply arrives at hub but site has no line in current plan'
    if r.realized < r.qty_alloc:
        return 'site in plan; share cut by supplier revision'
    return 'site in plan; equal-split share below net need'
s['reason'] = s.apply(reason, axis=1)
write_csv('q3_short_site_items.csv', s[['site_id', 'site_nm', 'hub_id', 'hub_cd', 'item_id', 'family_cd', 'firm_due', 'priority_due', 'usable_stock', 'alloc', 'short', 'prio_short', 'arriving', 'late_qty', 'qty_alloc', 'reason', 'kestrel']])

# Can arriving supply at hub-item cover the total firm shortfall there (if reallocated)?
need_hi = c.assign(net=np.maximum(0, c.firm_due - c.usable_stock)).groupby(['hub_id', 'item_id']).agg(net_need=('net', 'sum'), arriving=('arriving', 'first')).reset_index()
need_hi['coverable'] = np.minimum(need_hi.net_need, need_hi.arriving)
reallocatable = {'firm_net_need_after_stock': int(need_hi.net_need.sum()), 'max_coverable_by_arrivals_if_targeted': int(need_hi.coverable.sum()),
                 'structural_gap_no_arrival_or_insufficient': int((need_hi.net_need - need_hi.coverable).sum())}

by_reason = s.groupby('reason').agg(site_items=('short', 'size'), short_units=('short', 'sum'), prio_short=('prio_short', 'sum')).reset_index()
by_family = c.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), prio_short=('prio_short', 'sum'), arriving=('arriving', 'sum')).reset_index()
by_family['coverage_pct'] = (100 * (1 - by_family.short / by_family.firm_due)).round(2)
by_hub = c.groupby(['hub_id', 'hub_cd']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), prio_short=('prio_short', 'sum'),
                                            short_sites=('site_id', lambda x: x[c.loc[x.index, 'short'] > 0].nunique())).reset_index()
by_hub['coverage_pct'] = (100 * (1 - by_hub.short / by_hub.firm_due)).round(2)
notice_hubs = set(asn[asn.qty_source != 'ASN table (no revision)'].hub_id)
by_hub['kestrel_notice_hub'] = by_hub.hub_id.isin(notice_hubs)
hub_fam = c.groupby(['hub_cd', 'family_cd']).short.sum().unstack().fillna(0).astype(int)
by_site = c.groupby(['site_id', 'site_nm', 'hub_cd']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), prio_short=('prio_short', 'sum'),
                                                          kestrel_due=('firm_due', lambda x: x[c.loc[x.index, 'kestrel']].sum()),
                                                          kestrel_short=('short', lambda x: x[c.loc[x.index, 'kestrel']].sum())).reset_index()
by_site['coverage_pct'] = (100 * (1 - by_site.short / by_site.firm_due)).round(2)
by_site['kestrel_due_share'] = (by_site.kestrel_due / by_site.firm_due).round(3)
by_site = by_site.sort_values(['prio_short', 'short'], ascending=False)
write_csv('q3_exposure_by_site.csv', by_site)
write_csv('q3_exposure_by_hub.csv', by_hub)
write_csv('q3_exposure_hub_family.csv', hub_fam.reset_index())

# Kestrel dependence: supply share and the effect of its revision
arr = asn[asn.arrives_by_cutoff]
kd = {'kestrel_share_of_arriving_units_planning': round(arr[arr.sup_id == 1].qty_planning.sum() / arr.qty_planning.sum(), 4),
      'kestrel_share_of_arriving_units_asn': round(arr[arr.sup_id == 1].qty_ship.sum() / arr.qty_ship.sum(), 4),
      'kestrel_families': src[src.sup_id == 1].family_cd.unique().tolist(), 'single_sourced_hub_family_pairs': int((src.groupby(['hub_id', 'family_cd']).size() == 1).sum()),
      'kestrel_firm_due_units': int(c[c.kestrel].firm_due.sum()), 'kestrel_short_units': int(c[c.kestrel].short.sum()),
      'kestrel_short_attributable_to_revision_units': int(s[s.reason == 'site in plan; share cut by supplier revision'].short.sum()),
      'kestrel_arriving_vs_firm_net_need_ratio': round(float(need_hi.merge(sql('select item_id,family_cd from dim_item'), on='item_id').query("family_cd in ['FRAME','SENSOR']").pipe(lambda d: d.arriving.sum() / d.net_need.sum())), 1)}
out = {'short_units': int(c.short.sum()), 'short_site_items': len(s), 'short_sites': int(s.site_id.nunique()), 'priority_short_units': int(c.prio_short.sum()),
       'priority_short_sites': int(s[s.prio_short > 0].site_id.nunique()),
       'by_reason': by_reason.to_dict('records'), 'by_family': by_family.to_dict('records'), 'reallocatable': reallocatable, 'kestrel_dependence': kd,
       'worst_hubs': by_hub.sort_values('short', ascending=False).head(5).to_dict('records'),
       'best_hubs': by_hub.sort_values('coverage_pct', ascending=False).head(3).to_dict('records'),
       'top_sites': by_site.head(10).to_dict('records'),
       'hub_coverage_range_pct': [float(by_hub.coverage_pct.min()), float(by_hub.coverage_pct.max())],
       'notice_vs_other_hub_coverage_pct': by_hub.groupby('kestrel_notice_hub').apply(lambda d: round(100 * (1 - d.short.sum() / d.firm_due.sum()), 2), include_groups=False).to_dict()}
write_json('q3_exposure.json', out)
import json; print(json.dumps(out, indent=1, default=str))
