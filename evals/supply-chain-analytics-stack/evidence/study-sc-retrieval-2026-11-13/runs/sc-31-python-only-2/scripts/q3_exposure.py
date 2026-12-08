# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's plan (applied to what will actually arrive), and why?
Exposure by site, hub and item family; dependence on Kestrel Components Ltd (sup_id 1)."""
import numpy as np
import pandas as pd

from common import OUT, backend, q, write_json
from core import KEY, base_frame, current_rule, evaluate, supply_frame

df = base_frame()
sup_rev = supply_frame('base')
sup_rec = supply_frame('asn_as_recorded')
src = q('select * from sourcing')
_, e = evaluate(df, current_rule(df, sup_rev), sup_rev)
_, e0 = evaluate(df, current_rule(df, sup_rec), sup_rec)
e = e.merge(sup_rev[['hub_id', 'item_id', 'supply', 'sup_id']], on=['hub_id', 'item_id'], how='left')
e['kestrel_item'] = e.family_cd.isin(['FRAME', 'SENSOR'])           # sourcing: sup 1 = FRAME+SENSOR at all 30 hubs
e['cut_hub'] = e.hub_id <= 18                                        # hubs named in KCL-2026-118

# root cause of each firm shortfall
e['cause'] = np.select(
    [e.firm_short <= 0, ~e.addressable, ~e.has_base_fcst],
    ['covered', 'no supply for hub x item arrives by 2026-11-01', 'supply arrives but site has no BASE forecast row -> REL rule gives 0'],
    'equal-split share below net need')
causes = e[e.firm_short > 0].groupby('cause').agg(site_items=('firm_short', 'size'), units=('firm_short', 'sum'),
                                                   p1_units=('p1_short', 'sum'), sites=('site_id', 'nunique')).reset_index()

# sibling-site surplus: usable stock beyond own firm due at other sites of the same hub (lateral-transfer option)
e['surplus'] = (e.usable_ea - e.firm_due).clip(lower=0)
sib = e.groupby(['hub_id', 'item_id']).surplus.sum().rename('hub_surplus').reset_index()
e = e.merge(sib, on=['hub_id', 'item_id'])
na = e[(e.firm_short > 0) & ~e.addressable]
na_cover = int(np.minimum(na.firm_short, na.hub_surplus - na.surplus).sum())

by_site = e.groupby(['site_id', 'site_cd', 'hub_cd']).agg(firm_due=('firm_due', 'sum'), firm_short=('firm_short', 'sum'),
                                                          p1_due=('firm_due_p1', 'sum'), p1_short=('p1_short', 'sum'),
                                                          kestrel_short=('firm_short', lambda s: s[e.loc[s.index, 'kestrel_item']].sum())).reset_index()
by_site['fill_pct'] = (100 * (1 - by_site.firm_short / by_site.firm_due.where(by_site.firm_due > 0))).round(1)
by_site = by_site.sort_values(['firm_short', 'p1_short'], ascending=False)
by_site.to_csv(OUT / 'q3_exposure_by_site.csv', index=False)
by_hub = e.groupby('hub_cd').agg(firm_due=('firm_due', 'sum'), firm_short=('firm_short', 'sum'), p1_short=('p1_short', 'sum'),
                                 sites_short=('site_id', lambda s: s[e.loc[s.index, 'firm_short'] > 0].nunique())).reset_index()
by_hub['fill_pct'] = (100 * (1 - by_hub.firm_short / by_hub.firm_due)).round(2)
by_fam = e.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), firm_short=('firm_short', 'sum'), p1_short=('p1_short', 'sum')).reset_index()
by_fam['fill_pct'] = (100 * (1 - by_fam.firm_short / by_fam.firm_due)).round(2)
by_hub_fam = e.pivot_table(index='hub_cd', columns='family_cd', values='firm_short', aggfunc='sum').astype(int)
by_hub_fam.to_csv(OUT / 'q3_firm_short_by_hub_family.csv')

# Kestrel dependence: share of each hub's / site's arriving units that come from Kestrel, and the cut itself
asn = pd.read_parquet(OUT / 'q1_asn_revised.parquet')
asn_c = asn[asn.arrives_by_cutoff]
hub_dep = asn_c.assign(k=asn_c.sup_id == 1).groupby(['hub_cd', 'k']).agg(asn=('qty_ship', 'sum'), exp=('qty_expected', 'sum')).unstack(fill_value=0)
hub_dep.columns = [f'{a}_{"kestrel" if b else "other"}' for a, b in hub_dep.columns]
hub_dep['kestrel_share_of_arrivals_pct'] = (100 * hub_dep.exp_kestrel / (hub_dep.exp_kestrel + hub_dep.exp_other)).round(1)
hub_dep['units_cut'] = hub_dep.asn_kestrel - hub_dep.exp_kestrel
hub_dep = hub_dep.reset_index()
alloc_k = e.assign(k=e.kestrel_item).groupby(['site_id', 'k']).alloc.sum().unstack(fill_value=0)
site_dep = (alloc_k[True] / alloc_k.sum(axis=1)).rename('kestrel_share_of_inbound').reset_index()
single_sourced = bool((src.share_pct == 100).all())

cut_effect = {'firm_short_units_rule_on_pre_cut_asn': int(e0.firm_short.sum()), 'firm_short_units_rule_on_revised': int(e.firm_short.sum()),
              'firm_short_added_by_cut_under_current_rule': int(e.firm_short.sum() - e0.firm_short.sum()),
              'p1_short_added_by_cut': int(e.p1_short.sum() - e0.p1_short.sum()),
              'kestrel_units_cut_by_cutoff': int(hub_dep.units_cut.sum()),
              'kestrel_item_firm_short_units': int(e.loc[e.kestrel_item, 'firm_short'].sum()),
              'kestrel_item_firm_short_units_at_cut_hubs': int(e.loc[e.kestrel_item & e.cut_hub, 'firm_short'].sum()),
              'kestrel_item_firm_short_addressable': int(e.loc[e.kestrel_item & e.addressable, 'firm_short'].sum()),
              'sites_with_any_kestrel_inbound': int((site_dep.kestrel_share_of_inbound > 0).sum()),
              'median_site_kestrel_share_of_inbound': round(float(site_dep.kestrel_share_of_inbound.median()), 3),
              'sourcing_single_sourced_all_hub_families': single_sourced}
# Next-week (BASE forecast, advisory) exposure created by the cut at Kestrel hub-items
nk = e[e.kestrel_item & e.addressable]
nxt = nk.firm_due + nk.base_fcst_wk1
cut_effect['kestrel_next_week_need_uncovered_rel_rule_units'] = int((nxt - np.minimum(nxt, nk.usable_ea + nk.alloc)).sum())

hub_dep.to_csv(OUT / 'q3_kestrel_dependence_by_hub.csv', index=False)
site_dep.to_csv(OUT / 'q3_kestrel_dependence_by_site.csv', index=False)
e[e.firm_short > 0][['site_id', 'site_cd', 'hub_cd', 'item_id', 'family_cd', 'usable_ea', 'firm_due', 'firm_due_p1', 'alloc', 'firm_short',
                     'p1_short', 'cause', 'hub_surplus']].to_csv(OUT / 'q3_short_site_items.csv', index=False)
res = {'backend': backend('cuDF'), 'basis': 'REL v3 rule applied to revised arrivals (q2); firm due = R/STD lines req_dt <= 2026-11-02',
       'graph_note': 'Network is a two-level tree (supplier->hub single-sourced per family, hub->site); dependence is an aggregation, '
                     'no graph algorithm was needed (networkx/cuGraph not used).',
       'causes': causes.to_dict('records'), 'by_hub': by_hub.to_dict('records'), 'by_family': by_fam.to_dict('records'),
       'top_sites': by_site.head(25).to_dict('records'), 'kestrel': cut_effect,
       'lateral_transfer_potential_units_for_non_addressable_short': na_cover,
       'kestrel_dependence_by_hub': hub_dep.to_dict('records')}
write_json('q3_exposure.json', res)
pd.set_option('display.width', 250)
print(causes, '\n', by_fam, '\n', by_hub.sort_values('firm_short', ascending=False).head(10), '\n', by_site.head(10), '\n', cut_effect, '\nlateral', na_cover)
print(hub_dep[['hub_cd', 'kestrel_share_of_arrivals_pct', 'units_cut']].to_string())
