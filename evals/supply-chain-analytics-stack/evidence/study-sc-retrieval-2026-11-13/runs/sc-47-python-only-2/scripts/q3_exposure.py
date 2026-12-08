# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short under today's rule on binding supply, why, and dependence on Kestrel (sup 1)."""
import numpy as np
import pandas as pd

from common import (DISRUPTED_SUP, OUT, backend, expected_supply, hub_item_supply, sql, write_json)

res = {'backend': backend('cuDF'), 'basis': 'outputs/q2_site_item_coverage.csv (plan v3 REL equal-split rule '
       'applied to binding supply) + outputs/q1_expected_supply_asn.csv'}
t = pd.read_csv(OUT / 'q2_site_item_coverage.csv')
asn = expected_supply()
win = asn[asn['in_window']]
anyasn = asn.groupby(['hub_id', 'item_id'], as_index=False).agg(next_eta=('eta_dt', 'min'))
sup = hub_item_supply(asn, 'qty_expected').rename(columns={'supply': 'binding'})
kes = win.assign(k=win['sup_id'] == DISRUPTED_SUP).groupby(['hub_id', 'item_id'], as_index=False)['k'].max()
t = t.merge(sup, on=['hub_id', 'item_id'], how='left').merge(kes, on=['hub_id', 'item_id'], how='left') \
     .merge(anyasn, on=['hub_id', 'item_id'], how='left')
t['binding'] = t['binding'].fillna(0)
t['k'] = t['k'].astype('boolean').fillna(False).astype(bool)
t['cut_units'] = t['qty_alloc'] - t['alloc_rule_on_binding']

short = t['short_plan_binding'] > 0
# reason codes, mutually exclusive
reason = np.select(
    [short & (t['binding'] == 0) & t['next_eta'].notna(), short & (t['binding'] == 0),
     short & (t['short_plan_released'] == 0) & (t['cut_units'] > 0),
     short & (t['binding'] >= t['net_firm']), short],
    ['supply_arrives_after_cutoff', 'no_open_supply_for_hub_item', 'kestrel_cut_created_shortfall',
     'equal_split_misallocates_(hub_supply_would_cover)', 'hub_supply_insufficient'], default='')
t['reason'] = reason
rs = t[short].groupby('reason').agg(site_items=('site_id', 'size'), short_units=('short_plan_binding', 'sum'))
res['shortfall_reasons'] = rs.reset_index().to_dict('records')
res['totals'] = {'short_site_items': int(short.sum()), 'short_units': int(t.loc[short, 'short_plan_binding'].sum()),
                 'short_sites': int(t.loc[short, 'site_id'].nunique()),
                 'kestrel_units_lost_vs_released_plan': int(t['cut_units'].sum()),
                 'released_plan_units_to_site_items_with_zero_net_firm_need': int(t.loc[t['net_firm'] == 0, 'qty_alloc'].sum())}

hubs = sql('select hub_id, hub_cd from dim_hub')
fam = t.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), net_firm=('net_firm', 'sum'),
                                             alloc_released=('qty_alloc', 'sum'), alloc_binding=('alloc_rule_on_binding', 'sum'),
                                             short=('short_plan_binding', 'sum')).reset_index().merge(hubs)
fam.to_csv(OUT / 'q3_hub_family_exposure.csv', index=False)
res['by_family'] = t.groupby('family_cd').agg(net_firm=('net_firm', 'sum'), short=('short_plan_binding', 'sum'),
                                             cut_units=('cut_units', 'sum')).reset_index().to_dict('records')
hub = fam.groupby(['hub_id', 'hub_cd'])[['net_firm', 'short', 'alloc_released', 'alloc_binding']].sum().reset_index()
hub['cut_units'] = hub['alloc_released'] - hub['alloc_binding']
res['by_hub_top10_short'] = hub.sort_values('short', ascending=False).head(10).to_dict('records')

# dependence on the disrupted supplier: share of each site's (and hub-family's) recorded in-window inbound from sup 1
rec = win.merge(sql('select item_id, family_cd from dim_item'), on='item_id')
dep_hf = rec.assign(kq=np.where(rec['sup_id'] == DISRUPTED_SUP, rec['qty_ship'], 0),
                    kb=np.where(rec['sup_id'] == DISRUPTED_SUP, rec['qty_expected'], 0)) \
    .groupby(['hub_id', 'family_cd']).agg(inbound_recorded=('qty_ship', 'sum'), kestrel_recorded=('kq', 'sum'),
                                          inbound_binding=('qty_expected', 'sum'), kestrel_binding=('kb', 'sum')).reset_index()
dep_hf['kestrel_share_recorded'] = (dep_hf['kestrel_recorded'] / dep_hf['inbound_recorded']).round(3)
dep_hf['notice_status'] = np.where(dep_hf['hub_id'] <= 18, np.where(dep_hf['hub_id'] == 18, 'KCL-118 + R1 (-20%)', 'KCL-118 (-40%)'),
                                   'not in any notice (recorded qty kept; informal email warns ~1/3 short)')
dep_hf = dep_hf.merge(hubs)
dep_hf.to_csv(OUT / 'q3_kestrel_dependence_hub_family.csv', index=False)
res['kestrel_dependence_by_family'] = dep_hf.groupby('family_cd')[['inbound_recorded', 'kestrel_recorded']].sum() \
    .assign(share=lambda d: (d['kestrel_recorded'] / d['inbound_recorded']).round(3)).reset_index().to_dict('records')
res['sourcing_table_says'] = 'sup 1 = 100% share of FRAME and SENSOR at all 30 hubs (sourcing table)'

site = t.groupby('site_id').agg(hub_id=('hub_id', 'first'), firm_due=('firm_due', 'sum'), net_firm=('net_firm', 'sum'),
                                short=('short_plan_binding', 'sum'), cut_units=('cut_units', 'sum'),
                                fs_items_short=('short_plan_binding', lambda s: int((s[t.loc[s.index, 'family_cd'].isin(['FRAME', 'SENSOR'])] > 0).sum())))
site = site.reset_index()
site['coverage_pct'] = (100 * (1 - site['short'] / site['firm_due'].replace(0, np.nan))).round(1)
site = site.merge(hubs, on='hub_id').merge(sql('select site_id, site_nm, region_cd from dim_site'), on='site_id')
site.sort_values('short', ascending=False).to_csv(OUT / 'q3_site_exposure.csv', index=False)
res['top15_sites_short'] = site.sort_values('short', ascending=False).head(15).to_dict('records')
t[short].to_csv(OUT / 'q3_short_site_items.csv', index=False)
write_json('q3_exposure.json', res)
print(rs); print(res['totals'])
