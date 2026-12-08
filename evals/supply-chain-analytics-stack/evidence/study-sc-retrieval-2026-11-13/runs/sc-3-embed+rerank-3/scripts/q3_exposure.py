# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short of firm due orders, why, and dependence on the disrupted supplier (Kestrel, sup_id 1).

Shortfall at site x item under the current rule on revised supply (q2): firm_due - min(firm_due, usable + alloc).
Root cause per short site-item (first matching):
  no_asn            - no ASN at all for the hub-item
  asn_after_arrive  - ASN exists but ETA after 2026-11-01
  hub_supply_short  - arriving hub supply < hub net firm need (stock-netted) even if perfectly allocated
  allocation_rule   - enough arrives at the hub, but the equal-split rule sends it elsewhere
Kestrel effect = coverage with the plan as written (pre-cut quantities) minus coverage on revised quantities.
"""
import numpy as np
import pandas as pd
from common import OUT, q, dump, backend

b = pd.read_parquet(OUT / 'q2_site_item_coverage.parquet')
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
hub = q('select hub_id,hub_cd from dim_hub'); sup = q('select sup_id,sup_nm from dim_supplier')
src = q('select * from sourcing')
arr = asn[asn.arrives].groupby(['hub_id', 'item_id']).agg(S=('qty_expected', 'sum'), S0=('qty_ship', 'sum')).reset_index()
anyasn = asn.groupby(['hub_id', 'item_id']).size().rename('n_asn').reset_index()
b = b.merge(arr, on=['hub_id', 'item_id'], how='left').merge(anyasn, on=['hub_id', 'item_id'], how='left').fillna({'S': 0, 'S0': 0})
b['net_need'] = (b.firm_due - b.usable).clip(lower=0)
hn = b.groupby(['hub_id', 'item_id']).net_need.sum().rename('hub_net_need').reset_index()
b = b.merge(hn, on=['hub_id', 'item_id'])
b['short'] = b.firm_due - b.cov_rule_on_revised
b['short_p1'] = b.firm_due_p1 - b.cov_p1_rule_on_revised  # upper-bound coverage for P1 (rule ignores priority)
b['cause'] = np.select([b.n_asn.isna(), b.S == 0, b.S < b.hub_net_need], ['no_asn', 'asn_after_arrive', 'hub_supply_short'], 'allocation_rule')
b.loc[b.short <= 0, 'cause'] = 'covered'
b['kestrel_family'] = b.family_cd.isin(['FRAME', 'SENSOR'])
b['kestrel_effect_units'] = b.cov_as_written - b.cov_rule_on_revised
b = b.merge(hub, on='hub_id')
b.to_parquet(OUT / 'q3_site_item_exposure.parquet')

cause = b[b.short > 0].groupby('cause').agg(site_items=('short', 'size'), short_units=('short', 'sum')).reset_index()

# disrupted supplier dependence: share of each hub's arriving units and firm due by Kestrel; cut size
asn['kestrel'] = asn.sup_id == 1
hubdep = asn[asn.arrives].groupby('hub_id').apply(lambda d: pd.Series({
    'arriving_asn_units': d.qty_ship.sum(), 'arriving_expected_units': d.qty_expected.sum(),
    'kestrel_asn_units': d.loc[d.kestrel, 'qty_ship'].sum(), 'kestrel_expected_units': d.loc[d.kestrel, 'qty_expected'].sum(),
    'cut_units': (d.qty_ship - d.qty_expected).sum(), 'revised_by_notice': bool(d.qty_notice.notna().any())}), include_groups=False).reset_index()
hubdep['kestrel_share_asn'] = (hubdep.kestrel_asn_units / hubdep.arriving_asn_units).round(4)
hubdep['cut_pct_of_arrivals'] = (hubdep.cut_units / hubdep.arriving_asn_units).round(4)
hx = b.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), short_p1=('short_p1', 'sum'),
                             kestrel_firm_due=('firm_due', lambda s: s[b.loc[s.index, 'kestrel_family']].sum()),
                             kestrel_effect_units=('kestrel_effect_units', 'sum'),
                             short_alloc_rule=('short', lambda s: s[b.loc[s.index, 'cause'] == 'allocation_rule'].sum())).reset_index()
hubx = hub.merge(hubdep, on='hub_id').merge(hx, on='hub_id')
hubx['pct_short'] = (hubx.short / hubx.firm_due).round(4)
hubx.to_csv(OUT / 'q3_hub_exposure.csv', index=False)

fam = b.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), short_p1=('short_p1', 'sum'),
                                 kestrel_effect_units=('kestrel_effect_units', 'sum')).reset_index()
fam['pct_short'] = (fam.short / fam.firm_due).round(4)
hubfam = b.pivot_table(index='hub_cd', columns='family_cd', values='short', aggfunc='sum', fill_value=0)
hubfam.to_csv(OUT / 'q3_short_by_hub_family.csv')
siteexp = b.groupby(['site_id', 'hub_cd']).agg(firm_due=('firm_due', 'sum'), short=('short', 'sum'), short_p1=('short_p1', 'sum'),
                                              short_site_items=('short', lambda s: int((s > 0).sum())),
                                              kestrel_firm_share=('firm_due', lambda s: s[b.loc[s.index, 'kestrel_family']].sum() / s.sum())).reset_index()
siteexp['pct_short'] = (siteexp.short / siteexp.firm_due).round(4)
siteexp = siteexp.sort_values('short', ascending=False)
siteexp.to_csv(OUT / 'q3_site_exposure.csv', index=False)

# site dependence on Kestrel in the arriving supply under the current rule (revised)
cr = pd.read_parquet(OUT / 'q2_current_rule_on_revised_supply.parquet').merge(q('select item_id,family_cd from dim_item'), on='item_id')
cr['k'] = cr.family_cd.isin(['FRAME', 'SENSOR'])
sd = cr.groupby('site_id').apply(lambda d: d.loc[d.k, 'units'].sum() / max(d.units.sum(), 1), include_groups=False)

out = {'backend': backend(), 'graph_note': 'supplier->hub->site dependence is a one-hop join over sourcing/asn/dim_site; '
       'no multi-hop graph algorithm needed, so cuGraph/networkx not used',
       'sourcing_kestrel': src[src.sup_id == 1].family_cd.value_counts().to_dict(),
       'total_short_units': int(b.short.sum()), 'short_site_items': int((b.short > 0).sum()),
       'sites_with_any_short': int((siteexp.short > 0).sum()),
       'p1_short_units_upper_bound_cov': int(b.short_p1.sum()),
       'cause_breakdown': cause.to_dict('records'),
       'kestrel_effect_on_firm_coverage_units': int(b.kestrel_effect_units.sum()),
       'kestrel_cut_units': int(hubdep.cut_units.sum()),
       'by_family': fam.to_dict('records'),
       'disrupted_hubs': hubx[hubx.revised_by_notice].hub_cd.tolist(),
       'site_kestrel_share_of_arriving_units': {'disrupted_hub_sites_median': float(sd[sd.index.isin(q("select site_id from dim_site").site_id)].median())},
       'top_sites': siteexp.head(15).to_dict('records'),
       'hub_table': hubx.to_dict('records')}
dump('q3_summary.json', out)
print(cause); print(fam); print(hubx[['hub_cd', 'revised_by_notice', 'kestrel_share_asn', 'cut_pct_of_arrivals', 'firm_due', 'short', 'short_alloc_rule', 'kestrel_effect_units', 'pct_short']].to_string())
print(siteexp.head(10))
