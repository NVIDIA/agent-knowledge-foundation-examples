# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: firm-due shortfall under today's rule on revised arrivals, by site/hub/family, with cause attribution and
Kestrel (sup_id 1) dependence. One-hop joins only (supplier->hub->site is a fixed tree), so no graph algorithm is
used. CPU control for cuDF."""
import numpy as np, pandas as pd
from common import q, OUT, write_json, backend

m = pd.read_csv(OUT / 'q2_current_plan_site_item.csv')
asn = pd.read_csv(OUT / 'q1_supply_asn.csv')
late = asn[~asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(late_qty=('qty_ship', 'sum'), late_eta=('eta_dt', 'min')).reset_index()
m = m.merge(late, on=['hub_id', 'item_id'], how='left').fillna({'late_qty': 0})
s = m[m.short_revised > 0].copy()
s['cause'] = np.select(
    [s.expected == 0,
     s.short_paper < s.short_revised],
    ['no_arrival_by_cutoff (ASN late/none)', 'kestrel_cut (short only because of revised quantity)'],
    'equal_split_too_thin (arrivals exist but rule ignores need)')
# would a need-based split of the same hub-item arrivals cover it? (hub-item level check)
hi = m.groupby(['hub_id', 'item_id']).apply(lambda g: pd.Series({
    'arrival': g.expected.iloc[0], 'net_firm_need': (g.firm_due - g.usable_ea).clip(lower=0).sum()}), include_groups=False).reset_index()
hi['arrival_covers_net_firm'] = hi.arrival >= hi.net_firm_need
s = s.merge(hi[['hub_id', 'item_id', 'arrival_covers_net_firm']], on=['hub_id', 'item_id'])
s.to_csv(OUT / 'q3_short_site_items.csv', index=False)

cause = s.groupby('cause').agg(site_items=('short_revised', 'size'), short_units=('short_revised', 'sum'),
                               fixable_by_reallocating_same_arrivals=('arrival_covers_net_firm', 'sum')).reset_index()
site_ex = m.groupby(['site_id', 'hub_id']).agg(firm_due=('firm_due', 'sum'), short=('short_revised', 'sum'), short_items=('short_revised', lambda x: int((x > 0).sum())),
                                               firm_contract_p1=('firm_contract_p1', 'sum')).reset_index()
site_ex['coverage_pct'] = 100 * (1 - site_ex.short / site_ex.firm_due.replace(0, np.nan))
site_ex = site_ex.sort_values('short', ascending=False)
site_ex.to_csv(OUT / 'q3_site_exposure.csv', index=False)

# Kestrel dependence by hub (on-time inbound units)
on = asn[asn.arrives_by_cutoff]
hub_dep = on.groupby('hub_id').apply(lambda g: pd.Series({
    'ontime_asn_qty': g.qty_ship.sum(), 'ontime_expected': g.qty_expected.sum(),
    'kestrel_asn_qty': g[g.sup_id == 1].qty_ship.sum(), 'kestrel_expected': g[g.sup_id == 1].qty_expected.sum()}), include_groups=False).reset_index()
hub_dep['kestrel_share_of_ontime_pct'] = 100 * hub_dep.kestrel_asn_qty / hub_dep.ontime_asn_qty
hub_dep['kestrel_cut_units'] = hub_dep.kestrel_asn_qty - hub_dep.kestrel_expected
hub_short = m.groupby('hub_id').agg(firm_due=('firm_due', 'sum'), short_revised=('short_revised', 'sum'), short_paper=('short_paper', 'sum')).reset_index()
hub_dep = hub_dep.merge(hub_short, on='hub_id').merge(q('select hub_id, hub_cd from dim_hub'), on='hub_id')
hub_dep['notice_status'] = np.where(hub_dep.hub_id <= 17, 'cut ~40% (DOC-02102)', np.where(hub_dep.hub_id == 18, 'cut, partly recovered (DOC-02619)', 'no formal revision; informal email warns ~1/3 (DOC-03750)'))
hub_dep.to_csv(OUT / 'q3_hub_kestrel_dependence.csv', index=False)

hf = m.groupby(['hub_id', 'family_cd']).agg(firm_due=('firm_due', 'sum'), short=('short_revised', 'sum')).reset_index()
hf.to_csv(OUT / 'q3_hub_family_exposure.csv', index=False)
fam = m.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), short_revised=('short_revised', 'sum'), short_paper=('short_paper', 'sum'),
                                 site_items_short=('short_revised', lambda x: int((x > 0).sum()))).reset_index()
fam['kestrel_family'] = fam.family_cd.isin(['FRAME', 'SENSOR'])
p1 = s[s.firm_contract_p1 > 0][['site_id', 'item_id', 'family_cd', 'firm_due', 'firm_contract_p1', 'usable_ea', 'alloc_current_rule_revised', 'expected', 'short_revised', 'cause']]
res = {'backend': backend(), 'short_units_total': int(s.short_revised.sum()), 'short_site_items': len(s),
       'sites_with_any_short': int((site_ex.short > 0).sum()), 'sites_total': int(len(site_ex)),
       'cause_breakdown': cause.to_dict('records'), 'by_family': fam.to_dict('records'),
       'top_sites': site_ex.head(15).to_dict('records'), 'hub_dependence': hub_dep.to_dict('records'),
       'contract_p1_short_site_items': p1.to_dict('records')}
write_json('q3_exposure.json', res)
print(cause); print(fam); print(hub_dep[['hub_id', 'hub_cd', 'kestrel_share_of_ontime_pct', 'kestrel_cut_units', 'short_revised', 'short_paper']].to_string()); print(site_ex.head(10)); print(p1)
