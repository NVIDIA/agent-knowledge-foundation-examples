# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: which sites fall short and why; exposure by site/hub/family; dependence on Kestrel (sup_id 1).
Tabular joins only (one-hop supplier->hub->site); no graph algorithm is needed, so cuGraph/networkx is not used."""
import numpy as np
import pandas as pd
from common import OUT, sql, dump, to_csv

x = pd.read_csv(OUT / 'q2_current_plan_site_item.csv')
sup = pd.read_csv(OUT / 'q1_supply_asn_revised.csv')
hubs = sql('select hub_id, hub_cd from dim_hub')
arr = sup[sup.arrives_by]
late = sup[~sup.arrives_by].groupby(['hub_id', 'item_id']).eta_dt.min().rename('late_eta')
ah = arr.groupby(['hub_id', 'item_id']).agg(arr_expected=('qty_expected', 'sum'), arr_asn=('qty_ship', 'sum'), sup_id=('sup_id', 'first'),
                                             qty_source=('qty_source', 'first'))
x = x.merge(ah, how='left', left_on=['hub_id', 'item_id'], right_index=True).merge(late, how='left', left_on=['hub_id', 'item_id'], right_index=True)
x['net_firm'] = (x.firm - x.usable_ea).clip(lower=0)
x['short_replay'] = x.firm - x.covered_replay
# hub-item feasibility: can arrivals at the hub cover all its sites' net firm need under ANY split?
hn = x.groupby(['hub_id', 'item_id']).net_firm.sum().rename('hub_net_firm')
x = x.merge(hn, left_on=['hub_id', 'item_id'], right_index=True)
x['reason'] = np.select(
    [x.short_replay <= 0, x.arr_expected.isna() & x.late_eta.notna(), x.arr_expected.isna(), x.arr_expected < x.hub_net_firm],
    ['covered', 'no arrival by 11-01 (ASN later)', 'no inbound ASN at hub', 'hub arrival < hub net firm need'],
    default='split rule (arrival sufficient at hub)')
f = x[x.firm > 0]
reason = f.groupby('reason').agg(site_items=('site_id', 'size'), short_units=('short_replay', 'sum')).reset_index()

# Kestrel dependence: share of each site's expected arriving units (current rule replay) and of original ASN units
x['kes'] = x.sup_id == 1
x['lost_to_cut'] = x.qty_alloc - x.alloc_replay
site = x.groupby(['site_id', 'hub_id']).apply(lambda d: pd.Series({
    'firm': d.firm.sum(), 'short_replay': d.short_replay.sum(), 'short_site_items': int((d.short_replay > 0).sum()),
    'plan_recorded': d.qty_alloc.sum(), 'plan_replay': d.alloc_replay.sum(), 'lost_to_cut': d.lost_to_cut.sum(),
    'kestrel_share_recorded': d.qty_alloc[d.kes].sum() / max(d.qty_alloc.sum(), 1),
    'kestrel_firm_units': d.firm[d.kes].sum()}), include_groups=False).reset_index().merge(hubs)
site['fill_replay'] = (1 - site.short_replay / site.firm.replace(0, np.nan)).round(4)
site = site.sort_values(['short_replay', 'lost_to_cut'], ascending=False)
to_csv(site, 'q3_site_exposure.csv')
hub = x.groupby('hub_id').agg(firm=('firm', 'sum'), short_replay=('short_replay', 'sum'), lost_to_cut=('lost_to_cut', 'sum'),
                              plan_recorded=('qty_alloc', 'sum')).reset_index().merge(hubs)
hub['fill_replay'] = (1 - hub.short_replay / hub.firm).round(4)
hub['cut_pct_of_plan'] = (hub.lost_to_cut / hub.plan_recorded).round(4)
to_csv(hub, 'q3_hub_exposure.csv')
hf = x.groupby(['hub_id', 'family_cd']).agg(firm=('firm', 'sum'), short_replay=('short_replay', 'sum'), lost_to_cut=('lost_to_cut', 'sum'),
                                             plan_recorded=('qty_alloc', 'sum'), plan_replay=('alloc_replay', 'sum')).reset_index().merge(hubs)
to_csv(hf, 'q3_hub_family_exposure.csv')
fam = x.groupby('family_cd').agg(firm=('firm', 'sum'), short_replay=('short_replay', 'sum'), lost_to_cut=('lost_to_cut', 'sum'),
                                 plan_recorded=('qty_alloc', 'sum')).reset_index()
fam['fill_replay'] = (1 - fam.short_replay / fam.firm).round(4)
to_csv(x[x.firm > 0][['site_id', 'hub_id', 'item_id', 'family_cd', 'firm', 'usable_ea', 'net_firm', 'arr_expected', 'arr_asn', 'sup_id',
                      'late_eta', 'alloc_replay', 'short_replay', 'hub_net_firm', 'reason']], 'q3_firm_site_item_exposure.csv')
dump('q3_exposure_summary.json', {
    'definition': 'short = firm due units (R/STD, req<=2026-11-02) - min(firm, usable stock + current-rule allocation of expected arrivals)',
    'short_by_reason': reason.to_dict('records'), 'by_family': fam.to_dict('records'),
    'hubs_worst_fill': hub.sort_values('fill_replay').head(10).to_dict('records'),
    'hub_ce18_cut_pct': float(hub.loc[hub.hub_cd == 'HUB-CE-18', 'cut_pct_of_plan'].iloc[0]),
    'other_hubs_cut_pct_range': [float(hub.loc[hub.hub_cd != 'HUB-CE-18', 'cut_pct_of_plan'].min()), float(hub.loc[hub.hub_cd != 'HUB-CE-18', 'cut_pct_of_plan'].max())],
    'sites_with_any_firm_short': int((site.short_replay > 0).sum()), 'sites_total': len(site),
    'top_sites_short': site.head(15).to_dict('records'),
    'kestrel_share_recorded_plan_sites': site.kestrel_share_recorded.describe().round(4).to_dict(),
    'kestrel_firm': {'site_items': int(((x.firm > 0) & x.kes).sum()), 'firm_units': int(x.firm[x.kes].sum()),
                     'short_units': int(x.short_replay[x.kes].sum())}})
print(reason, fam, hub.sort_values('fill_replay').head(8), site.head(10), sep='\n')
