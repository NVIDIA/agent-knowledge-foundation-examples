# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: today's plan = highest-version REL plan (SOP-114). Allocation by site/item, inferred rule, and projected
firm due-order coverage (a) as planned on original ASN quantities and (b) as it will actually land after the
binding Kestrel revisions (plan quantities cut pro-rata to what arrives at each hub-item)."""
import json
import numpy as np, pandas as pd
from common import *

plans = sql('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
al = sql('select site_id, item_id, qty_alloc from alloc_line where plan_id=?', (int(cur.plan_id),))
sites = sql('select site_id, hub_id from dim_site')
items = sql('select item_id, family_cd from dim_item')
hubs = sql('select hub_id, hub_cd from dim_hub')
al = al.merge(sites, on='site_id').merge(items, on='item_id').merge(hubs, on='hub_id')

asn = pd.read_csv(OUT / 'q1_expected_supply_asn.csv')
win = asn[asn.arrives_in_window]
hi = win[['hub_id', 'item_id', 'sup_id', 'qty_ship', 'qty_expected']]
chk = al.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.agg(['sum', 'size', 'min', 'max']).merge(hi, on=['hub_id', 'item_id'], how='left')
rule = {'hub_items_in_plan': len(chk), 'plan_total_equals_original_asn': int((chk['sum'] == chk.qty_ship).sum()),
        'equal_split_max_minus_min_le_1': int(((chk['max'] - chk['min']) <= 1).sum())}
# who is in the plan: all sites carrying the item (fcst row) at a hub with an in-window ASN?
carried = sql("select site_id, item_id from fcst_weekly where wk_start='2026-11-02'").merge(sites, on='site_id')
carried = carried.merge(hi[['hub_id', 'item_id']], on=['hub_id', 'item_id'])
rule['carrying_site_items_at_hub_items_with_in_window_asn'] = len(carried)
rule['plan_lines'] = len(al)
rule['carrying_site_items_in_plan'] = int(carried.merge(al[['site_id', 'item_id']], on=['site_id', 'item_id']).shape[0])
other = {}
for _, p in plans.iterrows():
    t = sql('select sum(qty_alloc) s from alloc_line where plan_id=?', (int(p.plan_id),)).s.iloc[0]
    other[f'plan {p.plan_id} v{p.version} {p.status_cd}'] = {'units': int(t), 'ratio_to_in_window_asn_of_plan_hub_items': round(t / chk.qty_ship.sum(), 4)}

# as it lands: pro-rata scale of each hub-item's planned split to revised arrivals (largest remainder, integer)
al = al.merge(hi[['hub_id', 'item_id', 'qty_ship', 'qty_expected']], on=['hub_id', 'item_id'])
def prorata(g):
    raw = g.qty_alloc * g.qty_expected.iloc[0] / g.qty_alloc.sum()
    x = np.floor(raw).astype(int); rem = int(g.qty_expected.iloc[0] - x.sum())
    order = np.argsort(-(raw - x).values, kind='stable')[:rem]
    x.iloc[order] += 1
    return x
al = al.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
al['qty_landed'] = al.groupby(['hub_id', 'item_id'], group_keys=False)[['qty_alloc', 'qty_expected']].apply(prorata)
save(al[['site_id', 'hub_id', 'hub_cd', 'item_id', 'family_cd', 'qty_alloc', 'qty_landed']], 'q2_current_plan_lines.csv')

# coverage of firm due orders at site-item: stock first, then allocation
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
fd = firm.groupby(['site_id', 'item_id'], as_index=False).agg(firm_due=('qty_ord', 'sum'),
                                                           firm_priority=('qty_ord', lambda s: s[firm.loc[s.index, 'priority_contract']].sum()))
cov = fd.merge(stock, on=['site_id', 'item_id'], how='left').merge(al[['site_id', 'item_id', 'qty_alloc', 'qty_landed']], on=['site_id', 'item_id'], how='left')
cov = cov.fillna({'usable_ea': 0, 'qty_alloc': 0, 'qty_landed': 0}).merge(sites, on='site_id').merge(items, on='item_id').merge(hubs, on='hub_id')
for k, col in (('planned', 'qty_alloc'), ('landed', 'qty_landed')):
    cov[f'covered_{k}'] = np.minimum(cov.firm_due, cov.usable_ea + cov[col])
cov['covered_stock_only'] = np.minimum(cov.firm_due, cov.usable_ea)
save(cov, 'q2_firm_coverage_site_item.csv')

def summ(df):
    s = df[['firm_due', 'covered_stock_only', 'covered_planned', 'covered_landed']].sum()
    return {'firm_due_units': int(s.firm_due), 'coverage_stock_only': round(s.covered_stock_only / s.firm_due, 4),
            'coverage_as_planned': round(s.covered_planned / s.firm_due, 4), 'coverage_as_landed': round(s.covered_landed / s.firm_due, 4),
            'short_units_as_planned': int(s.firm_due - s.covered_planned), 'short_units_as_landed': int(s.firm_due - s.covered_landed),
            'site_items_short_as_landed': int((df.covered_landed < df.firm_due).sum())}
kes = cov.family_cd.isin(['FRAME', 'SENSOR'])
by_fam = {f: summ(g) for f, g in cov.groupby('family_cd')}
by_hub_kes = cov[kes].groupby('hub_cd').apply(lambda g: pd.Series(summ(g))).reset_index()
save(by_hub_kes, 'q2_coverage_by_hub_kestrel_families.csv')
alloc_by_hub_fam = al.groupby(['hub_cd', 'family_cd'])[['qty_alloc', 'qty_landed']].sum().reset_index()
save(alloc_by_hub_fam, 'q2_plan_by_hub_family.csv')
pri = cov[cov.firm_priority > 0]
out = {'backend': backend(), 'current_plan': {'plan_id': int(cur.plan_id), 'version': int(cur.version), 'status': cur.status_cd, 'created': cur.created_ts},
       'plan_versions': other, 'inferred_rule': rule,
       'plan_units_total': int(al.qty_alloc.sum()), 'plan_units_kestrel_families': int(al[al.family_cd.isin(['FRAME', 'SENSOR'])].qty_alloc.sum()),
       'landed_units_kestrel_families': int(al[al.family_cd.isin(['FRAME', 'SENSOR'])].qty_landed.sum()),
       'coverage_all_items': summ(cov), 'coverage_kestrel_families': summ(cov[kes]), 'coverage_other_families': summ(cov[~kes]),
       'coverage_by_family': by_fam,
       'priority_site_items': pri[['site_id', 'item_id', 'family_cd', 'hub_cd', 'firm_due', 'firm_priority', 'usable_ea', 'qty_alloc', 'qty_landed']].to_dict('records')}
write_json(out, 'q2_summary.json')
print(json.dumps(out, indent=1, default=str))
