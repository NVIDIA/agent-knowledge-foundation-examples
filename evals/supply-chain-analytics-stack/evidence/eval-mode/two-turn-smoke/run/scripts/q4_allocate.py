# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive (formal-notice quantities, ETA <= 2026-11-01)."""
import json

import pandas as pd

from alloc_model import TIERS, build_needs, evaluate, solve
from common import (OUT, arriving_by_hub_item, backend, coverage_table, current_rule_alloc, load, priority_customers,
                    write_csv, write_json)

item = load('dim_item')
site = load('dim_site')
fc = pd.read_csv(OUT / 'q4_forecast_week_2026-11-02.csv')
fsum = json.load(open(OUT / 'q4_forecast_summary.json'))
assert fsum['backtest']['chosen'] == fc.method.iloc[0]

arr = arriving_by_hub_item('base')
needs = build_needs(fc)
write_csv(needs, 'q4_needs_tiers.csv')
alloc, held, info = solve(arr, needs, save_as='q4_lp_base')
assert info['status'] == 'Optimal'

# Allocation file: one row per site and item with units > 0 (columns exactly site_id,item_id,units)
af = alloc[alloc.units > 0].sort_values(['site_id', 'item_id'])[['site_id', 'item_id', 'units']]
af.to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
write_json(OUT / 'q4_allocation_proposed.meta.json', {
    'file': 'outputs/q4_allocation_proposed.csv', 'backend': info['backend'],
    'data_backend': backend(), 'supply_scenario': 'base (ASN + KCL-2026-118 + KCL-2026-118-R1, ETA <= 2026-11-01)',
    'forecast': f"{fsum['backtest']['chosen']} (advisory)", 'status': 'PROPOSED_FOR_REVIEW', 'solver': info})

write_json(OUT / 'q4_lp_base.meta.json', {'files': ['outputs/q4_lp_base_A.npz', 'outputs/q4_lp_base_arrays.npz'],
                                         'backend': info['backend'], 'form': 'min c^T x s.t. row_lower <= A x <= '
                                         'row_upper, var bounds, integrality (1 = integer); for a cuOpt re-solve',
                                         'status': info['status'], 'objective_min': info['objective_min']})

# Same rules, current-policy control
cur, cur_held = current_rule_alloc(arr)
e_prop, t_prop = evaluate(alloc, needs, 'proposed_LP')
e_cur, t_cur = evaluate(cur, needs, 'current_rule_REL_v3_scaled')
cmp = pd.DataFrame([e_cur, e_prop])
cmp['units_unallocated_at_hub'] = [int(cur_held.units_unallocated.sum()) if len(cur_held) else 0,
                                   round(float(held.units_unallocated.sum()), 1)]
write_csv(cmp, 'q4_policy_comparison_base.csv', 'cuOpt')

# Sensitivities: (a) seasonal-reset forecast, (b) master-data P1 customers treated as priority too
fc_s = fc.assign(forecast_units=fc.fc_seasonal13_scaled.clip(lower=0))
needs_s = build_needs(fc_s)
alloc_s, _, info_s = solve(arr, needs_s)
pc = priority_customers()
contract_ids = set(pc.loc[pc.active_by_need_by, 'cust_id'])
cust = load('dim_customer')
md_ids = contract_ids | set(cust.loc[cust.tier_cd == 'P1', 'cust_id'])
needs_p = build_needs(fc, priority_ids=md_ids)
alloc_p, _, info_p = solve(arr, needs_p)


def diff(a, b, thr=5):
    m = a.merge(b, on=['site_id', 'item_id'], how='outer', suffixes=('_a', '_b')).fillna(0)
    d = (m.units_a - m.units_b).abs()
    return {'site_items_changed_gt_%d_units' % thr: int((d > thr).sum()), 'units_moved': int(d.sum() / 2)}


sens = {
    'seasonal_reset_forecast_vs_ma4': {**diff(alloc_s, alloc), 'status': info_s['status'],
                                       'eval_on_ma4_needs': evaluate(alloc_s, needs, 'seasonal')[0]},
    'masterdata_P1_also_priority': {**diff(alloc_p, alloc), 'status': info_p['status'],
                                    'priority_ids': sorted(int(x) for x in md_ids),
                                    'eval': evaluate(alloc_p, needs_p, 'md_priority')[0]},
}

# Breakdown tables
pa = alloc.merge(item[['item_id', 'family_cd']], on='item_id')
by_hub_family = pa.groupby(['hub_id', 'family_cd']).units.sum().unstack().fillna(0).astype(int)
cr = cur.merge(site[['site_id', 'hub_id']]).merge(item[['item_id', 'family_cd']], on='item_id')
by_site = pd.DataFrame({'proposed': pa.groupby('site_id').units.sum(), 'current_rule': cr.groupby('site_id').units.sum()}) \
    .fillna(0).astype(int)
tp = t_prop.merge(item[['item_id', 'family_cd']], on='item_id')
tc = t_cur.merge(item[['item_id', 'family_cd']], on='item_id')
fill_site_fam = pd.DataFrame({
    'week1_need': tp.groupby(['site_id', 'family_cd']).N3.sum(),
    'week1_served_proposed': tp.groupby(['site_id', 'family_cd']).S3.sum(),
    'week1_served_current': tc.groupby(['site_id', 'family_cd']).S3.sum()}).reset_index()
fill_site_fam = fill_site_fam[fill_site_fam.family_cd.isin(['FRAME', 'SENSOR'])]
write_csv(fill_site_fam, 'q4_week1_fill_frame_sensor_by_site.csv')
cov = coverage_table(alloc)
summary = {
    'backend': backend(), 'solver': info,
    'allocation_file': 'outputs/q4_allocation_proposed.csv', 'rows': int(len(af)), 'units': int(af.units.sum()),
    'arriving_units': int(arr.arriving.sum()),
    'units_unallocated_at_hub': held[held.units_unallocated > 0.5].to_dict(orient='records'),
    'by_hub_family': {int(h): {f: int(v) for f, v in r.items() if v} for h, r in by_hub_family.iterrows()},
    'by_site': by_site.to_dict(orient='index'),
    'comparison_base': cmp.to_dict(orient='records'),
    'firm_coverage_proposed': {'firm_due': int(cov.firm_due.sum()), 'short': int(cov.firm_short.sum()),
                               'priority_short': int(cov.prio_short.sum()),
                               'coverage_pct': round(100 * cov.firm_covered.sum() / cov.firm_due.sum(), 2)},
    'sensitivity': sens,
    'tiers': TIERS,
}
write_json(OUT / 'q4_allocation_summary.json', summary)
pd.set_option('display.width', 250)
print(cmp.T); print(by_hub_family); print(by_site.T); print(json.dumps(sens, indent=1)); print(summary['units_unallocated_at_hub'])
