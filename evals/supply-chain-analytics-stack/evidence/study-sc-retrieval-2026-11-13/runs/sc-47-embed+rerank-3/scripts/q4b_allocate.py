# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of the units that will actually arrive (revised receipts by 2026-11-01).

Inputs: q1 (stock, firm lines, revised supply, priority customers), q4a forecast (advisory, wk 2026-11-02).
Model: alloc_lib (HiGHS LP per hub, CPU control for cuOpt; arrays saved in outputs/lp/ for a cuOpt replay).
Independent checks: supply conservation per hub-item, non-negative integers, tier-order (no tier-k unit
while a higher tier at another site of the same hub-item is unmet), and a closed-form water-filling oracle.
Outputs: outputs/q4_allocation.csv (site_id,item_id,units), q4_allocation_detail.csv, q4_allocation_summary.json
"""
import numpy as np
from common import *
from alloc_lib import build_needs, allocate, coverage, SCIPY

site, cust, item, hub = table('dim_site'), table('dim_customer'), table('dim_item'), table('dim_hub')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm_lines = pd.read_csv(OUT / 'q1_firm_lines.csv')
pc = pd.read_csv(OUT / 'q1_priority_customers.csv')
prio_ids = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(pc.loc[pc.in_force_by_need_by, 'cust_id'].astype(int))
fc = pd.read_csv(OUT / 'q4_forecast.csv')
sup = pd.read_csv(OUT / 'q1_supply.csv')
supply_hi = sup[sup.arrives_by_cutoff].groupby(['hub_id', 'item_id']).revised_qty.sum().rename('S').reset_index()

rows = build_needs(supply_hi, stock, firm_lines, prio_ids, fc, site)
lp_dir = OUT / 'lp'
lp_dir.mkdir(exist_ok=True)
res, receipts = allocate(rows, supply_hi, lp_dir)

# ---------------- independent validation ----------------
chk = {}
tot = res.groupby(['hub_id', 'item_id']).units.sum().rename('alloc').reset_index().merge(supply_hi, on=['hub_id', 'item_id'], how='outer')
chk['hub_items'] = len(tot)
chk['supply_conserved_all'] = bool((tot.alloc == tot.S).all())
chk['units_total'] = int(res.units.sum()); chk['supply_total'] = int(supply_hi.S.sum())
chk['nonneg_integer'] = bool((res.units >= 0).all() and (res.units == res.units.round()).all())
chk['site_hub_consistent'] = bool((res.merge(site[['site_id', 'hub_id']], on='site_id', suffixes=('', '_s')).eval('hub_id == hub_id_s')).all())
# water-filling oracle per hub-item (tier totals under lexicographic priority)
g = res.groupby(['hub_id', 'item_id']).agg(P=('p', 'sum'), F=('f', 'sum'), G=('g', 'sum'), x1=('x1', 'sum'), x2=('x2', 'sum'), x3=('x3', 'sum')).reset_index().merge(supply_hi, on=['hub_id', 'item_id'])
o1 = np.minimum(g.P, g.S); o2 = np.minimum(g.F, g.S - o1); o3 = np.minimum(g.G, g.S - o1 - o2)
chk['oracle_max_abs_diff_tier1'] = float(np.abs(g.x1 - o1).max())
chk['oracle_max_abs_diff_tier2'] = float(np.abs(g.x2 - o2).max())
chk['oracle_max_abs_diff_tier3'] = float(np.abs(g.x3 - o3).max())
# pro-rata check for partially filled tier 3: fill ratio equal across rows of a hub-item
r3 = res[res.g > 0].copy(); r3['ratio'] = r3.x3 / r3.g
chk['tier3_fill_ratio_spread_max'] = float(r3.groupby(['hub_id', 'item_id']).ratio.agg(lambda s: s.max() - s.min()).max())
chk['lp_status_all_optimal'] = all(r['status'] == 0 for r in receipts)
# permutation probe: shuffled input rows give the same keyed allocation (one hub)
h0 = res.hub_id.min()
sh = rows[rows.hub_id == h0].sample(frac=1, random_state=7)
alt, _ = allocate(sh, supply_hi[supply_hi.hub_id == h0])
cmp_ = res[res.hub_id == h0].merge(alt, on=['site_id', 'item_id'], suffixes=('', '_alt'))
chk['permutation_probe_max_lp_diff'] = float((cmp_.lp - cmp_.lp_alt).abs().max())

# ---------------- outputs ----------------
alloc = res.loc[res.units > 0, ['site_id', 'item_id', 'units']].astype(int).sort_values(['site_id', 'item_id'])
alloc.to_csv(OUT / 'q4_allocation.csv', index=False)
res.to_csv(OUT / 'q4_allocation_detail.csv', index=False)

# coverage comparison vs current plan (executable), whole firm population
cov_all = pd.read_csv(OUT / 'q2_plan_coverage.csv')
res = res.merge(cov_all[['site_id', 'item_id', 'exec_alloc']], on=['site_id', 'item_id'], how='left')
al = table('alloc_line'); al = al[al.plan_id == 2].merge(site[['site_id', 'hub_id']], on='site_id')
al = al.merge(supply_hi, on=['hub_id', 'item_id'], how='inner')
al['exec'] = al.qty_alloc * (al.S / al.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')).clip(upper=1)
res = res.drop(columns='exec_alloc').merge(al[['site_id', 'item_id', 'exec']], on=['site_id', 'item_id'], how='left').fillna({'exec': 0})
base_firm = cov_all.firm_qty.sum()
outside = cov_all.merge(res[['site_id', 'item_id']], on=['site_id', 'item_id'], how='left', indicator=True)
outside = outside[outside._merge == 'left_only']
outside_cov = outside.cov_stock_only.sum()
prop, curr = coverage(res, 'units'), coverage(res, 'exec')
for d in (prop, curr):
    d['firm_fill_all_due'] = round((d['firm_covered'] + outside_cov) / base_firm, 4)
    d['prio_fill'] = round(d['prio_covered'] / d['prio_units'], 4) if d['prio_units'] else None
    d['fcst_fill_in_scope'] = round(d['fcst_covered'] / d['fcst_units'], 4)
hub_fam = res.merge(item[['item_id', 'family_cd']], on='item_id').merge(hub[['hub_id', 'hub_cd']], on='hub_id') \
    .groupby(['hub_cd', 'family_cd']).units.sum().astype(int)
by_hub_family = {h: {f: int(v) for f, v in s.droplevel(0).items()} for h, s in hub_fam.groupby(level=0)}
# named contract accounts
named = []
for _, r in pc.iterrows():
    fl = firm_lines[firm_lines.cust_id == r.cust_id]
    for _, l in fl.iterrows():
        rr = res[(res.site_id == l.site_id) & (res.item_id == l.item_id)]
        st = stock[(stock.site_id == l.site_id) & (stock.item_id == l.item_id)].usable_ea.sum()
        named.append({'cust_nm': r.cust_nm, 'site_id': int(l.site_id), 'item_id': int(l.item_id), 'qty': int(l.qty_ord), 'req_dt': l.req_dt,
                      'usable_stock': float(st), 'site_firm_total': float(firm_lines[(firm_lines.site_id == l.site_id) & (firm_lines.item_id == l.item_id)].qty_ord.sum()),
                      'arrival_alloc_proposed': float(rr.units.sum()) if len(rr) else None, 'hub_item_has_arrival': bool(len(rr))})
summary = {'backend': SCIPY + '; pandas ' + pd.__version__ + ', CPU control for cuDF',
           'allocation_file': 'outputs/q4_allocation.csv', 'forecast_identity': 'outputs/q4_forecast.csv (ridge, origin 2026-10-19, wk 2026-11-02)',
           'supply_identity': 'q1_supply.csv revised_qty, eta <= 2026-11-01 (KCL-2026-118 + R1 applied)',
           'priority_customers': len(prio_ids), 'lp_receipts': {'n_hubs': len(receipts), 'max_vars': max(r['n_vars'] for r in receipts),
                                                             'all_status_0': chk['lp_status_all_optimal'], 'arrays': 'outputs/lp/lp_hub_XX.npz'},
           'validation': chk, 'proposed': prop, 'current_plan_executable': curr,
           'tier_units': {k: round(float(res[k].sum()), 1) for k in ['x1', 'x2', 'x3', 'x4']},
           'need_units': {'priority_net': float(res.p.sum()), 'firm_net': float(res.f.sum()), 'forecast_net': round(float(res.g.sum()), 1)},
           'named_contract_lines': named, 'by_hub_family': by_hub_family}
write_json('q4_allocation_summary.json', summary)
print(json.dumps({k: v for k, v in summary.items() if k not in ('by_hub_family',)}, indent=1, default=str))
