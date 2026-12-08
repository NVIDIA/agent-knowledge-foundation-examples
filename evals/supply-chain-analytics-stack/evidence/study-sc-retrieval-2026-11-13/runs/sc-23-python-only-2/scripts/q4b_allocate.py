# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive (revised Kestrel quantities, ETA <= 2026-11-01)."""
from alloc_lib import *

d = load_inputs()
asn = pd.read_csv(OUT / 'q1_asn_expected.csv')
sup = supply_table(asn, {})
alloc, info, _ = solve_lp(d, sup, save_prefix='q4_base')
cur = equal_split(d, sup)

# hub-items whose arrivals have no carrying site in the hub -> cannot be assigned to a site (held at hub)
held = sup.merge(d[['hub_id', 'item_id']].drop_duplicates(), on=['hub_id', 'item_id'], how='left', indicator=True)
held = held[held._merge == 'left_only'].drop(columns='_merge')
assert int(alloc.units.sum()) + int(held.supply.sum()) == int(sup.supply.sum()), 'unit conservation failed'

out = alloc[alloc.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
out.to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
alloc[['site_id', 'item_id', 'hub_id', 'family_cd', 'usable_ea', 'firm_due', 'priority_due', 'fcst_wk_2026_10_26', 'fcst_wk_2026_11_02',
       'need_P', 'need_F', 'need_A', 'need_B', 'lp_P', 'lp_F', 'lp_A', 'lp_B', 'residual_equal_split', 'units']].to_csv(OUT / 'q4_allocation_detail.csv', index=False)
held.to_csv(OUT / 'q4_held_at_hub_no_carrying_site.csv', index=False)
hub = q('select hub_id, hub_cd from dim_hub')
bhf = alloc.merge(hub, on='hub_id').groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in bhf.groupby(level=0)}
ev = [evaluate(d, cur.rename(columns={}), 'current rule (equal split) on actual arrivals'), evaluate(d, alloc, 'proposed tiered LP on actual arrivals')]
tier_use = {t: int(round(alloc['lp_' + t].sum())) for t in TIERS}
tier_need = {t: int(round(d.merge(sup[['hub_id', 'item_id']], on=['hub_id', 'item_id'])['need_' + t].sum())) for t in TIERS}
res = {'backend': f'pandas {pd.__version__}, CPU control for cuDF; scipy {scipy.__version__} linprog(HiGHS), CPU control for cuOpt LP',
       'lp': info, 'lp_arrays_for_cuopt': 'outputs/q4_base_lp_arrays.npz', 'tiers': {'weights': W, 'need_in_arriving_hub_items': tier_need, 'served_by_lp': tier_use},
       'arriving_units': int(sup.supply.sum()), 'allocated_to_sites': int(out.units.sum()), 'held_at_hub_no_carrying_site': int(held.supply.sum()),
       'held_hub_items': int(len(held)), 'residual_equal_split_units': int(alloc.residual_equal_split.sum()),
       'evaluation': ev, 'by_hub_family': by_hub_family,
       'priority_lines': alloc[alloc.priority_due > 0][['site_id', 'item_id', 'priority_due', 'usable_ea', 'units']].to_dict('records')}
write_json('q4_allocation_summary.json', res)
print(json.dumps({k: v for k, v in res.items() if k != 'by_hub_family'}, indent=1, default=str))
