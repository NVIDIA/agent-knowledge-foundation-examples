# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of the units that will actually arrive (binding supply, ETA <= 2026-11-01)."""
import pandas as pd

from alloc_lib import build_needs, check_feasible, evaluate, outcome, solve_lp, waterfall
from common import OUT, backend, equal_split, expected_supply, hub_item_supply, site_items, sql, write_json

res = {'backend': backend('cuDF'), 'forecast': 'outputs/q4_forecast.csv (ridge_lags_v1, origin 2026-10-19)',
       'supply': 'binding: ASN in window with KCL-2026-118 / R1 revisions (outputs/q1_expected_supply_asn.csv)'}
cov = pd.read_csv(OUT / 'q2_site_item_coverage.csv')
fc = pd.read_csv(OUT / 'q4_forecast.csv')
need = build_needs(cov, fc)
supply = hub_item_supply(expected_supply())
carry = site_items()
orph = supply.merge(carry[['hub_id', 'item_id']].drop_duplicates(), how='left', indicator=True)
orph = orph[orph['_merge'] == 'left_only'].drop(columns='_merge')
res['orphan_supply'] = {'hub_items': len(orph), 'units': int(orph['supply'].sum()),
                        'note': 'no site under the hub carries the item; held at hub pending planner decision'}
orph.to_csv(OUT / 'q4_orphan_supply.csv', index=False)
sup_ok = supply.drop(orph.index)

lp = solve_lp(need, sup_ok, 'q4_base')
d = waterfall(need, sup_ok)
ev = evaluate(d)
res['lp'] = lp
res['proposed'] = {'eval': ev, 'feasibility': check_feasible(d, sup_ok),
                   'matches_lp_optimum': bool(lp['objective'] is not None and abs(ev['objective'] - lp['objective']) <= 1e-6 * max(1, lp['objective']))}
# current rule on identical supply and needs (comparison)
cur = equal_split(sup_ok, carry).merge(need, on=['site_id', 'item_id', 'hub_id', 'family_cd'], how='left')
full = need.merge(d[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
fullc = need.merge(cur[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
res['outcome_proposed'] = outcome(full, None)
res['outcome_current_rule'] = outcome(fullc, None)
res['eval_current_rule'] = evaluate(cur)
d[['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id']).to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
d.to_csv(OUT / 'q4_allocation_detail.csv', index=False)
hubs = sql('select hub_id, hub_cd from dim_hub')
bhf = d.merge(hubs).groupby(['hub_cd', 'family_cd'])['units'].sum().reset_index()
bhf.to_csv(OUT / 'q4_by_hub_family.csv', index=False)
fam = pd.DataFrame({'proposed': full.groupby('family_cd')['units'].sum(), 'current_rule': fullc.groupby('family_cd')['units'].sum()})
res['units_by_family'] = fam.astype(int).reset_index().to_dict('records')
# P1 contract lines detail
p1 = full[full['firm_due_p1'] > 0][['site_id', 'item_id', 'hub_id', 'stock', 'firm_due', 'firm_due_p1', 'n1', 'units']]
p1 = p1.merge(supply, on=['hub_id', 'item_id'], how='left')
res['p1_contract_site_items'] = p1.to_dict('records')
write_json('q4_allocation.json', res)
print(lp); print(res['proposed']); print(res['outcome_proposed']); print(res['outcome_current_rule'])
