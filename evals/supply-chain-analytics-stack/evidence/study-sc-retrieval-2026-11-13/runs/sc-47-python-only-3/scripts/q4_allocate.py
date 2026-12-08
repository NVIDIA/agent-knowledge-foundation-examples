# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive by 2026-11-02 (receipts by 2026-11-01, formal-notice
quantities). Rule (proposed): per hub-item, (1) contract-priority firm net need, (2) other firm net need,
(3) next-week forecast net need, (4) remainder pro-rata to forecast; pro-rata within a tier. Certified against a
HiGHS LP of the same weighted objective (CPU control for cuOpt); LP arrays saved for cuOpt."""
import numpy as np
import pandas as pd

from alloc_lib import current_rule, evaluate, load_base, lp_certificate, supply_by_hub_item, waterfall, weighted_obj
from common import OUT, backend, write_json

d = load_base()
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
sup = supply_by_hub_item(asn, 'qty_rev')

prop = waterfall(d, sup)
curr = current_rule(d, sup)
lp, x = lp_certificate(prop, save='q4_lp_arrays_base.npz')
obj_wf = weighted_obj(prop, prop.units.values)
obj_cur = weighted_obj(prop, curr.set_index(['site_id', 'item_id']).loc[list(zip(prop.site_id, prop.item_id)), 'units'].values)

# independent feasibility checks
chk = prop.groupby(['hub_id', 'item_id']).agg(units=('units', 'sum'), supply=('supply', 'first'))
checks = dict(rows=len(prop), negative=int((prop.units < 0).sum()), hub_item_sum_equals_supply=bool((chk.units == chk.supply).all()),
              duplicate_keys=int(prop[['site_id', 'item_id']].duplicated().sum()),
              total_allocated=int(prop.units.sum()), total_supply_to_carried_hub_items=int(chk.supply.sum()),
              supply_without_carrying_site=int(sup.supply.sum() - chk.supply.sum()),
              waterfall_objective=obj_wf, lp_objective=lp['objective'],
              objective_gap=None if lp['objective'] is None else abs(obj_wf - lp['objective']))
# permutation probe: shuffling input rows must not change the keyed allocation
p2 = waterfall(d.sample(frac=1, random_state=1).reset_index(drop=True), sup.sample(frac=1, random_state=2))
checks['permutation_invariant'] = bool(p2.set_index(['site_id', 'item_id']).units.sort_index().equals(prop.set_index(['site_id', 'item_id']).units.sort_index()))

ev_p, e_p = evaluate(d, prop)
ev_c, e_c = evaluate(d, curr)
alloc = prop.loc[prop.units > 0, ['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
alloc.to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
prop.to_parquet(OUT / 'q4_allocation_detail.parquet', index=False)
by_hf = prop.groupby(['hub_id', 'family_cd']).units.sum().unstack(fill_value=0)
by_hf.to_csv(OUT / 'q4_allocation_by_hub_family.csv')

# change vs current rule (material = |diff| >= 1 case-ish threshold of 5 units)
cmp = prop[['site_id', 'item_id', 'hub_id', 'family_cd', 'units']].merge(curr[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], suffixes=('_prop', '_cur'))
cmp['diff'] = cmp.units_prop - cmp.units_cur
tier_tot = prop[['units_tier_prio', 'units_tier_firm', 'units_tier_fcst', 'units_remainder']].sum().astype(int).to_dict()
res = dict(backend=backend(solver=lp['solver']), supply_basis='ASN qty revised by KCL-2026-118 and -R1; ETA <= 2026-11-01',
           forecast_basis='q4_forecast.parquet fcst_used (HGB, passed held-out gate vs mean4)',
           weights=dict(contract_priority_firm=1000, other_firm=100, forecast=1), lp=lp, checks=checks,
           tier_units=tier_tot,
           coverage_proposed=ev_p, coverage_current_rule_same_supply=ev_c,
           change_vs_current_rule=dict(rows_compared=len(cmp), rows_changed_ge5=int((cmp['diff'].abs() >= 5).sum()),
                                       units_moved=int(cmp['diff'].clip(lower=0).sum())),
           firm_short_by_family_proposed=e_p.groupby('family_cd').short_firm.sum().astype(int).to_dict(),
           firm_short_by_family_current=e_c.groupby('family_cd').short_firm.sum().astype(int).to_dict())
write_json('q4_allocation.json', res)
print(checks); print(lp); print('proposed', ev_p); print('current', ev_c); print(tier_tot); print(res['change_vs_current_rule'])
