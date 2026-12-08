# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive (base case: KCL-2026-118 + R1 quantities, ETA <= 2026-11-01)."""
import numpy as np
import pandas as pd

from alloc_engine import LP_BACKEND, allocate_current, allocate_proposed, evaluate, lp_check, needs_table
from common import OUT, backend, read, sql, write_json

BK = {'dataframe': backend('cuDF'), 'lp': LP_BACKEND}
site = sql('select site_id, hub_id from dim_site')
item = sql('select item_id, family_cd from dim_item')
hub = sql('select hub_id, hub_cd from dim_hub')
firm = read('q1_firm_due.parquet'); stock = read('q1_usable_stock.parquet'); fc = read('q4_forecast.parquet')

# ---- forecast handoff validation (keys, finiteness, units, horizon) with negative probes
def validate_fc(f):
    errs = []
    if f[['site_id', 'item_id']].duplicated().any(): errs.append('duplicate key')
    if not np.isfinite(f[['fc_2026-10-26', 'fc_2026-11-02']].to_numpy()).all(): errs.append('non-finite')
    if (f[['fc_2026-10-26', 'fc_2026-11-02']] < 0).any().any(): errs.append('negative')
    if set(f.unit) != {'EA/week'}: errs.append('wrong unit')
    if set(f.origin_wk) != {'2026-10-19'}: errs.append('stale origin')
    if len(f) != 300074: errs.append('missing/extra keys')
    return errs
probes = {'clean': validate_fc(fc), 'duplicate_key': validate_fc(pd.concat([fc, fc.head(1)])),
          'non_finite': validate_fc(fc.assign(**{'fc_2026-11-02': fc['fc_2026-11-02'].where(fc.index != 0, np.nan)})),
          'wrong_unit': validate_fc(fc.assign(unit=np.where(fc.index == 0, 'CS/week', 'EA/week'))),
          'stale_origin': validate_fc(fc.assign(origin_wk=np.where(fc.index == 0, '2026-10-12', '2026-10-19'))),
          'missing_key': validate_fc(fc.iloc[1:]),
          'permuted_rows': validate_fc(fc.sample(frac=1, random_state=1))}
assert probes['clean'] == [] and probes['permuted_rows'] == [] and all(probes[k] for k in probes if k not in ('clean', 'permuted_rows'))

need = needs_table(firm, stock, fc, site, item)
need.to_parquet(OUT / 'q4_needs.parquet', index=False)
asn = read('q1_asn_revised.parquet')
supply = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).qty_expected.sum().rename(columns={'qty_expected': 'S'})
plan = read('q2_plan_realized.parquet')

prop = allocate_proposed(need, supply, plan[['site_id', 'item_id', 'qty_alloc']])
orphan = supply.merge(prop[['hub_id', 'item_id']].drop_duplicates(), how='left', indicator=True).query('_merge == "left_only"')
held = int(prop.held_at_hub.sum()) + int(orphan.S.sum())
assert int(prop.units.sum()) + held == int(supply.S.sum()), 'supply not reconciled'
assert (prop.a1 <= prop.merge(need, on=['site_id', 'item_id']).n1.values).all()

# ---- LP cross-check: tier totals per hub-item must equal the greedy tier fill
info, tier_tot, _ = lp_check(need, supply, save_prefix=OUT / 'q4_lp_arrays.npz')
g = prop.groupby(['hub_id', 'item_id'])[['a1', 'a2', 'a3']].sum().reset_index()
cmp = g.merge(tier_tot, on=['hub_id', 'item_id'], how='outer').fillna(0)
info['tier_total_max_abs_diff_vs_greedy'] = float(max((cmp.a1 - cmp[1]).abs().max(), (cmp.a2 - cmp[2]).abs().max(), (cmp.a3 - cmp[3]).abs().max()))
info['greedy_objective'] = float((10000 * prop.a1 + 100 * prop.a2 + prop.a3).sum())
info['arrays'] = 'outputs/q4_lp_arrays.npz (c, A_eq CSR, b_eq, lb, ub, integrality; minimize) for cuOpt replay'

cur = allocate_current(plan.rename(columns={'qty_alloc': 'qty_alloc'}), supply)
r_prop, e_prop = evaluate(need, prop)
r_cur, e_cur = evaluate(need, cur)

alloc = prop.loc[prop.units > 0, ['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
alloc.to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
prop.to_parquet(OUT / 'q4_allocation_detail.parquet', index=False)
cur.to_parquet(OUT / 'q4_allocation_current_rules.parquet', index=False)
hf = prop.merge(hub, on='hub_id').groupby(['hub_cd', 'family_cd'], as_index=False)[['a1', 'a2', 'a3', 'a4', 'units']].sum()
hf.to_csv(OUT / 'q4_allocation_by_hub_family.csv', index=False)

changed = prop[['site_id', 'item_id', 'units']].merge(cur.rename(columns={'units': 'cur'})[['site_id', 'item_id', 'cur']], how='outer', on=['site_id', 'item_id']).fillna(0)
out = {'backend': BK, 'supply_units': int(supply.S.sum()), 'supply_hub_items': int(len(supply)), 'held_at_hub_units': held, 'orphan_hub_items_no_site_carries_item': int(len(orphan)), 'orphan_units': int(orphan.S.sum()),
       'need_totals': {k: int(need[k].sum()) for k in ['n1', 'n2', 'n3']}, 'need_site_items': int(len(need)),
       'forecast_validation_probes': probes, 'lp_check': info,
       'proposed': r_prop, 'current_rules_realized': r_cur,
       'tier_units': {'priority_firm': int(prop.a1.sum()), 'other_firm': int(prop.a2.sum()), 'advisory_wk_2026_11_02': int(prop.a3.sum()), 'beyond_need_to_fc_share': int(prop.a4.sum())},
       'site_items_changed_vs_current_gt5_units': int(((changed.units - changed.cur).abs() > 5).sum()),
       'rows_allocation_file': int(len(alloc)), 'allocation_file': 'outputs/q4_allocation_proposed.csv',
       'by_family': prop.groupby('family_cd')[['a1', 'a2', 'a3', 'a4', 'units']].sum().reset_index().to_dict('records')}
write_json('q4_allocation.json', out)
print(out['lp_check'], out['proposed'], out['current_rules_realized'], out['tier_units'], out['held_at_hub_units'], sep='\n')
