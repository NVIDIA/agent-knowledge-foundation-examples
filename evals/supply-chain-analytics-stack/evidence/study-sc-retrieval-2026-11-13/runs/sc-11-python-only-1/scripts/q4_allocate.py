# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of revised arrivals (by 2026-11-01) to sites: tiered need-based water-filling,
cross-checked against an LP (SciPy HiGHS = CPU control for cuOpt). LP arrays saved for cuOpt."""
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.optimize import linprog
from common import *
from alloc_lib import TIERS, WEIGHTS, needs, tiered_allocate, evaluate, equal_split

base = pd.read_csv(OUT / 'q1_site_item_base.csv')
fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')[['site_id', 'item_id', 'fcst_plan', 'fcst_plan_p90', 'fcst_plan_method', 'history_supported']]
sup = pd.read_csv(OUT / 'q1_supply_hub_item.csv').groupby(['hub_id', 'item_id'])[['qty_asn', 'qty_revised', 'qty_notice_only']].sum().reset_index()
plan = pd.read_csv(OUT / 'q2_current_plan_site_item.csv')[['site_id', 'item_id', 'alloc_rel_plan']]

d = base.merge(fc, on=['site_id', 'item_id'], how='left').merge(plan, on=['site_id', 'item_id'], how='left')
d['fcst_plan'] = d.fcst_plan.fillna(0); d['fcst_plan_p90'] = d.fcst_plan_p90.fillna(0); d['alloc_rel_plan'] = d.alloc_rel_plan.fillna(0)
d = needs(d)
elig = d.merge(sup.rename(columns={'qty_revised': 'supply'}), on=['hub_id', 'item_id'], how='inner')
stranded = sup.merge(d[['hub_id', 'item_id']].drop_duplicates(), how='left', indicator=True).query('_merge=="left_only"')

alloc = tiered_allocate(elig, 'supply')
res = d.merge(alloc[['site_id', 'item_id', 'units'] + ['a_' + t for t in TIERS] + ['a_t4_leftover']], on=['site_id', 'item_id'], how='left')
res[['units'] + ['a_' + t for t in TIERS] + ['a_t4_leftover']] = res[['units'] + ['a_' + t for t in TIERS] + ['a_t4_leftover']].fillna(0).astype(int)
write_csv(res, 'q4_allocation_detail.csv')
outfile = res.loc[res.units > 0, ['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
outfile.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
(OUT / 'q4_proposed_allocation.csv.meta.json').write_text(json.dumps({'backend': backend(), 'rows': int(len(outfile)), 'units': int(outfile.units.sum()),
    'supply_basis': 'ASN arriving <=2026-11-01, Kestrel qty per KCL-2026-118 (DOC-07593) and HUB-CE-18 per KCL-2026-118-R1 (DOC-07361)', 'status': 'PROPOSED_FOR_REVIEW'}, indent=2))

# ---------------- LP cross-check (same tiers): max sum w_t x_{s,t}  s.t. sum_s,t x <= S_hub_item, 0<=x<=need
rows = []
for t in TIERS:
    v = elig.loc[elig[t] > 0, ['hub_id', 'item_id', 'site_id', t]].rename(columns={t: 'ub'}); v['tier'] = t; rows.append(v)
V = pd.concat(rows, ignore_index=True)
hk = elig[['hub_id', 'item_id', 'supply']].drop_duplicates().reset_index(drop=True); hk['row'] = np.arange(len(hk))
V = V.merge(hk[['hub_id', 'item_id', 'row']], on=['hub_id', 'item_id'])
c = -V.tier.map(WEIGHTS).values
A = sparse.csr_matrix((np.ones(len(V)), (V.row.values, np.arange(len(V)))), shape=(len(hk), len(V)))
b = hk.supply.values.astype(float)
np.savez_compressed(OUT / 'q4_lp_arrays.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=np.array(A.shape),
                    b_ub=b, lb=np.zeros(len(V)), ub=V.ub.values.astype(float), integrality=np.zeros(len(V), dtype=np.int8))
write_csv(V[['hub_id', 'item_id', 'site_id', 'tier', 'ub', 'row']], 'q4_lp_variable_keys.csv')
(OUT / 'q4_lp_arrays.npz.meta.json').write_text(json.dumps({'backend': backend(), 'built_for': 'cuOpt LP (not run); solved here with SciPy HiGHS as CPU control'}, indent=2))
lp = linprog(c, A_ub=A, b_ub=b, bounds=np.c_[np.zeros(len(V)), V.ub.values], method='highs')
V['x'] = lp.x
lp_t = V.groupby(['hub_id', 'item_id', 'tier']).x.sum().unstack(fill_value=0)
wf_t = alloc.groupby(['hub_id', 'item_id'])[['a_' + t for t in TIERS]].sum(); wf_t.columns = TIERS
lp_t = lp_t.reindex(index=wf_t.index, columns=TIERS, fill_value=0)
wf_obj = float(sum(WEIGHTS[t] * wf_t[t].sum() for t in TIERS))
# independent feasibility check of the integer proposal
chk = alloc.groupby(['hub_id', 'item_id']).agg(u=('units', 'sum'), s=('supply', 'first'))
feas = {'hub_item_rows': int(len(chk)), 'sum_equals_supply': int((chk.u == chk.s).sum()), 'negative_units': int((alloc.units < 0).sum()),
        'tier_alloc_exceeds_need': int(sum((alloc['a_' + t] > alloc[t] + 1e-9).sum() for t in TIERS))}
lpinfo = {'solver': f'scipy {scipy.__version__} linprog(method="highs"), CPU control for cuOpt LP', 'status': int(lp.status), 'message': lp.message,
          'variables': int(len(V)), 'constraints': int(len(hk)), 'lp_objective': float(-lp.fun), 'waterfill_objective': wf_obj,
          'objective_gap': float(-lp.fun - wf_obj), 'max_abs_tier_total_diff_per_hub_item': float((lp_t - wf_t).abs().max().max()),
          'arrays': 'outputs/q4_lp_arrays.npz (+ q4_lp_variable_keys.csv), minimise c@x s.t. A x <= b_ub, lb<=x<=ub'}

cur = equal_split(plan.merge(base[['site_id', 'item_id', 'hub_id']], on=['site_id', 'item_id']).merge(sup.rename(columns={'qty_revised': 'supply'}), on=['hub_id', 'item_id']), 'supply')
dc = d.merge(cur[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
by_hf = res.groupby(['hub_id', 'family_cd']).units.sum().reset_index().merge(sql('select hub_id, hub_cd from dim_hub'))
write_csv(by_hf, 'q4_allocation_hub_family.csv')
summ = {'supply_units_arriving_revised': int(sup.qty_revised.sum()), 'allocated_units': int(res.units.sum()),
        'stranded_supply_hub_items_no_site': int(len(stranded)), 'stranded_units': int(stranded.qty_revised.sum()),
        'eligible_site_items': int(len(elig)),
        'tier_needs': {t: float(elig[t].sum()) for t in TIERS}, 'tier_allocated': {t: int(alloc['a_' + t].sum()) for t in TIERS}, 'leftover_allocated_equal_weeks_cover': int(alloc.a_t4_leftover.sum()),
        'proposed': evaluate(res), 'current_rule_same_supply': evaluate(dc),
        'proposed_by_family': res.groupby('family_cd').apply(lambda g: evaluate(g), include_groups=False).to_dict(),
        'current_by_family': dc.groupby('family_cd').apply(lambda g: evaluate(g), include_groups=False).to_dict(),
        'rows_in_allocation_file': int(len(outfile)), 'feasibility': feas, 'lp_crosscheck': lpinfo,
        'policy': 'stock nets priority firm, then other firm, then wk1 forecast; arrivals fill T1 priority firm (master P1 + in-force contract amendments) -> T2 other firm -> T3 forecast need (history model) with equal fill fraction per tier within hub-item; leftover equalises weeks of cover (stock+alloc-firm)/forecast'}
write_json('q4_allocation_summary.json', summ)
print(json.dumps({k: v for k, v in summ.items() if not k.endswith('_by_family')}, indent=1, default=str))
