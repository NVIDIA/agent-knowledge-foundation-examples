# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: Propose an allocation of what will actually arrive (effective quantities per KCL-2026-118 + R1, ETA <=
2026-11-01). Tiered waterfall per hub-item, cross-checked by an LP (SciPy HiGHS, CPU control for cuOpt) whose
arrays are saved for cuOpt."""
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.optimize import linprog

from alloc_lib import TIERS, build_needs, evaluate, waterfall
from common import OUT, backend, prorata_scale, sql, write_json

BK = backend()
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
arr = asn[asn.arrives_by_cutoff]
supply = arr.groupby(['hub_id', 'item_id'], as_index=False).agg(supply=('qty_effective', 'sum'),
                                                                sup_id=('sup_id', 'first'))
needs = build_needs()
alloc = waterfall(needs, supply)

# ---------- checks ----------
key = ['hub_id', 'item_id']
per = alloc.groupby(key).agg(units=('units', 'sum'), unalloc=('unallocated_at_hub', 'first')).reset_index().merge(
    supply, on=key, how='right').fillna({'units': 0, 'unalloc': 0})
per.loc[per.units == 0, 'unalloc'] = per.supply  # hub-items with no candidate site
assert (per.units + per.unalloc == per.supply).all(), 'supply balance'
assert (alloc.units >= 0).all() and not alloc.duplicated(['site_id', 'item_id']).any()
for t in TIERS[:-1]:
    assert (alloc[t + '_alloc'] <= np.ceil(alloc[t]) + 1e-9).all(), t

# ---------- LP cross-check (tier totals are optimal for lexicographic weights) ----------
W = {'t1_prio_firm': 1e6, 't2_firm': 1e3, 't3_fcst': 1.0}
cols, ub, cost, grp = [], [], [], []
g = alloc.groupby(key).ngroup().to_numpy()
for t in W:
    m = alloc[t].to_numpy() > 0
    idx = np.flatnonzero(m)
    cols.append(np.c_[idx, np.full(len(idx), list(W).index(t))]); ub.append(alloc[t].to_numpy()[m])
    cost.append(np.full(len(idx), -W[t])); grp.append(g[m])
cols, ub, cost, grp = np.vstack(cols), np.concatenate(ub), np.concatenate(cost), np.concatenate(grp)
ng = g.max() + 1
A = sparse.csr_matrix((np.ones(len(grp)), (grp, np.arange(len(grp)))), shape=(ng, len(grp)))
b = alloc.groupby(g).supply.first().to_numpy().astype(float)
res = linprog(cost, A_ub=A, b_ub=b, bounds=np.c_[np.zeros(len(ub)), ub], method='highs')
np.savez_compressed(OUT / 'q4_lp_arrays_for_cuopt.npz', c=cost, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr,
                    A_shape=np.array(A.shape), b_ub=b, lb=np.zeros(len(ub)), ub=ub, integrality=np.zeros(len(ub)),
                    var_row=cols[:, 0], var_tier=cols[:, 1])
lp_tier = {t: float(res.x[cols[:, 1] == i].sum()) for i, t in enumerate(W)} if res.status == 0 else None
wf_tier = {t: int(alloc[t + '_alloc'].sum()) for t in W}
wf_obj = -sum(W[t] * wf_tier[t] for t in W)
lp_check = {'solver': f'scipy {scipy.__version__} linprog HiGHS, CPU control for cuOpt LP', 'status': res.message,
            'variables': len(ub), 'constraints': int(ng), 'objective_lp': float(res.fun), 'objective_waterfall': wf_obj,
            'relative_gap': float(abs(res.fun - wf_obj) / abs(res.fun)), 'tier_units_lp': lp_tier,
            'tier_units_waterfall': wf_tier,
            'note': 'LP is continuous; waterfall is integer with largest-remainder rounding, so gap <= rounding'}

# ---------- outputs ----------
out_cols = ['site_id', 'item_id', 'units']
prop = alloc.loc[alloc.units > 0, out_cols].sort_values(['site_id', 'item_id'])
prop.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
alloc.to_parquet(OUT / 'q4_allocation_detail.parquet', index=False)
items = sql('select item_id, family_cd from dim_item')
hubs = sql('select hub_id, hub_cd from dim_hub')
bhf = alloc.merge(items, on='item_id').merge(hubs, on='hub_id').pivot_table(
    index='hub_cd', columns='family_cd', values='units', aggfunc='sum', fill_value=0)
bhf.to_csv(OUT / 'q4_by_hub_family.csv')

# compare with current rule (released plan pro-rata to revised supply) on identical needs/supply
cur = pd.read_parquet(OUT / 'q2_current_rule_on_revised_supply.parquet')
ev_prop, ev_cur = evaluate(alloc, needs), evaluate(cur, needs)
churn = alloc[['site_id', 'item_id', 'units']].merge(cur[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'],
                                                      how='outer', suffixes=('', '_cur')).fillna(0)
fam_churn = churn.merge(items, on='item_id').assign(moved=lambda x: (x.units - x.units_cur).abs()).groupby(
    'family_cd').agg(prop=('units', 'sum'), cur=('units_cur', 'sum'), moved=('moved', 'sum'))
fam_churn['moved_pct_of_prop'] = (fam_churn.moved / 2 / fam_churn.prop).round(4)
fam_churn.to_csv(OUT / 'q4_vs_current_by_family.csv')

prio_unserved = needs[(needs.t1_prio_firm > 0)].merge(alloc[['site_id', 'item_id', 't1_prio_firm_alloc']],
                                                         on=['site_id', 'item_id'], how='left').fillna(0)
prio_unserved['unserved'] = prio_unserved.t1_prio_firm - prio_unserved.t1_prio_firm_alloc
prio_unserved = prio_unserved[prio_unserved.unserved > 0]
prio_unserved.merge(supply[key + ['supply']], on=key, how='left').to_csv(OUT / 'q4_priority_unserved.csv', index=False)

out = {'backend': BK, 'rule': 'tiered waterfall per hub-item: T1 priority firm net, T2 other firm net, '
                              'T3 forecast (history-supported) net, T4 remainder pro-rata to forecast (else released plan qty)',
       'supply_units': int(supply.supply.sum()), 'allocated_units': int(prop.units.sum()),
       'unallocated_units_at_hub': int(per.unalloc.sum()),
       'hub_items_without_candidate_site': int((per.units == 0).sum()),
       'allocation_rows': len(prop), 'tier_units': {t: int(alloc[t + '_alloc'].sum()) for t in TIERS},
       'tier_need': {t: int(needs.merge(supply[key], on=key)[t].sum()) for t in TIERS[:-1]},
       'proposed': ev_prop, 'current_rule_same_inputs': ev_cur,
       'priority_firm_net_unserved_units': int(prio_unserved.unserved.sum()),
       'priority_unserved_no_arriving_supply': int(prio_unserved.merge(supply[key], on=key, how='left',
                                                                         indicator=True)._merge.eq('left_only').sum()),
       'lp_check': lp_check, 'units_moved_vs_current_rule_by_family': fam_churn.reset_index().to_dict('records')}
write_json('q4_allocation_summary.json', out)
print(pd.DataFrame({'proposed': ev_prop, 'current': ev_cur})); print(out['tier_units'], out['tier_need'])
print(lp_check); print(fam_churn)
