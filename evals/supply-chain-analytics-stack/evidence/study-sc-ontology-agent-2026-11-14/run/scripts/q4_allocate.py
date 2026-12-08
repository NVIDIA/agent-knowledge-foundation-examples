# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive by 2026-11-01 (ASN revised by KCL-2026-118 + R1).
Waterfall in alloc_lib.propose (fair share within tier). The tier totals are certified against a weighted LP
solved with SciPy HiGHS (CPU control for cuOpt); LP arrays are saved for cuOpt in outputs/q4_lp_arrays.npz."""
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

from alloc_lib import KEY, current_rule, evaluate, propose
from common import OUT, backend, load, save_csv, save_json

BK = backend('cuDF')
BKLP = f'SciPy {scipy.__version__} linprog(HiGHS), CPU control for cuOpt LP'
site = load('dim_site')[['site_id', 'hub_id']]
hub = load('dim_hub')
item = load('dim_item')[['item_id', 'family_cd']]
supply = pd.read_csv(OUT / 'q1_supply_asn.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock_site_item.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_site_item.csv')
lines = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')[['site_id', 'item_id', 'fc_model', 'supported', 'fc_base']]

amend = lines[lines.priority_src == 'contract amendment'].groupby(['site_id', 'item_id']).qty_ord.sum().rename('amend_due')
dem = fc.merge(firm, on=['site_id', 'item_id'], how='outer').merge(stock, on=['site_id', 'item_id'], how='left')
dem = dem.merge(amend.reset_index(), on=['site_id', 'item_id'], how='left')
dem[['firm_due', 'firm_due_p1', 'usable_ea', 'amend_due', 'fc_model']] = dem[
    ['firm_due', 'firm_due_p1', 'usable_ea', 'amend_due', 'fc_model']].fillna(0)
dem['supported'] = dem.supported.fillna(False).astype(bool)
dem = dem.merge(site, on='site_id').merge(item, on='item_id')
save_csv(dem, 'q4_demand_site_item.csv', BK)

arr = supply[supply.arrives_by_cutoff].groupby(KEY).qty_expected.sum().rename('avail').reset_index()
d, held = propose(arr, dem)
alloc = d.loc[d.alloc > 0, ['site_id', 'item_id', 'alloc']].rename(columns={'alloc': 'units'})
alloc = alloc.sort_values(['site_id', 'item_id'])
assert alloc.units.sum() + held.held.sum() == arr.avail.sum()
save_csv(alloc, 'q4_proposed_allocation.csv', BK)
save_csv(held, 'q4_units_held_at_hub.csv', BK)
detail = d[d.alloc > 0][['site_id', 'item_id', 'hub_id', 'family_cd', 'usable_ea', 'firm_due', 'firm_due_p1',
                         'fc_model', 'supported', 't1', 't2', 't3', 't4', 'alloc']]
save_csv(detail, 'q4_proposed_allocation_detail.csv', BK)

# ---- current rule on identical inputs
plan_sites = pd.read_csv(OUT / 'q2_current_plan_lines.csv')[['site_id', 'hub_id', 'item_id']]
cur, cur_held = current_rule(arr, plan_sites)
ev = {'proposed': evaluate(dem, alloc.rename(columns={'units': 'alloc'})), 'current_rule': evaluate(dem, cur)}
ev['proposed']['held_at_hub'] = int(held.held.sum())
ev['current_rule']['held_at_hub'] = int(cur_held.held.sum())

# ---- LP certification of tier totals: max sum w_t x_rt, 0<=x<=need, sum over hub-item <= avail
W = {'t1_need': 1e4, 't2_need': 1e2, 't3_need': 1.0}
var = []
for c, w in W.items():
    v = d.loc[d[c] > 0, KEY + [c]].rename(columns={c: 'ub'})
    v['tier'], v['w'] = c[:2], w
    var.append(v)
var = pd.concat(var, ignore_index=True)
gi = var.groupby(KEY).ngroup().values
avail = var[KEY].assign(g=gi).drop_duplicates('g').sort_values('g').merge(arr, on=KEY, how='left').avail.fillna(0).values
A = sp.csr_matrix((np.ones(len(var)), (gi, np.arange(len(var)))), shape=(gi.max() + 1, len(var)))
c = -var.w.values
ub = var.ub.round().values
res = linprog(c, A_ub=A, b_ub=avail, bounds=np.column_stack([np.zeros(len(var)), ub]), method='highs')
var['x'] = res.x
lp_tiers = var.groupby('tier').x.sum().round().astype(int).to_dict()
np.savez_compressed(OUT / 'q4_lp_arrays.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr,
                    A_shape=np.array(A.shape), b_ub=avail, lb=np.zeros(len(var)), ub=ub,
                    integrality=np.zeros(len(var), dtype=np.int8), backend=np.array(BKLP))

hubcd = dict(zip(hub.hub_id, hub.hub_cd))
bhf = d[d.alloc > 0].groupby(['hub_id', 'family_cd']).alloc.sum()
by_hub_family = {}
for (hh, f), u in bhf.items():
    by_hub_family.setdefault(hubcd[hh], {})[f] = int(u)
tiers = d[['t1', 't2', 't3', 't4']].sum().astype(int).to_dict()
kd = d[d.family_cd.isin(['FRAME', 'SENSOR'])]
out = {'backend': BK, 'lp_backend': BKLP, 'arrivals_by_cutoff': int(arr.avail.sum()),
       'allocated': int(alloc.units.sum()), 'held_at_hub': int(held.held.sum()), 'allocation_rows': int(len(alloc)),
       'tier_units': tiers, 'tier_needs': {c: int(d[c].sum()) for c in ['t1_need', 't2_need', 't3_need']},
       'lp': {'status': res.message, 'variables': int(len(var)), 'constraints': int(A.shape[0]),
              'tier_totals_lp': lp_tiers, 'matches_waterfall': all(abs(lp_tiers[k] - tiers[k]) <= 1 for k in lp_tiers)},
       'kestrel_families': {'arrivals': int(arr.merge(item, on='item_id').query("family_cd in ['FRAME','SENSOR']").avail.sum()),
                            'tier_units': kd[['t1', 't2', 't3', 't4']].sum().astype(int).to_dict(),
                            't3_need': int(kd.t3_need.sum())},
       'evaluation_identical_inputs': ev, 'by_hub_family': by_hub_family}
save_json('q4_allocation_summary.json', out)
print({k: v for k, v in out.items() if k not in ('by_hub_family',)})
