# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive by 2026-11-01 (expected qty per governing supplier notices)."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, save_npz
from common import OUT, sql, dump, to_csv
import scipy
from alloc_core import demand_table, waterfall, equal_split_rule, evaluate, PRIORITY_CUSTOMERS

sites = sql('select site_id, hub_id from dim_site'); hubs = sql('select hub_id, hub_cd from dim_hub')
items = sql('select item_id, family_cd from dim_item')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv'); stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
fc = pd.read_csv(OUT / 'q4_forecast_wk20261102.csv')
sup = pd.read_csv(OUT / 'q1_supply_asn_revised.csv')
supply = sup[sup.arrives_by].groupby(['hub_id', 'item_id'], as_index=False).qty_expected.sum().rename(columns={'qty_expected': 'qty'})

d = demand_table(firm, stock, fc, sites)
prop = waterfall(d, supply)
cur = equal_split_rule(d, supply)
ev = [evaluate(cur, 'current rule (equal split, REL v3) on expected arrivals'), evaluate(prop, 'proposed waterfall')]

# --- LP cross-check (tiers 1-3) per hub-item with min-max unfilled fraction for tier 3; saved for cuOpt
g = prop[['hub_id', 'item_id']].drop_duplicates().reset_index(drop=True).merge(supply, how='left').fillna({'qty': 0})
g['gid'] = np.arange(len(g))
p = prop.merge(g[['hub_id', 'item_id', 'gid']])
K, G = len(p), len(g)
n1, n2, n3 = (np.ceil(p[c].to_numpy() - 1e-9) for c in ['n1', 'n2', 'n3'])
# variables: a1[K], a2[K], a3[K], z[G]
nv = 3 * K + G
D3g = np.bincount(p.gid, weights=n3, minlength=G)
c = np.concatenate([-1e6 * np.ones(K), -1e3 * np.ones(K), -np.ones(K), 1e-3 * D3g])
rows, cols, vals = [], [], []
k = np.arange(K)
for blk in range(3):  # supply rows: sum a1+a2+a3 over group <= S_g
    rows += [p.gid.to_numpy()]; cols += [blk * K + k]; vals += [np.ones(K)]
# fairness rows: -a3_k - n3_k z_g <= -n3_k  (only where n3 > 0)
m = n3 > 0; km = k[m]; r0 = G + np.arange(m.sum())
rows += [r0, r0]; cols += [2 * K + km, 3 * K + p.gid.to_numpy()[m]]; vals += [-np.ones(m.sum()), -n3[m]]
A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(G + m.sum(), nv)).tocsr()
b = np.concatenate([g.qty.to_numpy(float), -n3[m]])
bounds = np.column_stack([np.zeros(nv), np.concatenate([n1, n2, n3, np.ones(G)])])
save_npz(OUT / 'q4_lp_A_ub.npz', A)
np.savez(OUT / 'q4_lp_arrays.npz', c=c, b_ub=b, lb=bounds[:, 0], ub=bounds[:, 1], integrality=np.zeros(nv, int))
lp = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs')
a_lp = lp.x[:3 * K].reshape(3, K)
viol = float(max(0, (A @ lp.x - b).max()))
tiers_lp = a_lp.sum(1); tiers_wf = [prop.a_n1.sum(), prop.a_n2.sum(), prop.a_n3.sum()]
z = lp.x[3 * K:]
lp_check = {'solver': f'scipy {scipy.__version__} linprog HiGHS (CPU control for cuOpt LP)', 'status': int(lp.status), 'message': lp.message,
            'objective': float(lp.fun), 'n_vars': nv, 'n_rows': int(A.shape[0]), 'max_constraint_violation': viol,
            'tier_totals_lp': [round(float(t), 2) for t in tiers_lp], 'tier_totals_waterfall_integer': [int(t) for t in tiers_wf],
            'max_abs_site_item_diff_tier3_vs_waterfall': float(np.abs(a_lp[2] - prop.a_n3.to_numpy()).max()),
            'arrays': ['outputs/q4_lp_arrays.npz', 'outputs/q4_lp_A_ub.npz'],
            'formulation': 'min -1e6*sum a1 - 1e3*sum a2 - sum a3 + 1e-3*sum_g D3_g z_g; sum_g(a1+a2+a3)<=S_g; a3_k + n3_k z_g >= n3_k; 0<=a_t<=n_t; 0<=z<=1'}

# --- independent checks on the proposed integer allocation
chk = prop.groupby(['hub_id', 'item_id']).units.sum().rename('alloc').reset_index().merge(supply, how='outer').fillna(0)
checks = {'no_hub_item_over_supply': bool((chk.alloc <= chk.qty).all()), 'non_negative_integer': bool((prop.units >= 0).all()),
          'units_allocated': int(prop.units.sum()), 'units_arriving': int(supply.qty.sum()),
          'units_unallocated_no_eligible_site': int(chk.loc[chk.alloc == 0, 'qty'].sum() - 0),
          'hub_items_no_eligible_site': int(((chk.alloc == 0) & (chk.qty > 0)).sum()),
          'priority_lines_due': firm[firm.cust_id.isin(PRIORITY_CUSTOMERS)][['so_id', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt']].to_dict('records')}
unalloc = chk[(chk.alloc < chk.qty)].assign(unallocated=lambda x: x.qty - x.alloc).merge(hubs).merge(items)
to_csv(unalloc, 'q4_unallocated_at_hub.csv')

alloc = prop[prop.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
to_csv(alloc, 'q4_proposed_allocation.csv')
detail = prop.merge(items).merge(hubs)
to_csv(detail, 'q4_proposed_allocation_detail.csv')
byhf = detail.groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {f: int(v) for f, v in byhf[h].items()} for h in byhf.index.get_level_values(0).unique()}
# priority lines detail
pr = detail[detail.firm_prio > 0][['site_id', 'item_id', 'firm_prio', 'firm_other', 'usable_ea', 'n1', 'a_n1', 'units']]
cur_pr = cur.merge(pr[['site_id', 'item_id']])[['site_id', 'item_id', 'units']].rename(columns={'units': 'units_current_rule'})
dump('q4_allocation_summary.json', {'evaluation': ev, 'lp_crosscheck': lp_check, 'checks': checks,
                                    'priority_site_items': pr.merge(cur_pr).to_dict('records'),
                                    'tier_totals': {t: int(prop['a_' + t].sum()) for t in ['n1', 'n2', 'n3', 'spill']},
                                    'by_hub_family': by_hub_family,
                                    'by_family': detail.groupby('family_cd').units.sum().astype(int).to_dict(),
                                    'assumptions': ['supply = ASN eta<=2026-11-01 at notice-revised qty (KCL-2026-118, R1 for HUB-CE-18)',
                                                    'eligible sites = sites with a forecast row for the hub-item (same population as REL plan)',
                                                    'stock serves priority firm, then other firm, then forecast',
                                                    'forecast need = wk 2026-11-02 forecast minus stock left after firm; firm orders not netted from forecast',
                                                    'no cross-hub or site-to-site transfers']})
print(json.dumps(ev, indent=1)); print(lp_check); print({k: v for k, v in checks.items() if k != 'priority_lines_due'}); print(pr.merge(cur_pr))
