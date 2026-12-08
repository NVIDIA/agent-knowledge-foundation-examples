# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive (revised ASN quantities, ETA <= 2026-11-01)."""
import pandas as pd

from alloc_lp import current_rule, evaluate, load_inputs, proposed
from common import OUT, backend, write_json

BACKEND = backend('highs')
d, base_fc_sites, items = load_inputs()
asn = pd.read_csv(OUT / 'q1_asn_effective.csv')
supply = asn[asn.arrives_by_need_by].groupby(['hub_id', 'item_id'], as_index=False).qty_effective.sum().rename(columns={'qty_effective': 'qty'})

alloc, diag, _ = proposed(d, base_fc_sites, supply, tag='q4_base')
assert diag['status'] == 0 and diag['supply_violation_max'] <= 0 and diag['negative_held'] == 0, diag
cur = current_rule(supply, base_fc_sites)
m_prop, e_prop = evaluate(d, alloc, 'proposed LP on revised supply')
m_cur, e_cur = evaluate(d, cur, 'current rule on revised supply')

alloc[['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id']).to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
detail = alloc.merge(d[['site_id', 'item_id', 'hub_id', 'family_cd', 'usable_ea', 'firm_due', 'firm_due_priority', 'need_P', 'need_F', 'need_C', 'fc_used']],
                     on=['site_id', 'item_id'], how='left')
detail.to_csv(OUT / 'q4_proposed_allocation_detail.csv', index=False)
hubs = pd.read_sql if False else None
from common import q
hubmap = q('select hub_id, hub_cd from dim_hub')
by_hf = detail.merge(hubmap, on='hub_id').pivot_table(index='hub_cd', columns='family_cd', values='units', aggfunc='sum', fill_value=0)
by_hf.to_csv(OUT / 'q4_alloc_by_hub_family.csv')
# check: allocation totals = arriving supply minus held
check = {'arriving_units': int(supply.qty.sum()), 'allocated_units': int(alloc.units.sum()), 'held_at_hub': diag['held_at_hub_units'],
         'balance_ok': int(supply.qty.sum()) == int(alloc.units.sum()) + diag['held_at_hub_units'],
         'rows': len(alloc), 'sites': int(alloc.site_id.nunique())}
# where units move vs current rule
cmpd = alloc[['site_id', 'item_id', 'units']].merge(cur, on=['site_id', 'item_id'], how='outer', suffixes=('_prop', '_cur')).fillna(0)
cmpd['diff'] = cmpd.units_prop - cmpd.units_cur
check['site_items_changed_by_ge_5_units'] = int((cmpd['diff'].abs() >= 5).sum())
check['units_moved'] = int(cmpd['diff'].clip(lower=0).sum())
# priority customers' lines (contract) coverage
so = pd.read_csv(OUT / 'q1_order_lines_classified.csv')
pl = so[(so.bucket == 'firm_due') & so.contract_priority]
pr = pl.groupby(['cust_nm', 'site_id', 'item_id']).qty_ord.sum().reset_index().merge(
    e_prop[['site_id', 'item_id', 'usable_ea', 'units', 'firm_due', 'firm_due_priority', 'prio_cov']], on=['site_id', 'item_id'], how='left').merge(
    e_cur[['site_id', 'item_id', 'units', 'prio_cov']].rename(columns={'units': 'units_current_rule', 'prio_cov': 'prio_cov_current_rule'}), on=['site_id', 'item_id'], how='left')
pr.to_csv(OUT / 'q4_priority_customer_lines.csv', index=False)

out = {'backend': BACKEND, 'lp': diag, 'balance': check, 'metrics': [m_cur, m_prop],
       'lp_arrays': 'outputs/lp_q4_base.npz (c, CSR A, b_ub, lb, ub, integrality) for cuOpt replay',
       'assumptions': ['supply = revised ASN units (formal notice DOC-07593, correction DOC-07361) with ETA <= 2026-11-01, by hub and item',
                       'sites receive only from their own hub (dim_site.hub_id); no inter-hub transfer data exists',
                       'usable stock (status 10, EA) nets firm due first, contract-priority lines first',
                       'advisory tier = history-model forecast for week 2026-11-02 net of stock left after firm due; BASE not used',
                       'leftover after tiers spread to hub forecast-row sites in proportion to history forecast']}
write_json('q4_allocation.json', out)
print(pd.DataFrame([m_cur, m_prop]).T.to_string()); print(diag); print(check)
print(pr.to_string())
