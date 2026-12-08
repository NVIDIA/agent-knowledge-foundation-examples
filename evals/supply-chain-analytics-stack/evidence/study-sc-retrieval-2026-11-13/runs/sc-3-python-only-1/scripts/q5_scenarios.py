# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite? Current rule vs proposed LP on identical supply, stock and demand.

Scenarios (R0 is a counterfactual reference only: ASN quantities as if the cut had not happened;
each changes only the listed inputs; stock, firm orders, P1 list and forecast are held fixed):
  base            ASN + KCL-2026-118 + R1 (DOC-02102, DOC-02619)
  W1_r1_fails     HUB-CE-18 back to the original notice quantity (60% instead of R1's 80%)
  W2_cut_all      W1 + Kestrel ASNs not named in the notice (hubs 19-30) also delivered at 60%
  E_frame         base + Cobalt Supply 2 quote DOC-01531: up to 517 FRAME units, USD 40/unit (valid to 2026-11-05)
  E_drive         base + Ember Manufacturing 4 quote DOC-02167: up to 660 DRIVE units, USD 24/unit (valid to 2026-11-05)
  E_both          base + both valid quotes
  W2_E_both       W2 + both valid quotes
Excluded: Delta Industries 3 sensor quote DOC-04007 expired 2026-10-25 (before the 2026-10-26 as-of date).
Expedite destination hub and item are not stated in the quotes; the LP is allowed to place them at any hub-item of the
family (an assumption to confirm). Under the current rule, expedited units are placed at the same hub-items the LP chose
and split by the released plan's shares; where the plan has no line they stay unallocated.
"""
import numpy as np
import pandas as pd

from alloc_model import SOLVER, current_rule, evaluate, load_static, solve, supply
from common import OUT, backend, read, write_json

quotes = read('q1_quotes.csv')
valid = quotes[quotes.valid_at_as_of]
EXP = {r.family_cd: {'units': int(r.units), 'usd_per_unit': float(r.usd_per_unit), 'doc': r.doc} for r in valid.itertuples()}
scen = {
    'R0_no_cut_reference': {'no_cut': True}, 'base': {}, 'W1_r1_fails': {'r1_fails': True}, 'W2_cut_all': {'r1_fails': True, 'cut_unlisted_kestrel': True},
    'E_frame': {'expedite': {'FRAME': EXP['FRAME']}}, 'E_drive': {'expedite': {'DRIVE': EXP['DRIVE']}},
    'E_both': {'expedite': EXP}, 'W2_E_both': {'r1_fails': True, 'cut_unlisted_kestrel': True, 'expedite': EXP},
}
static = load_static()
rows, receipts, exp_rows, fam_rows = [], {}, [], []


def fam_cov(alloc, name, pol):
    n = static['needs'].merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    a = n.usable_ea + n.units
    firm = n.firm_p1 + n.firm_other
    cf = np.minimum(firm, a)
    c3 = np.minimum(n.fc_wk1, a - cf)
    g = n.assign(firm=firm, cf=cf, c3=c3).groupby('family_cd')[['firm', 'cf', 'fc_wk1', 'c3', 'units']].sum().reset_index()
    g['scenario'], g['policy'] = name, pol
    fam_rows.append(g)

for name, sc in scen.items():
    hs, exp = supply(sc)
    res, rec = solve(static, hs, expedite=exp, save_arrays=f'q5_lp_arrays_{name}.npz')
    receipts[name] = rec
    if res is None:
        rows.append({'scenario': name, 'policy': 'proposed_lp', 'status': 'solver_failed'})
        continue
    eu = res['expedite_used']
    xunits = float(eu.expedite_units.sum()) if len(eu) else 0.0
    hs_cur = hs.copy()
    if len(eu):  # same expedited units at the same hub-items for the current rule
        add = eu.groupby(['hub_id', 'item_id'], as_index=False).expedite_units.sum()
        hs_cur = hs_cur.merge(add, on=['hub_id', 'item_id'], how='outer').fillna(0)
        hs_cur['S'] = hs_cur.S + hs_cur.expedite_units
        hs_cur = hs_cur[['hub_id', 'item_id', 'S']]
    cur = current_rule(static, hs_cur)
    r_cur = evaluate(static, cur, hs, name, extra_supply=xunits)
    r_lp = evaluate(static, res['alloc'], hs, name, extra_supply=xunits)
    cost = sum(float(eu.loc[eu.family_cd == f, 'expedite_units'].sum()) * v['usd_per_unit'] for f, v in exp.items()) if len(eu) else 0.0
    fam_cov(cur, name, 'current_rule'); fam_cov(res['alloc'], name, 'proposed_lp')
    for pol, r in [('current_rule', r_cur), ('proposed_lp', r_lp)]:
        r.update({'policy': pol, 'expedite_units': xunits, 'expedite_cost_usd': cost, 'status': 'ok'})
        rows.append(r)
    if len(eu):
        eu = eu.merge(res['alloc'].groupby(['hub_id', 'item_id'])[['p1_firm', 'other_firm']].sum().reset_index(), on=['hub_id', 'item_id'], how='left')
        eu['scenario'] = name
        exp_rows.append(eu)
    if name in ('W2_cut_all',):
        res['alloc'][['site_id', 'item_id', 'units']].query('units > 0').to_csv(OUT / f'q5_allocation_{name}.csv', index=False)
tab = pd.DataFrame(rows)
cols = ['scenario', 'policy', 'supply_units', 'expedite_units', 'expedite_cost_usd', 'allocated_units', 'unallocated_units',
        'firm_coverage_pct', 'firm_short', 'p1_short', 'p1_customers_site_items_short', 'firm_short_site_items',
        'wk1_forecast_coverage_pct', 'wk1_forecast_covered', 'status']
tab = tab[cols]
tab.to_csv(OUT / 'q5_scenarios.csv', index=False)
fam = pd.concat(fam_rows)
fam['firm_cov_pct'] = (100 * fam.cf / fam.firm).round(2)
fam['wk1_cov_pct'] = (100 * fam.c3 / fam.fc_wk1).round(2)
fam.to_csv(OUT / 'q5_family_coverage.csv', index=False)
expd = pd.concat(exp_rows) if exp_rows else pd.DataFrame()
expd.to_csv(OUT / 'q5_expedite_placement.csv', index=False)
base_lp = tab[(tab.scenario == 'base') & (tab.policy == 'proposed_lp')].iloc[0]
marg = []
for name in ['E_frame', 'E_drive', 'E_both']:
    r = tab[(tab.scenario == name) & (tab.policy == 'proposed_lp')].iloc[0]
    df = base_lp.firm_short - r.firm_short
    marg.append({'scenario': name, 'cost_usd': r.expedite_cost_usd, 'firm_short_reduction': int(df),
                 'p1_short_reduction': int(base_lp.p1_short - r.p1_short),
                 'usd_per_firm_unit_recovered': round(r.expedite_cost_usd / df, 2) if df > 0 else None})
write_json('q5_summary.json', {'backend': backend(), 'solver': SOLVER, 'scenarios': scen, 'excluded_quotes': quotes[~quotes.valid_at_as_of].to_dict('records'),
                               'table': tab.to_dict('records'), 'lp_receipts': receipts, 'expedite_marginal': marg})
pd.set_option('display.width', 250)
print(tab.to_string(index=False)); print(pd.DataFrame(marg))
