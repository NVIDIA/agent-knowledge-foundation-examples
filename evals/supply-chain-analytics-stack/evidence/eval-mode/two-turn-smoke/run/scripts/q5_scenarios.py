# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite? Every case is solved fresh and evaluated for BOTH the
proposed LP policy and the current rule (REL v3 shares scaled to arriving units) under identical supply,
stock, firm orders and forecast. Only quotes valid on 2026-10-26 are used."""
import json

import pandas as pd

from alloc_model import TIERS, build_needs, evaluate, solve
from common import AS_OF, OUT, arriving_by_hub_item, backend, current_rule_alloc, load, write_csv, write_json

item = load('dim_item')
fc = pd.read_csv(OUT / 'q4_forecast_week_2026-11-02.csv')
needs = build_needs(fc)
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
valid = quotes[quotes.valid_until >= AS_OF]
rejected = quotes[quotes.valid_until < AS_OF]
fam_items = item.groupby('family_cd').item_id.apply(list).to_dict()
EXP = {r.family: {'units': int(r.units), 'usd_per_unit': float(r.usd_per_unit), 'doc': r.doc,
                  'items': fam_items[r.family]} for r in valid.itertuples()}
K_ITEMS = set(fam_items['FRAME'] + fam_items['SENSOR'])

SUPPLY = {
    'original_pre_cut (reference only)': 'original',
    'S0_base_R1': 'base',
    'S1_R1_recovery_fails': 'worse_r1_fails',
    'S2_R1_fails_plus_25pct_cut (hypothetical)': 'worse_further_cut',
}
CASES = [(s, None, False) for s in SUPPLY] + [(s, f, False) for s in list(SUPPLY)[1:] for f in EXP] + \
        [(s, None, True) for s in list(SUPPLY)[1:]] + [('S0_base_R1', f, True) for f in EXP]

rows, details = [], {}
for sname, fam, xhub in CASES:
    arr = arriving_by_hub_item(SUPPLY[sname])
    exp = EXP.get(fam)
    case = sname + (f' + expedite {fam} ({exp["doc"]})' if fam else '') + (' + cross-hub redirect' if xhub else '')
    alloc, held, info = solve(arr, needs, expedite=exp, cross_hub=xhub)
    if xhub and sname == 'S0_base_R1' and not fam:
        mv = pd.DataFrame(info['cross_hub_moves']).merge(item[['item_id', 'family_cd']], on='item_id')
        write_csv(mv.rename(columns={'hub_id': 'to_hub'}), 'q5_crosshub_moves_S0.csv', 'cuOpt')
        alloc[alloc.units > 0][['site_id', 'item_id', 'units']].to_csv(OUT / 'q5_allocation_S0_crosshub.csv',
                                                                         index=False)
        write_json(OUT / 'q5_allocation_S0_crosshub.meta.json', {
            'file': 'outputs/q5_allocation_S0_crosshub.csv', 'backend': info['backend'], 'data_backend': backend(),
            'status': 'CONDITIONAL_VARIANT (inter-hub lanes unconfirmed)', 'solver_status': info['status'],
            'cross_hub_units': info['cross_hub_units']})
    if alloc is None:
        rows.append({'case': case, 'policy': 'proposed_LP', 'status': info['status']})
        continue
    arr_eff = arr.copy()
    if fam:
        e = pd.DataFrame(info['expedite'])
        arr_eff = arr_eff.merge(e, on=['hub_id', 'item_id'], how='outer').fillna(0)
        arr_eff['arriving'] = arr_eff.arriving + arr_eff.expedite_units
    cur, cur_held = current_rule_alloc(arr_eff[['hub_id', 'item_id', 'arriving']])
    pols = [('proposed_LP' + ('_crosshub' if xhub else ''), alloc, float(held.units_unallocated.sum()))]
    if not xhub:
        pols.append(('current_rule', cur, float(cur_held.units_unallocated.sum()) if len(cur_held) else 0.0))
    for pol, a, h in pols:
        r, t = evaluate(a, needs, pol)
        tk = t[t.item_id.isin(K_ITEMS)]
        r.update({'case': case, 'supply_scenario': sname, 'expedite_family': fam or '', 'cross_hub': xhub,
                  'cross_hub_units': info['cross_hub_units'] if pol.startswith('proposed') else 0,
                  'expedite_cost_usd': exp['units'] * exp['usd_per_unit'] if fam else 0,
                  'arriving_units': int(arr_eff.arriving.sum()),
                  'kestrel_items_arriving': int(arr_eff[arr_eff.item_id.isin(K_ITEMS)].arriving.sum()),
                  'kestrel_week1_need': round(float(tk.N3.sum()), 1),
                  'kestrel_week1_served': round(float(tk.S3.sum()), 1),
                  'kestrel_week1_fill_pct': round(100 * float(tk.S3.sum() / tk.N3.sum()), 2),
                  'kestrel_4wk_served': round(float(tk[['S3', 'S4', 'S5']].sum().sum()), 1),
                  'units_unallocated_at_hub': round(h, 1), 'status': info['status'],
                  'max_constraint_violation': info['max_constraint_violation']})
        rows.append(r)
    details[case] = {'solver': {k: v for k, v in info.items() if k not in ('expedite', 'cross_hub_moves')},
                     'expedite_split': info['expedite']}

res = pd.DataFrame(rows)
# Incremental value of expedite vs the same supply scenario without it (same policy)
base_cols = ['T1_priority_firm_served', 'T2_other_firm_served', 'T3_week_1102_served', 'T4_week2_served',
             'T5_weeks3_4_served']
res['incr_firm_units_vs_no_expedite'] = None
res['incr_week1_units_vs_no_expedite'] = None
res['incr_4wk_units_vs_no_expedite'] = None
res['usd_per_incr_week1_unit'] = None
for i, r in res[res.expedite_family != ''].iterrows():
    b = res[(res.supply_scenario == r.supply_scenario) & (res.expedite_family == '') & (res.policy == r.policy)
            & (res.cross_hub == r.cross_hub)].iloc[0]
    firm = (r.T1_priority_firm_served + r.T2_other_firm_served) - (b.T1_priority_firm_served + b.T2_other_firm_served)
    w1 = r.T3_week_1102_served - b.T3_week_1102_served
    w4 = sum(r[c] for c in base_cols[2:]) - sum(b[c] for c in base_cols[2:])
    res.loc[i, ['incr_firm_units_vs_no_expedite', 'incr_week1_units_vs_no_expedite', 'incr_4wk_units_vs_no_expedite']] = \
        [round(firm, 1), round(w1, 1), round(w4, 1)]
    res.loc[i, 'usd_per_incr_week1_unit'] = round(r.expedite_cost_usd / w1, 2) if w1 > 0 else None
write_csv(res, 'q5_scenarios.csv', 'cuOpt')
summary = {'backend': backend('cuOpt'), 'data_backend': backend(),
           'valid_quotes': valid.to_dict(orient='records'), 'rejected_quotes_expired': rejected.to_dict(orient='records'),
           'cases': details,
           'held_fixed': 'usable stock 2026-10-26, firm orders, MA4 forecast for week 2026-11-02, tier rules, '
                         'no cross-hub transfers; only arriving supply (and expedite) changes between cases',
           'table': res.to_dict(orient='records')}
write_json(OUT / 'q5_summary.json', summary)
show = ['case', 'policy', 'cross_hub_units', 'T1_priority_firm_served', 'T2_other_firm_served', 'T3_week_1102_fill_pct',
        'kestrel_week1_fill_pct', 'kestrel_4wk_served', 'units_beyond_4wk_cover', 'units_unallocated_at_hub',
        'expedite_cost_usd', 'incr_week1_units_vs_no_expedite', 'incr_4wk_units_vs_no_expedite', 'usd_per_incr_week1_unit']
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
print(res[show].to_string())
print(json.dumps({k: v['expedite_split'] for k, v in details.items() if v['expedite_split']}, indent=0)[:3000])
