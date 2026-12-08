# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite? Proposed LP vs today's rule on identical supply/needs per scenario.

S0 base     : revised arrivals (DOC-07593 + DOC-07361), eta <= 2026-11-01.
S1 worse    : Kestrel lines at 50% of ASN at all 30 hubs (cut deepens and spreads; HUB-CE-18 recovery not realised)
              and every ASN with eta 2026-11-01 slips past the window. Hypothetical stress, not a supplier statement.
S2 expedite : S0 + valid quotes only: FRAME 465 @ USD 18 (DOC-03113), DRIVE 360 @ USD 18 (DOC-04612).
              Sensor quote DOC-01695 expired 2026-10-25 -> excluded.
S3 worse+exp: S1 + the same valid quotes.
Today's rule = REL plan v3 site shares scaled pro-rata to each hub-item's arriving quantity. The rule has no way to
place expedite units; for S2/S3 they are spread pro-rata over the family's planned lines (labelled assumption)."""
import numpy as np
import pandas as pd

from alloc_lp import evaluate, round_alloc, solve
from common import ARRIVE_BY, OUT, sql, write_csv, write_json

items = sql('select item_id, family_cd from dim_item')
needs = pd.read_csv(OUT / 'q4_needs.csv')
sup = pd.read_csv(OUT / 'q1_expected_supply.csv')
plan = pd.read_csv(OUT / 'q2_current_plan_rule_on_revised.csv')
caps = pd.read_csv(OUT / 'q4_tier4_caps.csv')
QUOTES = {'FRAME': (465, 18.0, 'DOC-03113'), 'DRIVE': (360, 18.0, 'DOC-04612')}


def supply_for(worse):
    s = sup.copy()
    if worse:
        s.loc[s.sup_id == 1, 'qty_rev'] = np.floor(s.loc[s.sup_id == 1, 'qty_ship'] * 0.5).astype(int)
        s['arrives_in_window'] = s.eta_dt < ARRIVE_BY
    s = s[s.arrives_in_window]
    return s.groupby(['hub_id', 'item_id', 'family_cd'], as_index=False).qty_rev.sum().rename(columns={'qty_rev': 'S'})


def largest_remainder(exact, groups, totals):
    base = np.floor(exact + 1e-9)
    frac = exact - base
    short = (totals - base.groupby(groups).transform('sum')).round()
    rank = frac.groupby(groups).rank(method='first', ascending=False)
    return (base + (rank <= short)).astype(int)


def current_rule(supply, expedite):
    p = plan.merge(supply[['hub_id', 'item_id', 'S']], on=['hub_id', 'item_id'], how='inner')
    tot = p.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    hi = p.hub_id * 100000 + p.item_id
    p['units'] = largest_remainder(p.qty_alloc * p.S / tot, hi, p.S)
    if expedite:
        for f, (q, _, _) in QUOTES.items():
            m = p.family_cd == f
            share = q * p.loc[m, 'qty_alloc'] / p.loc[m, 'qty_alloc'].sum()
            p.loc[m, 'units'] += largest_remainder(share, pd.Series(0, index=share.index), pd.Series(q, index=share.index))
    return p[['site_id', 'item_id', 'units']]


# the plan cap (tier 4) must follow each scenario's supply: today's split scaled to scenario arrivals
def caps_for(supply):
    c = caps.merge(supply[['hub_id', 'item_id', 'S']], on=['hub_id', 'item_id'])
    p = plan[['site_id', 'item_id', 'qty_alloc']]
    c = c.merge(p, on=['site_id', 'item_id'], how='left')
    tot = c.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    c['cap4'] = np.where(c.qty_alloc.notna(), np.ceil(c.qty_alloc * c.S / tot), c.cap4)
    return c[['site_id', 'hub_id', 'item_id', 'cap4']]


results, allocs = [], {}
for name, worse, exp in [('S0_base', False, False), ('S1_worse', True, False), ('S2_base_expedite', False, True), ('S3_worse_expedite', True, True)]:
    supply = supply_for(worse)
    expedite = {f: q for f, (q, _, _) in QUOTES.items()} if exp else None
    rows, info = solve(supply, needs, caps_for(supply), items, expedite=expedite)
    if rows is None:
        results.append({'scenario': name, 'policy': 'proposed_lp', 'lp_status': info}); continue
    rows = round_alloc(rows)
    agg = rows.groupby(['site_id', 'item_id'], as_index=False).units.sum()
    allocs[name] = rows
    ev = evaluate(agg, needs)
    exp_units = int(rows.units_exp.sum())
    exp_cost = sum(QUOTES[f][1] * rows[rows.family_cd == f].units_exp.sum() for f in QUOTES) if exp else 0.0
    results.append({'scenario': name, 'policy': 'proposed_lp', 'arriving_units': float(supply.S.sum()), 'lp_status': info['message'],
                    'lp_max_violation': info.get('max_constraint_violation'), 'expedite_units_used': exp_units,
                    'expedite_cost_usd': float(exp_cost),
                    'hub_items_over_supply': int((rows.groupby('hi').units.sum() > rows.groupby('hi').S.first() + rows.groupby('hi').units_exp_hi.first()).sum()),
                    **ev})
    cr = current_rule(supply, exp)
    evc = evaluate(cr, needs)
    exp_cost_c = sum(q * c for q, c, _ in QUOTES.values()) if exp else 0.0
    results.append({'scenario': name, 'policy': 'current_rule', 'arriving_units': float(supply.S.sum()),
                    'expedite_units_used': int(sum(q for q, _, _ in QUOTES.values())) if exp else 0, 'expedite_cost_usd': exp_cost_c, **evc})

res = pd.DataFrame(results)
write_csv('q5_scenarios.csv', res)
# expedite value: gain in firm due covered vs the same policy without expedite
gain = {}
for pol in ('proposed_lp', 'current_rule'):
    for a, b in (('S2_base_expedite', 'S0_base'), ('S3_worse_expedite', 'S1_worse')):
        ra = res[(res.scenario == a) & (res.policy == pol)].iloc[0]; rb = res[(res.scenario == b) & (res.policy == pol)].iloc[0]
        g = ra.firm_due_covered - rb.firm_due_covered
        gain[f'{pol}:{a}'] = {'firm_due_units_gained': float(g), 'priority_units_gained': float(ra.priority_due_covered - rb.priority_due_covered),
                              'forecast_units_gained': float(ra.forecast_net_need_covered - rb.forecast_net_need_covered),
                              'cost_usd': float(ra.expedite_cost_usd), 'usd_per_firm_unit': float(ra.expedite_cost_usd / g) if g > 0 else None}
# where the expedite units went (proposed, S2)
r2 = allocs['S2_base_expedite']
exp_place = r2[r2.units_exp_hi > 0].groupby(['hub_id', 'item_id', 'family_cd'], as_index=False).agg(
    S=('S', 'first'), firm_net_need=('need1', 'sum'), firm_net_need_other=('need2', 'sum'), forecast_net_need=('need3', 'sum'),
    units_exp=('units_exp', 'sum'), sites_receiving=('units', lambda u: int((u > 0).sum())))
write_csv('q5_expedite_placement_S2.csv', exp_place)
write_json('q5_summary.json', {'scenarios': res.to_dict('records'), 'expedite_gain': gain,
                               'quotes_used': {f: {'units': q, 'usd_per_unit': c, 'doc': d} for f, (q, c, d) in QUOTES.items()},
                               'quotes_excluded': [{'doc': 'DOC-01695', 'family': 'SENSOR', 'reason': 'valid until 2026-10-25, before as-of 2026-10-26'}],
                               'expedite_placement_S2_by_hub_family': exp_place.groupby(['hub_id', 'family_cd']).units_exp.sum().reset_index().to_dict('records')})
pd.set_option('display.width', 250)
print(res[['scenario', 'policy', 'arriving_units', 'firm_due_covered', 'firm_due_coverage', 'priority_due_covered', 'firm_short_sites',
           'forecast_net_need_covered', 'allocated_units', 'expedite_units_used', 'expedite_cost_usd']])
print(gain)
