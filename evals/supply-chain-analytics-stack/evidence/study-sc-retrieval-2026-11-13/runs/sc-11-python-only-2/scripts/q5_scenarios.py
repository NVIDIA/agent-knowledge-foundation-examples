# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: stress (worse supply) and expedite scenarios; proposed LP vs current rule on identical supply assumptions.
Only quotes valid on the as-of date are used (DOC-03113 frames, DOC-04612 drives); DOC-01695 sensors expired 2026-10-25."""
import pandas as pd

from alloc_lp import current_rule, evaluate, load_inputs, proposed
from common import DISRUPTED_SUP, OUT, backend, write_json

BACKEND = backend('highs')
d, base_fc_sites, items = load_inputs()
asn = pd.read_csv(OUT / 'q1_asn_effective.csv')
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
valid = quotes[quotes.valid_as_of]
expedite = [{'family_cd': r.family_cd, 'units': int(r.units), 'usd_per_unit': float(r.usd_per_unit), 'doc_id': r.doc_id} for r in valid.itertuples()]
price = {e['family_cd']: e['usd_per_unit'] for e in expedite}

kes = asn.sup_id == DISRUPTED_SUP
NOTICE_RATIO = 0.6  # observed mean cut ratio of DOC-07593


def supply_for(scn):
    a = asn.copy()
    if scn in ('worse', 'severe'):
        # Worse: the cut spreads to every Kestrel ASN (hubs 19-30 at the notice's 60%, HUB-CE-18 back to notice level)
        # and Kestrel ASNs due 2026-11-01 slip past the window (email DOC-06360 signals broader shortfall; not binding).
        a.loc[kes, 'qty_effective'] = (a.loc[kes, 'qty_ship'] * NOTICE_RATIO).round().astype(int)
        a.loc[kes & (a.eta_dt == '2026-11-01'), 'arrives_by_need_by'] = False
    if scn == 'severe':
        a.loc[kes, 'qty_effective'] = (a.loc[kes, 'qty_ship'] * 0.3).round().astype(int)
    s = a[a.arrives_by_need_by].groupby(['hub_id', 'item_id'], as_index=False).qty_effective.sum()
    return s.rename(columns={'qty_effective': 'qty'})


rows, diags, exp_detail = [], [], []
for scn in ('base', 'worse', 'severe'):
    sup = supply_for(scn)
    for with_exp in (False, True):
        tag = f'q5_{scn}' + ('_expedite' if with_exp else '')
        a, diag, exp_used = proposed(d, base_fc_sites, sup, expedite if with_exp else None, tag=tag)
        assert diag['status'] == 0 and diag['supply_violation_max'] <= 0, diag
        diags.append(diag)
        sup_cur = sup.copy()
        cost = 0.0
        if with_exp and len(exp_used):
            # identical assumption for the current rule: same expedited units land at the same hub-items
            add = exp_used.groupby(['hub_id', 'item_id'], as_index=False).units.sum().rename(columns={'units': 'qty'})
            sup_cur = pd.concat([sup_cur, add]).groupby(['hub_id', 'item_id'], as_index=False).qty.sum()
            cost = float((exp_used.units * exp_used.family_cd.map(price)).sum())
            exp_detail.append(exp_used.assign(scenario=scn))
        cur = current_rule(sup_cur, base_fc_sites)
        label = f'{scn}' + (' + expedite' if with_exp else '')
        for name, al in (('current rule', cur), ('proposed LP', a)):
            m, _ = evaluate(d, al, label)
            m.update({'policy': name, 'supply_arriving': int(sup.qty.sum()),
                      'expedite_units': int(exp_used.units.sum()) if with_exp and len(exp_used) else 0, 'expedite_cost_usd': cost})
            rows.append(m)

res = pd.DataFrame(rows)
res.to_csv(OUT / 'q5_scenarios.csv', index=False)
# incremental value of expedite (proposed LP)
inc = []
for scn in ('base', 'worse', 'severe'):
    p0 = res[(res.scenario == scn) & (res.policy == 'proposed LP')].iloc[0]
    p1 = res[(res.scenario == f'{scn} + expedite') & (res.policy == 'proposed LP')].iloc[0]
    gained = int(p1.firm_covered - p0.firm_covered)
    inc.append({'scenario': scn, 'expedite_units': int(p1.expedite_units), 'cost_usd': p1.expedite_cost_usd,
                'firm_units_gained': gained, 'usd_per_firm_unit_gained': round(p1.expedite_cost_usd / gained, 2) if gained else None})
if exp_detail:
    ed = pd.concat(exp_detail)
    ed.to_csv(OUT / 'q5_expedite_placement.csv', index=False)
out = {'backend': BACKEND, 'valid_quotes_used': expedite,
       'excluded_quotes': quotes[~quotes.valid_as_of].to_dict(orient='records'),
       'scenario_definitions': {
           'base': 'formal notice DOC-07593 + correction DOC-07361 applied; ETA <= 2026-11-01',
           'worse': 'all Kestrel ASNs at 60% of original (incl. hubs 19-30 not in notice; HUB-CE-18 correction not honoured) and Kestrel ETA 2026-11-01 ASNs slip out of window',
           'severe': 'as worse but Kestrel arrivals at 30% of original',
           'expedite': 'valid quotes only; units may go to any hub-item of the quoted family with firm need (destination/item mix UNCONFIRMED); bought only to protect firm due units; identical expedited units given to the current rule'},
       'results': rows, 'expedite_increment': inc, 'lp_diagnostics': diags}
write_json('q5_scenarios.json', out)
print(res[['scenario', 'policy', 'supply_arriving', 'firm_short', 'firm_coverage_pct', 'priority_short', 'frame_firm_short', 'sensor_firm_short',
           'advisory_fc_coverage_pct', 'expedite_units', 'expedite_cost_usd']].to_string())
print(pd.DataFrame(inc))
