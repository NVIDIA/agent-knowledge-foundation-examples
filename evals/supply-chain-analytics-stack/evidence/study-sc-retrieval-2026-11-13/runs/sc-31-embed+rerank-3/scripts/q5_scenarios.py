# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse-supply and expedite scenarios; proposal vs current rule on identical assumptions.
Valid quotes only (as of 2026-10-26): DOC-02556 (frame, valid to 2026-11-05), DOC-05578 (drive, valid to 2026-11-05).
DOC-00109 (sensor) expired 2026-10-25 -> excluded."""
import json
import numpy as np
import pandas as pd
from common import OUT, AS_OF, write_json, write_csv
from alloc_core import load_needs, supply_from_asn, allocate, evaluate, current_rule

QUOTES = [{'doc': 'DOC-02556', 'supplier': 'Cobalt Supply 2', 'family_cd': 'FRAME', 'units': 344, 'usd_per_unit': 18, 'valid_until': '2026-11-05'},
          {'doc': 'DOC-05578', 'supplier': 'Ember Supply 4', 'family_cd': 'DRIVE', 'units': 749, 'usd_per_unit': 31, 'valid_until': '2026-11-05'},
          {'doc': 'DOC-00109', 'supplier': 'Delta Industries 3', 'family_cd': 'SENSOR', 'units': 548, 'usd_per_unit': 18, 'valid_until': '2026-10-25'}]
for q in QUOTES: q['valid_as_of'] = q['valid_until'] >= AS_OF
valid = [q for q in QUOTES if q['valid_as_of']]

SCEN = {'S0_base': dict(scale_unconfirmed=1.0, use_r1=True, exp=False),
        'S1_worse_unconfirmed_hubs_cut40': dict(scale_unconfirmed=0.6, use_r1=True, exp=False),
        'S2_severe_plus_R1_recovery_fails': dict(scale_unconfirmed=0.6, use_r1=False, exp=False),
        'E0_base_plus_valid_expedites': dict(scale_unconfirmed=1.0, use_r1=True, exp=True),
        'E1_worse_plus_valid_expedites': dict(scale_unconfirmed=0.6, use_r1=True, exp=True)}
needs = load_needs()
rows, exp_detail = [], []
for name, s in SCEN.items():
    sup = supply_from_asn(s['scale_unconfirmed'], s['use_r1'])
    n, d = allocate(needs, sup, expedite=valid if s['exp'] else None, tag=name, save_arrays=(name == 'E0_base_plus_valid_expedites'))
    cur = current_rule(needs, sup)
    exdf = d.pop('expedite_df')
    cost = 0.0
    if s['exp'] and len(exdf):
        ex = exdf
        ex = ex.merge(pd.DataFrame(valid)[['doc', 'usd_per_unit']], on='doc')
        cost = float((ex.e * ex.usd_per_unit).sum())
        for r in ex.itertuples():
            exp_detail.append({'scenario': name, 'doc': r.doc, 'hub_id': r.hub_id, 'item_id': r.item_id, 'family_cd': r.family_cd, 'units': r.e})
        # current rule gets the same expedite units at the same hub-items, filled to its remaining firm shortfall (priority first)
        c2 = cur.merge(ex.groupby(['hub_id', 'item_id']).e.sum().reset_index(), on=['hub_id', 'item_id'], how='left').fillna({'e': 0})
        c2['gap_p'] = np.maximum(0, c2.priority_due - c2.usable_stock - c2.cur_units)
        c2['gap_f'] = np.maximum(0, c2.firm_due - c2.usable_stock - c2.cur_units) - c2.gap_p
        c2 = c2.sort_values(['hub_id', 'item_id', 'gap_p', 'gap_f'], ascending=[True, True, False, False])
        give = np.zeros(len(c2)); rem = {}
        for i, r in enumerate(c2.itertuples()):
            k = (r.hub_id, r.item_id); left = rem.setdefault(k, r.e)
            g = min(left, r.gap_p + r.gap_f); give[i] = g; rem[k] = left - g
        c2['cur_units'] = c2.cur_units + give
        cur = c2
    mp, mc = evaluate(n, 'units'), evaluate(cur, 'cur_units')
    for pol, m in [('proposed', mp), ('current_rule', mc)]:
        rows.append({'scenario': name, 'policy': pol, 'arriving_units': d['arriving_units'], 'expedite_units': d['expedite_units_used'], 'expedite_usd': cost, **m})
R = pd.DataFrame(rows)
write_csv('q5_scenarios.csv', R)
if exp_detail: write_csv('q5_expedite_placement.csv', pd.DataFrame(exp_detail))
base_p = R[(R.scenario == 'S0_base') & (R.policy == 'proposed')].iloc[0]
e0 = R[(R.scenario == 'E0_base_plus_valid_expedites') & (R.policy == 'proposed')].iloc[0]
gain = int(base_p.firm_short_units - e0.firm_short_units)
write_json('q5_scenarios.json', {'quotes': QUOTES, 'valid_quotes_used': [q['doc'] for q in valid],
           'scenario_definitions': SCEN, 'results': R.to_dict('records'),
           'expedite_base_firm_short_reduction_units': gain, 'expedite_base_usd': float(e0.expedite_usd),
           'usd_per_firm_unit_recovered': (float(e0.expedite_usd) / gain) if gain else None,
           'note': 'Expedite placement is an upper bound: quotes name a family only, not items or destination hubs; LP may place units on any hub-item with firm need in that family.'})
print(R[['scenario', 'policy', 'arriving_units', 'expedite_units', 'expedite_usd', 'firm_short_units', 'firm_coverage_pct', 'priority_short_units', 'forecast_fill_pct', 'firm_short_sites']].to_string())
