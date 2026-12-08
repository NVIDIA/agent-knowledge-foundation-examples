# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite? Current rule vs proposed LP on identical inputs.

Scenarios (each changes only Kestrel arrivals by 2026-11-01; stock, firm orders, forecast, priority list fixed):
  base          KCL-2026-118 + correction R1 (DOC-04067, DOC-05188)
  no_R1         correction R1 does not hold: HUB-CE-18 ASNs back to the KCL-2026-118 quantities
  unlisted_cut  Kestrel ASNs arriving by cutoff that the notice does not list are cut at the notice's average rate
  stress        no_R1 + unlisted_cut + a further 25% loss on every Kestrel arrival
Expedite (only quotes valid on 2026-10-26 and delivering before need-by):
  frame  DOC-06981 Cobalt Manufacturing 2: 763 units @ USD 18, valid to 2026-11-05  -> used
  drive  DOC-00658 Ember Manufacturing 4: 600 units @ USD 40, valid to 2026-11-05  -> used
  sensor DOC-07726 Delta Industries 3: 265 units @ USD 40, valid to 2026-10-25     -> EXPIRED, excluded
Quotes do not name hub or item; as a labelled assumption the units are placed (integer LP) on the
site-items of that family with the largest remaining firm shortfall after allocation, priority customers first.
This is an upper bound on benefit until the supplier confirms destinations. Same placement for both policies.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from common import load_base, supply, lp_allocate, current_rule, evaluate, OUT, LP_BACKEND, PD_BACKEND

QUOTES = {'FRAME': {'doc': 'DOC-06981', 'units': 763, 'usd_per_unit': 18.0, 'valid_to': '2026-11-05', 'valid': True},
          'DRIVE': {'doc': 'DOC-00658', 'units': 600, 'usd_per_unit': 40.0, 'valid_to': '2026-11-05', 'valid': True},
          'SENSOR': {'doc': 'DOC-07726', 'units': 265, 'usd_per_unit': 40.0, 'valid_to': '2026-10-25', 'valid': False}}
AS_OF = '2026-10-26'
for q in QUOTES.values():
    assert q['valid'] == (q['valid_to'] >= AS_OF)

si, site, item, hub = load_base()


def expedite(d, fam):
    """MILP: place up to the quoted units on residual firm shortfalls of the family (priority weight 10, other 1)."""
    q = QUOTES[fam]
    r = d[(d.family_cd == fam) & (d.short_firm > 0)].reset_index(drop=True)
    if r.empty:
        return 0, 0, 0.0
    c = -np.where(r.short_prio > 0, 10.0, 1.0)
    res = milp(c, constraints=[LinearConstraint(np.ones((1, len(r))), 0, q['units'])],
               bounds=Bounds(0, r.short_firm.to_numpy()), integrality=np.ones(len(r)))
    assert res.status == 0
    x = np.round(res.x)
    return int(x.sum()), int(x[r.short_prio.to_numpy() > 0].sum()), float(x.sum() * q['usd_per_unit'])


rows = []
for scn in ['base', 'no_R1', 'unlisted_cut', 'stress']:
    sup = supply(scn)
    k = sup[sup.sup_id == 1].supply.sum()
    pols = {'current_rule': current_rule(si, sup)}
    pols['proposed_lp'], info = lp_allocate(si, sup, tag=f'q5_{scn}')
    for pol, alloc in pols.items():
        d, m = evaluate(si, alloc, sup)
        fr = d[d.family_cd.isin(['FRAME', 'SENSOR'])]
        base_row = {'scenario': scn, 'policy': pol, 'expedite': 'none', 'kestrel_units_arriving': int(k), **m,
                    'frame_sensor_firm_short': int(fr.short_firm.sum()),
                    'frame_sensor_fcst_cover': round(float(fr.cov_fcst.sum() / np.ceil(fr.fcst_used).sum()), 4),
                    'expedite_units_used': 0, 'expedite_firm_units_covered': 0, 'expedite_cost_usd': 0.0}
        rows.append(base_row)
        for fams in (['FRAME'], ['DRIVE'], ['FRAME', 'DRIVE']):
            used = cov_p = fs_used = 0; cost = 0.0
            for f in fams:
                u, p, c_ = expedite(d, f); used += u; cov_p += p; cost += c_
                fs_used += u if f in ('FRAME', 'SENSOR') else 0
            rows.append({**base_row, 'expedite': '+'.join(fams), 'expedite_units_used': used,
                         'expedite_firm_units_covered': used, 'expedite_prio_units_covered': cov_p, 'expedite_cost_usd': cost,
                         'firm_short_units': m['firm_short_units'] - used, 'firm_covered_units': m['firm_covered_units'] + used,
                         'firm_fill_rate': (m['firm_covered_units'] + used) / m['firm_due_units'],
                         'frame_sensor_firm_short': base_row['frame_sensor_firm_short'] - fs_used})
tab = pd.DataFrame(rows)
tab['cost_per_firm_unit_usd'] = (tab.expedite_cost_usd / tab.expedite_firm_units_covered.replace(0, np.nan)).round(2)
tab.to_csv(OUT / 'q5_scenarios.csv', index=False)
res = {'backend': f'{LP_BACKEND}; SciPy milp HiGHS for expedite placement (CPU control for cuOpt MILP); {PD_BACKEND}',
       'quotes': QUOTES, 'scenarios': tab.to_dict('records'),
       'fixed_inputs': 'usable stock (q1), firm due orders (q1), Ridge forecast (q4), priority customers 1151/3683/4866, current plan 2 shares'}
json.dump(res, open(OUT / 'q5_scenarios.json', 'w'), indent=1, default=float)
pd.set_option('display.width', 250)
print(tab[['scenario', 'policy', 'expedite', 'kestrel_units_arriving', 'firm_short_units', 'firm_fill_rate', 'prio_short_units',
           'frame_sensor_firm_short', 'frame_sensor_fcst_cover', 'fcst_covered_units', 'expedite_units_used', 'expedite_cost_usd', 'cost_per_firm_unit_usd']])
