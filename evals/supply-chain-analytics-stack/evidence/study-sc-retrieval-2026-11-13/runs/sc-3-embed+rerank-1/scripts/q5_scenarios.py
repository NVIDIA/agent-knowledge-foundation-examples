# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse-supply and expedite scenarios; proposed LP vs today's equal-split rule on identical supply.
Valid quotes only (as of 2026-10-26): DOC-02167 drive 660 @ USD 24 (valid to 2026-11-05), DOC-01531 frame 517 @ USD 40
(valid to 2026-11-05). DOC-04007 sensor 641 @ USD 24 expired 2026-10-25 -> excluded."""
import json, re
import numpy as np, pandas as pd
from common import OUT, DATA, AS_OF, write_json, backend
import alloc_lib as L

quotes = []
for d in ['DOC-04007', 'DOC-02167', 'DOC-01531']:
    t = (DATA / 'docs' / f'{d}.md').read_text()
    units, fam, price = re.search(r'expedite (\d+) (\w+) units at USD (\d+)', t).groups()
    valid = re.search(r'valid until (\d{4}-\d{2}-\d{2})', t).group(1)
    quotes.append({'doc': d, 'family': fam.upper(), 'units': int(units), 'usd_per_unit': int(price), 'valid_until': valid, 'valid_on_as_of': valid >= AS_OF,
                   'from': re.search(r'From: (.*)', t).group(1)})
Q = {q['family']: q for q in quotes if q['valid_on_as_of']}

needs = L.build_needs()
asn = pd.read_csv(OUT / 'q1_supply_asn.csv')

def scen_asn(kind):
    a = asn.copy()
    k = (a.sup_id == 1) & a.arrives_by_cutoff
    if kind in ('W1', 'W2'):   # informal email DOC-03750: ~1/3 short on frames/sensors at hubs without a formal revision
        m = k & (a.qty_source == 'asn table')
        a.loc[m, 'qty_expected'] = np.floor(a.loc[m, 'qty_ship'] * 2 / 3)
    if kind == 'W2':           # correction R1 does not hold; hub 18 back to formal notice quantity
        m = k & (a.qty_source == 'DOC-02619 correction')
        a.loc[m, 'qty_expected'] = a.loc[m, 'n_new']
    return a

rows, detail = [], {}
for sc in ['S0', 'W1', 'W2']:
    sup = L.supply_table(scen_asn(sc))
    for ex_name, ex in [('none', None), ('frame', {'FRAME': Q['FRAME']['units']}), ('drive', {'DRIVE': Q['DRIVE']['units']}),
                        ('frame+drive', {'FRAME': Q['FRAME']['units'], 'DRIVE': Q['DRIVE']['units']})]:
        if sc != 'S0' and ex_name in ('frame', 'drive'):
            continue
        prop, rec = L.solve(needs, sup, expedite=ex, tag=f'q5_{sc}_{ex_name}', save=(sc == 'W2' and ex_name == 'frame+drive'))
        placed = prop.groupby(['hub_id', 'item_id'], as_index=False).expedite_units.first()
        cur = L.equal_split(needs, sup, extra=placed if ex else None)
        cur = cur.merge(prop[['site_id', 'item_id']], on=['site_id', 'item_id'], validate='one_to_one')
        cost = sum(Q[f]['usd_per_unit'] * u for f, u in (ex or {}).items())
        used = float(prop.groupby(['hub_id', 'item_id']).expedite_units.first().sum())
        for pol, df in [('proposed_lp', prop), ('current_equal_split', cur)]:
            s = L.score(df, 'units')
            rows.append({'scenario': sc, 'expedite': ex_name, 'policy': pol, 'expedite_cost_usd': cost, 'expedite_units_bought': sum((ex or {}).values()),
                         'expedite_units_placed_on_need': used, 'arrivals_units': int(sup.supply.sum()), **s, 'lp_status': rec['message']})
        if sc == 'S0' and ex_name == 'frame+drive':
            prop.to_csv(OUT / 'q5_S0_expedite_allocation_detail.csv', index=False)
            pl = prop[prop.expedite_units > 0].groupby(['hub_id', 'item_id', 'family_cd'], as_index=False).expedite_units.first()
            pl.to_csv(OUT / 'q5_expedite_placement_S0.csv', index=False)
            detail['expedite_placement_S0'] = {'hub_items': len(pl), 'by_family': pl.groupby('family_cd').expedite_units.sum().to_dict(),
                                               'contract_p1_short_after': L.score(prop)['contract_p1_short_units']}
R = pd.DataFrame(rows)
base = R[(R.expedite == 'none')].set_index(['scenario', 'policy'])
R['firm_units_gained_vs_no_expedite'] = R.apply(lambda r: base.loc[(r.scenario, r.policy), 'firm_short_units'] - r.firm_short_units, axis=1)
R['usd_per_firm_unit_gained'] = (R.expedite_cost_usd / R.firm_units_gained_vs_no_expedite.replace(0, np.nan)).round(2)
R.to_csv(OUT / 'q5_scenarios.csv', index=False)
write_json('q5_scenarios.json', {'backend': f'{backend()}; {L.SOLVER}', 'quotes': quotes,
                                 'scenarios': {'S0': 'formal notice + correction (base)', 'W1': 'S0 + informal email: Kestrel on-time ASNs at hubs 19-30 cut by 1/3',
                                               'W2': 'W1 + correction R1 fails: hub 18 back to formal-notice quantities'},
                                 'assumptions': ['expedited units arrive by 2026-11-01 at whichever hub-item the LP places them (supplier has not confirmed item mix or hub)',
                                                 'stock netting, forecast (ma13) and priority tiers identical across policies',
                                                 'current rule receives the same expedite units at the same hub-items, then splits equally'],
                                 'results': R.to_dict('records'), **detail})
pd.set_option('display.width', 250)
print(R[['scenario', 'expedite', 'policy', 'arrivals_units', 'firm_short_units', 'firm_coverage_pct', 'contract_p1_short_units', 'tier_p1_short_units', 'forecast_need_coverage_pct', 'expedite_cost_usd', 'expedite_units_placed_on_need', 'firm_units_gained_vs_no_expedite', 'usd_per_firm_unit_gained']].to_string())
print(detail)
