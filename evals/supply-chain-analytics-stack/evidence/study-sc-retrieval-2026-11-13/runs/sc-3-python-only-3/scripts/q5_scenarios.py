# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite? Proposed policy vs current rules on identical assumptions.

Fixed in every case: usable stock (SOP-114), firm due orders and priority set (Q1), model forecast and needs (Q4),
release plan v3 shares (current rules), receipt cutoff 2026-11-01. Changed per scenario: arriving quantities / expedite.
  base        : ASN revised by KCL-2026-118 and R1 (Q1)
  worse       : R1 partial recovery at HUB-CE-18 does not materialise (back to KCL-2026-118 quantities) AND the
                ~40% cut also hits the 12 Kestrel hubs not named in the notice (ASN x 0.6, rounded) -- assumption
                motivated by the informal email DOC-03750 ('short ... on frames and sensors')
  severe      : no Kestrel units arrive by the cutoff (stress bound)
  +expedite   : valid quotes only (as of 2026-10-26): FRAME 517 @ USD 40 (DOC-01531), DRIVE 660 @ USD 24 (DOC-02167).
                SENSOR 641 @ USD 24 (DOC-04007) expired 2026-10-25 -> excluded. Quotes name no hub/item; the LP places
                units on the hub-items of that family where they cover the most priority/firm need (assumption to confirm).
"""
import numpy as np
import pandas as pd

from alloc_engine import LP_BACKEND, allocate_current, allocate_proposed, evaluate, lp_check
from common import OUT, backend, read, write_json

BK = {'dataframe': backend('cuDF'), 'lp': LP_BACKEND}
need = read('q4_needs.parquet')
plan = read('q2_plan_realized.parquet')
asn = read('q1_asn_revised.parquet')
QUOTES = {'FRAME': {'units': 517, 'usd_per_unit': 40, 'doc': 'DOC-01531', 'valid_until': '2026-11-05', 'supplier': 'Cobalt Supply 2'},
          'DRIVE': {'units': 660, 'usd_per_unit': 24, 'doc': 'DOC-02167', 'valid_until': '2026-11-05', 'supplier': 'Ember Manufacturing 4'}}
EXPIRED = {'SENSOR': {'units': 641, 'usd_per_unit': 24, 'doc': 'DOC-04007', 'valid_until': '2026-10-25', 'supplier': 'Delta Industries 3'}}


def supply_for(case):
    a = asn[asn.arrives_by_cutoff].copy()
    q = a.qty_expected.copy()
    if case in ('worse', 'severe'):
        r1 = a.qty_source.str.startswith('KCL-2026-118-R1')
        q[r1] = a.loc[r1, 'n_new']
        unrev = a.kestrel & (a.qty_source == 'ASN (unrevised)')
        q[unrev] = np.round(a.loc[unrev, 'qty_ship'] * 0.6)
    if case == 'severe':
        q[a.kestrel] = 0
    a['S'] = q.astype(int)
    return a.groupby(['hub_id', 'item_id'], as_index=False).S.sum()


rows, lp_infos, placements = [], {}, []
for case in ['base', 'worse', 'severe']:
    sup = supply_for(case)
    for exp in [False, True]:
        name = case + ('+expedite' if exp else '')
        s = sup.copy()
        if exp:
            info, tier_tot, e = lp_check(need, sup, expedite={f: v['units'] for f, v in QUOTES.items()},
                                         save_prefix=OUT / f"q5_lp_arrays_{name.replace('+', '_')}.npz")
            s = s.merge(e[['hub_id', 'item_id', 'e']], on=['hub_id', 'item_id'], how='outer').fillna({'S': 0, 'e': 0})
            s['S'] = (s.S + s.e).astype(int)
            placements.append(e.assign(scenario=name))
        else:
            info, tier_tot, _ = lp_check(need, sup)
        prop = allocate_proposed(need, s[['hub_id', 'item_id', 'S']], plan[['site_id', 'item_id', 'qty_alloc']])
        g = prop.groupby(['hub_id', 'item_id'])[['a1', 'a2', 'a3']].sum().reset_index().merge(tier_tot, on=['hub_id', 'item_id'], how='outer').fillna(0)
        info['tier_total_max_abs_diff_vs_greedy'] = float(max((g.a1 - g[1]).abs().max(), (g.a2 - g[2]).abs().max(), (g.a3 - g[3]).abs().max()))
        lp_infos[name] = info
        cur = allocate_current(plan, s[['hub_id', 'item_id', 'S']])
        rp, _ = evaluate(need, prop); rc, _ = evaluate(need, cur)
        arriving = int(s.S.sum())
        cost = sum(v['units'] * v['usd_per_unit'] for v in QUOTES.values()) if exp else 0
        for pol, r, alloc_units in [('proposed', rp, int(prop.units.sum())), ('current_rules', rc, int(cur.units.sum()))]:
            rows.append({'scenario': name, 'policy': pol, 'arriving_units': arriving, 'held_or_unplaced': arriving - alloc_units,
                         'expedite_cost_usd': cost, **r})
        if case == 'base' and not exp:
            prop.to_parquet(OUT / 'q5_check_base_alloc.parquet', index=False)
        if name == 'base+expedite':
            prop.to_parquet(OUT / 'q5_alloc_base_expedite.parquet', index=False)

res = pd.DataFrame(rows)
res.to_csv(OUT / 'q5_scenarios.csv', index=False)
pl = pd.concat(placements, ignore_index=True)
pl.to_csv(OUT / 'q5_expedite_placement.csv', index=False)


def delta(a, b, pol='proposed'):
    x = res[(res.scenario == a) & (res.policy == pol)].iloc[0]; y = res[(res.scenario == b) & (res.policy == pol)].iloc[0]
    d = {k: int(y[k] - x[k]) for k in ['firm_covered', 'priority_covered', 'advisory_need_met', 'units_allocated']}
    d['cost_usd'] = int(y.expedite_cost_usd - x.expedite_cost_usd)
    d['usd_per_extra_firm_unit'] = round(d['cost_usd'] / d['firm_covered'], 2) if d['firm_covered'] > 0 else None
    return d


exp_value = {f'{c}->{c}+expedite ({p})': delta(c, c + '+expedite', p) for c in ['base', 'worse', 'severe'] for p in ['proposed', 'current_rules']}
per_family = pl.groupby(['scenario', 'family_cd']).e.sum().reset_index().to_dict('records')
out = {'backend': BK, 'fixed_inputs': ['q1 usable stock', 'q1 firm due + priority', 'q4 forecast/needs', 'plan v3 shares', 'cutoff 2026-11-01'],
       'quotes_valid': QUOTES, 'quotes_excluded': EXPIRED, 'lp': lp_infos,
       'results': res.to_dict('records'), 'expedite_value': exp_value, 'expedite_placed_by_family': per_family,
       'files': ['outputs/q5_scenarios.csv', 'outputs/q5_expedite_placement.csv', 'outputs/q5_lp_arrays_*.npz']}
write_json('q5_scenarios.json', out)
print(res[['scenario', 'policy', 'arriving_units', 'firm_covered', 'firm_coverage', 'priority_short', 'advisory_need_met', 'held_or_unplaced']].to_string())
print(exp_value)
