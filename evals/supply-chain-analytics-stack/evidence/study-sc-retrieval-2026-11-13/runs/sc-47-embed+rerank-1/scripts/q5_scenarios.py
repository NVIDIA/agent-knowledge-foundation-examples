# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: downside supply scenarios and expediting, current rule vs proposed rule on identical inputs.
Only quotes valid on the as-of date (2026-10-26) are used."""
import json

import numpy as np
import pandas as pd

from alloc_lib import K, build_needs, current_rule, scorecard, waterfall
from common import AS_OF, OUT, backend, read, write_json

QUOTES = [  # retrieved in q1_retrieve_docs (rerank top hits for the expedite query)
    {'doc': 'DOC-07509', 'supplier': 'Cobalt Supply 2', 'family_cd': 'FRAME', 'units': 445, 'usd_per_unit': 24, 'valid_until': '2026-11-05'},
    {'doc': 'DOC-05942', 'supplier': 'Ember Manufacturing 4', 'family_cd': 'DRIVE', 'units': 365, 'usd_per_unit': 24, 'valid_until': '2026-11-05'},
    {'doc': 'DOC-01889', 'supplier': 'Delta Industries 3', 'family_cd': 'SENSOR', 'units': 328, 'usd_per_unit': 31, 'valid_until': '2026-10-25'},
]


def supply_for(asn, scen):
    a = asn[asn.arrives_in_window].copy()
    q = a.qty_expected.astype('int64')
    k_unrev = a.kestrel_unrevised
    if scen in ('S1', 'S2'):     # informal email DOC-05746: "short roughly a third" applied to unrevised Kestrel ASNs
        q = np.where(k_unrev, np.floor(a.qty_ship * 2 / 3), q).astype('int64')
    if scen == 'S2':             # partial recovery at HUB-CE-18 (DOC-02853) does not materialise -> notice quantities
        q = np.where(a.qty_correction.notna(), a.qty_notice, q).astype('int64')
    if scen == 'S3':             # stress: every in-window Kestrel ASN at 50% of the original quantity
        q = np.where(a.sup_id == 1, np.floor(a.qty_ship * 0.5), q).astype('int64')
    return a[['hub_id', 'item_id']].assign(supply=q)


def place_expedite(alloc_units, needs, item, quotes):
    """Greedy placement of expedited units onto remaining firm shortfalls in the quoted family:
    contract > master P1 > other firm; within a tier past-due first, then larger shortfall, then site_id."""
    d = needs.merge(alloc_units[K + ['units']], on=K, how='left').fillna({'units': 0}).merge(item[['item_id', 'family_cd']], on='item_id')
    pos = d.usable_ea + d.units
    d['short_contract'] = (d.firm_due_contract - pos).clip(lower=0)
    d['short_p1'] = (d.firm_due_priority - pos).clip(lower=0) - d.short_contract
    d['short_all'] = (d.firm_due - pos).clip(lower=0)
    d['short_other'] = d.short_all - d.short_contract - d.short_p1
    rows = []
    for q in quotes:
        left = q['units']
        cand = d[d.family_cd == q['family_cd']]
        for tier in ['short_contract', 'short_p1', 'short_other']:
            c = cand[cand[tier] > 0].sort_values(['firm_past_due', tier, 'site_id'], ascending=[False, False, True])
            for r in c.itertuples():
                if left <= 0:
                    break
                u = int(min(left, getattr(r, tier)))
                rows.append({'site_id': r.site_id, 'item_id': r.item_id, 'hub_id': r.hub_id, 'units': u, 'tier': tier,
                             'family_cd': q['family_cd'], 'quote': q['doc']})
                left -= u
        q['unplaced_units'] = left
    return pd.DataFrame(rows)


def combine(a, e):
    if e is None or not len(e):
        return a[K + ['units']]
    return pd.concat([a[K + ['units']], e[K + ['units']]]).groupby(K, as_index=False).units.sum()


def main():
    site, item = read('dim_site'), read('dim_item')
    stock = pd.read_parquet(OUT / 'q1_usable_stock.parquet')
    firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
    fcst = pd.read_parquet(OUT / 'q4_forecast.parquet')
    asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
    needs = build_needs(stock, firm, fcst, site)
    pl = read('alloc_line').query('plan_id == 2')[K + ['qty_alloc']]
    valid = [dict(q) for q in QUOTES if q['valid_until'] >= AS_OF]
    rejected = [dict(q, reason=f'expired {q["valid_until"]} before as-of {AS_OF}') for q in QUOTES if q['valid_until'] < AS_OF]
    scen_def = {'S0': 'base: Kestrel notice DOC-06881 + correction DOC-02853; other ASNs as recorded',
                'S1': 'S0 + unrevised Kestrel in-window ASNs (hubs 19-30) cut by one third per informal email DOC-05746',
                'S2': 'S1 + HUB-CE-18 partial recovery fails (correction DOC-02853 reverts to notice DOC-06881 quantities)',
                'S3': 'stress (hypothetical): all in-window Kestrel ASNs at 50% of original ASN quantity'}
    cards, exp_detail = [], {}
    for s in scen_def:
        sup = supply_for(asn, s)
        cur = current_rule(pl, sup, site)
        prop, _ = waterfall(needs, sup)
        cards.append(dict(scorecard(cur, needs, firm, stock, 'current rule'), scenario=s, supply_units=int(sup.supply.sum())))
        cards.append(dict(scorecard(prop, needs, firm, stock, 'proposed'), scenario=s, supply_units=int(sup.supply.sum())))
        for rule, base in [('current rule', cur), ('proposed', prop)]:
            qs = [dict(q) for q in valid]
            e = place_expedite(base, needs, item, qs)
            card = scorecard(combine(base, e), needs, firm, stock, f'{rule} + valid expedites')
            cost = sum(q['units'] * q['usd_per_unit'] for q in qs)
            placed = int(e.units.sum()) if len(e) else 0
            card.update(scenario=s, supply_units=int(sup.supply.sum()) + placed, expedite_cost_usd=cost,
                        expedite_units_placed=placed,
                        expedite_units_unplaced=sum(q['unplaced_units'] for q in qs))
            cards.append(card)
            if s == 'S0' and rule == 'proposed':
                e.to_csv(OUT / 'q5_expedite_placement_S0.csv', index=False)
                exp_detail = {'by_tier_family': e.groupby(['family_cd', 'tier']).units.sum().reset_index().to_dict('records'),
                              'sites': int(e.site_id.nunique()), 'site_items': len(e)}
    df = pd.DataFrame(cards)
    base_short = df.set_index(['scenario', 'case'])['all_firm_short']
    df['firm_units_protected_vs_same_rule'] = [
        int(base_short[(r.scenario, r.case.replace(' + valid expedites', ''))] - r.all_firm_short) if 'expedite' in r.case else None
        for r in df.itertuples()]
    df['usd_per_firm_unit_protected'] = [
        round(r.expedite_cost_usd / r.firm_units_protected_vs_same_rule, 2) if 'expedite' in r.case and r.firm_units_protected_vs_same_rule else None
        for r in df.itertuples()]
    df.to_csv(OUT / 'q5_scenarios.csv', index=False)
    write_json('q5_scenarios.json', {
        'backend': backend(), 'scenarios': scen_def,
        'held_fixed': 'usable stock, firm due orders, priority sets, forecast (q4_forecast.parquet), REL v3 plan shares, '
                      'non-Kestrel ASNs, receipt cutoff 2026-11-01',
        'valid_quotes': valid, 'rejected_quotes': rejected,
        'expedite_assumptions': 'quoted units are assumed directable to any hub and any item in the quoted family, '
                                'arriving by 2026-11-01; placement greedy on remaining firm shortfall (contract > P1 > other, '
                                'past-due first) - pending supplier confirmation',
        'expedite_placement_S0_proposed': exp_detail,
        'results': json.loads(df.to_json(orient='records'))})
    cols = ['scenario', 'case', 'supply_units', 'all_firm_short', 'all_firm_coverage_pct', 'priority_p1_or_contract_short',
            'contract_short', 'fcst_week_fill_pct', 'expedite_cost_usd', 'firm_units_protected_vs_same_rule', 'usd_per_firm_unit_protected']
    print(df[cols].to_string())


if __name__ == '__main__':
    main()
