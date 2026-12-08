# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite?  Every scenario is run through BOTH the current REL rule and the
proposed rule on identical inputs (same usable stock, firm due orders, history forecast; only the named parameter changes).
Only quotations valid on the as-of date (2026-10-26) are used."""
import numpy as np
import pandas as pd

from common import AS_OF, OUT, backend, write_json
from core import KEY, base_frame, current_rule, evaluate, proposed_rule, supply_frame

df = base_frame()
fc = pd.read_parquet(OUT / 'q4_forecast_wk1.parquet')
df = df.merge(fc[KEY + ['fcst_wk1', 'p90']], on=KEY, how='left').fillna({'fcst_wk1': 0.0, 'p90': 0.0})
df['fcst_wk1'] = df.fcst_wk1.round().astype('int64')
df['fcst_p90'] = df.p90.round().astype('int64')

quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
valid = quotes[quotes.valid_until >= AS_OF]
excluded = quotes[quotes.valid_until < AS_OF]


def add_expedite(supply, base_alloc_eval, qrows):
    """Place quoted units at hub x items of the quoted family with the largest remaining firm shortfall
    (P1 first) after the base allocation.  Assumes the supplier can deliver to any hub before need-by (to be confirmed)."""
    sup = supply.copy()
    placed = []
    short = base_alloc_eval.groupby(['hub_id', 'item_id', 'family_cd']).agg(p1=('p1_short', 'sum'), firm=('firm_short', 'sum')).reset_index()
    for _, qr in qrows.iterrows():
        cand = short[(short.family_cd == qr.family) & (short.firm > 0)].sort_values(['p1', 'firm'], ascending=False)
        left = int(qr.units)
        for _, c in cand.iterrows():
            if left <= 0:
                break
            u = int(min(left, c.firm))
            placed.append({'doc': qr.doc, 'supplier': qr.supplier, 'hub_id': c.hub_id, 'item_id': c.item_id, 'units': u})
            left -= u
        if left > 0:
            placed.append({'doc': qr.doc, 'supplier': qr.supplier, 'hub_id': None, 'item_id': None, 'units': left, 'note': 'no firm shortfall left in family'})
    pl = pd.DataFrame(placed)
    add = pl.dropna(subset=['hub_id']).groupby(['hub_id', 'item_id']).units.sum().reset_index()
    add[['hub_id', 'item_id']] = add[['hub_id', 'item_id']].astype('int64')
    sup = sup.merge(add, on=['hub_id', 'item_id'], how='outer').fillna({'supply': 0, 'units': 0})
    sup['supply'] = (sup.supply + sup.units).astype('int64')
    return sup.drop(columns='units'), pl


SCEN = [
    ('S0 base: KCL-2026-118 + R1', 'base', 'fcst_wk1', None),
    ('S1 worse: R1 recovery at HUB-CE-18 fails (back to 60 %)', 'no_r1_recovery', 'fcst_wk1', None),
    ('S2 worse: 40 % cut also hits Kestrel ASNs at hubs 19-30 (per informal e-mail)', 'kestrel_cut_all_hubs', 'fcst_wk1', None),
    ('S3 worse: S1 + S2 combined', 'combined_worse', 'fcst_wk1', None),
    ('D1 demand upside: next-week forecast at P90', 'base', 'fcst_p90', None),
    ('E1 base + valid expedite quotes', 'base', 'fcst_wk1', 'expedite'),
    ('E2 S3 combined worse + valid expedite quotes', 'combined_worse', 'fcst_wk1', 'expedite'),
]
rows, placements = [], []
base_eval = {}
for name, sc, fcol, ex in SCEN:
    sup = supply_frame(sc)
    cost = 0
    if ex:
        _, e_ref = evaluate(df, proposed_rule(df, sup, fcol), sup, fcol)
        sup, pl = add_expedite(sup, e_ref, valid)
        pl['scenario'] = name
        placements.append(pl)
        cost = int((valid.units * valid.usd_per_unit).sum())
    for rule, fn in [('current REL rule', lambda: current_rule(df, sup)), ('proposed rule', lambda: proposed_rule(df, sup, fcol))]:
        r, e = evaluate(df, fn(), sup, fcol)
        r.update({'scenario': name, 'rule': rule, 'expedite_cost_usd': cost, 'kestrel_supply_units': int(sup.loc[sup.sup_id == 1, 'supply'].sum())})
        rows.append(r)
        base_eval[(name, rule)] = r

res = pd.DataFrame(rows)
cols = ['scenario', 'rule', 'supply_units', 'kestrel_supply_units', 'allocated_units', 'firm_fill_pct', 'firm_short_units',
        'firm_short_units_addressable', 'p1_short_units', 'p1_fill_pct', 'sites_short', 'next_week_fill_pct_addressable',
        'next_week_covered_units', 'expedite_cost_usd']
res[cols].to_csv(OUT / 'q5_scenarios.csv', index=False)
pl = pd.concat(placements) if placements else pd.DataFrame()
pl.to_csv(OUT / 'q5_expedite_placement.csv', index=False)

# value of expedite = change vs its no-expedite twin, same rule
val = []
for a, b in [('E1 base + valid expedite quotes', 'S0 base: KCL-2026-118 + R1'), ('E2 S3 combined worse + valid expedite quotes', 'S3 worse: S1 + S2 combined')]:
    for rule in ['current REL rule', 'proposed rule']:
        x, y = base_eval[(a, rule)], base_eval[(b, rule)]
        gain = y['firm_short_units'] - x['firm_short_units']
        val.append({'scenario': a, 'rule': rule, 'firm_units_recovered': gain, 'p1_units_recovered': y['p1_short_units'] - x['p1_short_units'],
                    'next_week_units_gained': x['next_week_covered_units'] - y['next_week_covered_units'],
                    'cost_usd': x['expedite_cost_usd'], 'usd_per_firm_unit_recovered': round(x['expedite_cost_usd'] / gain, 2) if gain > 0 else None})
by_quote = []
for _, qr in valid.iterrows():
    p = pl[(pl.doc == qr.doc) & (pl.scenario == 'E1 base + valid expedite quotes')]
    by_quote.append({'doc': qr.doc, 'supplier': qr.supplier, 'family': qr.family, 'units': int(qr.units), 'usd': int(qr.units * qr.usd_per_unit),
                     'units_placed_on_firm_shortfall': int(p.dropna(subset=['hub_id']).units.sum()), 'hub_items': int(p.hub_id.notna().sum())})

out = {'backend': backend('cuDF') + '; allocation via core.proposed_rule (waterfill, LP-verified in q4 with SciPy HiGHS, CPU control for cuOpt)',
       'fixed_inputs': 'usable stock (status 10, EA), firm due orders R/STD <= 2026-11-02 with P1 per tier+amendments, '
                       'history forecast wk 2026-11-02 (q4), receipts by 2026-11-01',
       'valid_quotes': valid.to_dict('records'), 'excluded_quotes': excluded.assign(reason='expired before as-of 2026-10-26').to_dict('records'),
       'results': res[cols].to_dict('records'), 'expedite_value': val, 'expedite_by_quote_E1': by_quote}
write_json('q5_scenarios.json', out)
pd.set_option('display.width', 250, 'display.max_columns', 30)
print(res[cols].to_string())
print(pd.DataFrame(val).to_string())
print(pd.DataFrame(by_quote))
