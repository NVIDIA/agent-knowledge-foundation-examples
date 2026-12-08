# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: downside and expedite scenarios, each run under the current equal-split rule and the proposed LP on identical inputs.
Catalog (declared before running):
  B0  base: governing quantities (DOC-07593 notice + DOC-07361 correction), ETA <= 2026-11-01
  W1  HUB-CE-18 correction R1 does not materialize (back to the 60% notice quantities)
  W2  outage spreads: Kestrel ASNs at hubs not named in the notice (HUB-19..30) also cut to 60%
  W3  W2 + every ASN with ETA 2026-11-01 slips one day and misses the receipt cutoff
  E1  B0 + valid expedite quotes only
  E2  W2 + valid expedite quotes only
Fixed in every case: usable stock, firm due orders, priority accounts, Ridge forecast, LP weights.
Quote validity: quote must be unexpired on the as-of date 2026-10-26 and deliver before need-by. Expedite destination
hub-item within the quoted family is chosen by the LP (assumption: supplier can ship to any hub; pending confirmation).
Output: outputs/q5_scenarios.json, outputs/q5_expedite_plan.csv"""
import re

import numpy as np
import pandas as pd

from alloc_lib import equal_split, evaluate, solve, SOLVER
from common import AS_OF, DOCS, NEED_BY, OUT, backend, read, write_json
from q4_allocate import build_universe, full_frame, supply_table

u, _ = build_universe()
asn0 = pd.read_csv(OUT / 'q1_asn_revised.csv')
sup_dim = read('dim_supplier'); src = read('sourcing')

# ---- quotes ----
quotes = []
for p in sorted(DOCS.glob('DOC-*.md')):
    t = p.read_text()
    if not t.startswith('# Expedite quotation'):
        continue
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit, delivered before the need-by date\. This quotation is valid until (\S+)\.', t)
    frm = re.search(r'From: (.+?) Sales', t).group(1)
    fam = m.group(2).upper()
    sid = sup_dim.loc[sup_dim.sup_nm == frm, 'sup_id']
    sid = int(sid.iloc[0]) if len(sid) else None
    valid_until = m.group(4)
    quotes.append({'doc': p.stem, 'supplier': frm, 'sup_id': sid, 'family_cd': fam, 'units': int(m.group(1)), 'usd_per_unit': float(m.group(3)),
                   'valid_until': valid_until, 'unexpired_on_as_of': valid_until >= AS_OF,
                   'supplier_in_sourcing_table_for_family': bool(((src.sup_id == sid) & (src.family_cd == fam)).any()) if sid else False})
quotes = pd.DataFrame(quotes)
quotes['valid'] = quotes.unexpired_on_as_of
quotes['note'] = np.where(~quotes.unexpired_on_as_of, 'EXCLUDED: expired before as-of date',
                          np.where(~quotes.supplier_in_sourcing_table_for_family, 'valid by date; supplier not on sourcing table for this family -> qualification pending', 'valid'))
expedite = {r.family_cd: r.units for r in quotes[quotes.valid].itertuples()}
price = {r.family_cd: r.usd_per_unit for r in quotes[quotes.valid].itertuples()}


def scenario_asn(name):
    a = asn0.copy()
    if name in ('W1',):
        m = a.qty_correction.notna(); a.loc[m, 'qty_governing'] = a.loc[m, 'qty_notice'].astype(int)
    if name in ('W2', 'W3', 'E2'):
        m = (a.sup_id == 1) & a.qty_notice.isna(); a.loc[m, 'qty_governing'] = np.floor(a.loc[m, 'qty_ship'] * 0.6).astype(int)
    if name == 'W3':
        a.loc[a.eta_dt == '2026-11-01', 'in_window'] = False
    return a


results, exp_rows = [], []
for name in ['B0', 'W1', 'W2', 'W3', 'E1', 'E2']:
    S = supply_table(scenario_asn(name))
    ex = expedite if name.startswith('E') else None
    alloc, info = solve(u, S, expedite=ex)
    if alloc is None:
        results.append({'scenario': name, 'lp': info, 'status': 'LP failed'}); continue
    S_rule = S.copy()
    cost = 0.0
    if ex:
        e = alloc.groupby(['hub_id', 'item_id'], as_index=False).agg(e=('e', 'first'), family_cd=('family_cd', 'first'))
        e = e[e.e > 0]
        cost = float((e.e * e.family_cd.map(price)).sum())
        exp_rows.append(e.assign(scenario=name))
        S_rule = S_rule.merge(e[['hub_id', 'item_id', 'e']], on=['hub_id', 'item_id'], how='outer').fillna(0)
        S_rule['S'] = S_rule.S + S_rule.e
        S_rule = S_rule[['hub_id', 'item_id', 'S']]
    rule = equal_split(u, S_rule)
    r_lp, r_rule = evaluate(full_frame(alloc), 'proposed LP'), evaluate(full_frame(rule), 'current rule')
    results.append({'scenario': name, 'arriving_units': int(S.S.sum()), 'expedite_units': int(alloc.groupby(['hub_id', 'item_id']).e.first().sum()),
                    'expedite_cost_usd': cost, 'lp_status': info['message'], 'lp_max_supply_violation': info['max_supply_violation'],
                    'current_rule': r_rule, 'proposed_lp': r_lp,
                    'firm_short_reduction_lp_vs_rule': r_rule['firm_short'] - r_lp['firm_short']})
    print(name, int(S.S.sum()), 'rule short', r_rule['firm_short'], 'lp short', r_lp['firm_short'], 'fc cover', r_rule['forecast_cover_ratio'], r_lp['forecast_cover_ratio'], 'exp', cost)

if exp_rows:
    ep = pd.concat(exp_rows).merge(read('dim_hub'), on='hub_id').merge(read('dim_item')[['item_id', 'item_cd']], on='item_id')
    ep.to_csv(OUT / 'q5_expedite_plan.csv', index=False)
by = {r['scenario']: r for r in results}
e1 = by['E1']
write_json('q5_scenarios.json', {
    'backend': backend('cuDF') + '; ' + SOLVER,
    'catalog': {'B0': 'governing arrivals (notice + correction)', 'W1': 'HUB-CE-18 correction fails (60%)',
                'W2': 'Kestrel cut also hits hubs 19-30 (60%)', 'W3': 'W2 + ETA 2026-11-01 slips past cutoff',
                'E1': 'B0 + valid expedite quotes', 'E2': 'W2 + valid expedite quotes'},
    'fixed_inputs': 'usable stock (status 10, EA), SOP-114 firm due orders, in-force priority amendments, Ridge forecast wk 2026-11-02, LP weights',
    'quotes': quotes.to_dict('records'),
    'results': results,
    'expedite_value_E1': {'firm_units_gained': by['B0']['proposed_lp']['firm_short'] - e1['proposed_lp']['firm_short'],
                          'cost_usd': e1['expedite_cost_usd'],
                          'usd_per_firm_unit_gained': round(e1['expedite_cost_usd'] / max(1, by['B0']['proposed_lp']['firm_short'] - e1['proposed_lp']['firm_short']), 2)},
})
