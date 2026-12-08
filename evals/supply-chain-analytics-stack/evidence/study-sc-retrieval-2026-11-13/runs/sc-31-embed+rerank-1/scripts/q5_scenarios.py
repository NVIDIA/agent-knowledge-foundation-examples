# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite?

Every case uses identical stock (2026-10-26), firm orders (R/STD <= 2026-11-02), priority accounts, and the Q4
forecast; only the named input changes. Each case is run under the current rule (equal split, plan v3 REL) and
the proposed tiered rule; expedite cases solve the LP (HiGHS, CPU control for cuOpt) to place the quoted units,
then apply the same placement under both rules. Only quotes valid on 2026-10-26 are used.
"""
import json

import numpy as np
import pandas as pd

from alloc_eval import coverage, load_position, plan_sites, summarize, waterfall
from common import DISRUPTED_SUP, OUT, pandas_backend, write_csv, write_json
from lp_alloc import objective, solve
from q4_allocate import build_req, current_rule

BACKEND = pandas_backend()


def supply(asn, case):
    a = asn[asn.arrives_in_time].copy()
    k = a.sup_id == DISRUPTED_SUP
    q = a.qty_expected.astype(float)
    if case in ('S1_R1_recovery_fails', 'S2_cut_spreads_to_unrevised_hubs'):
        q = np.where(a.corr_qty.notna(), a.notice_new, q)
    if case == 'S2_cut_spreads_to_unrevised_hubs':
        q = np.where(k & a.notice_new.isna(), np.floor(a.qty_ship * 0.6), q)
    if case == 'S3_kestrel_at_40pct':
        q = np.where(k, np.floor(a.qty_ship * 0.4), q)
    a['units_in'] = np.asarray(q).astype(int)
    return a.groupby(['hub_id', 'item_id'], as_index=False).units_in.sum()


def run(name, sup, req, pos, sites, quotes, fc_label):
    lvl = req[['site_id', 'item_id', 'L1', 'L2', 'L3']]
    out = {'case': name, 'forecast': fc_label, 'arriving_units': int(sup.units_in.sum()),
           'expedite_quotes_used': quotes.to_dict('records') if quotes is not None else []}
    sup2 = sup
    if quotes is not None:
        info, _, e = solve(req, sup, quotes, tag=name)
        out['lp'] = {k: info.get(k) for k in ['status', 'objective', 'n_vars', 'n_rows', 'max_constraint_violation', 'expedite_units', 'expedite_cost_usd', 'solver']}
        e = e.copy()
        e['units'] = np.floor(e.units + 1e-6).astype(int)
        add = e.groupby(['hub_id', 'item_id'], as_index=False).units.sum().rename(columns={'units': 'exp'})
        sup2 = sup.merge(add, how='outer').fillna(0)
        sup2['units_in'] = (sup2.units_in + sup2.exp).astype(int)
        out['expedite_placed'] = {'units': int(add.exp.sum()), 'hub_items': int(len(add)),
                                  'by_family': e.groupby('family_cd').units.sum().astype(int).to_dict(),
                                  'cost_usd': float((e.units * e.family_cd.map(dict(zip(quotes.family_cd, quotes.usd_per_unit)))).sum())}
        write_csv(e[['hub_id', 'item_id', 'family_cd', 'units']], f'q5_expedite_placement_{name}.csv', BACKEND)
    for rule, alloc in (('current_rule', current_rule(sup2, pos, sites)), ('proposed', waterfall(sup2, req, ['L1', 'L2', 'L3']))):
        cov = coverage(alloc, pos)
        s = summarize(cov)
        sh = objective(cov[['site_id', 'item_id', 'stock', 'units']], lvl)
        out[rule] = {k: s[k] for k in ['firm_short_units', 'firm_coverage_pct', 'priority_short_units', 'priority_coverage_pct',
                                       'sites_firm_short', 'allocated_units']} | {
            'firm_plus_fcst_short_units': int(sh['L3']),
            'firm_plus_fcst_coverage_pct': round(100 * (1 - sh['L3'] / lvl.L3.sum()), 2)}
    return out


def main():
    pos = load_position()
    sites = plan_sites(2)
    asn = pd.read_csv(OUT / 'q1_asn_expected.csv')
    quotes_all = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
    valid = quotes_all[quotes_all.valid_as_of].reset_index(drop=True)
    req = build_req(pos, 'fcst_used')
    req80 = build_req(pos, 'fcst_used_p80')

    cases = []
    for c in ['S0_base_notices', 'S1_R1_recovery_fails', 'S2_cut_spreads_to_unrevised_hubs', 'S3_kestrel_at_40pct']:
        sup = supply(asn, c)
        cases.append(run(c, sup, req, pos, sites, None, 'point'))
        cases.append(run(c + '+expedite', sup, req, pos, sites, valid, 'point'))
    sup0 = supply(asn, 'S0_base_notices')
    cases.append(run('S0_demand_p80', sup0, req80, pos, sites, None, 'p80 upside'))

    # indicative only: stranded hub-items (no site at that hub stocks the item) vs firm shortfall of the same item
    # at other hubs; inter-hub transfer lanes/costs are not in the data, so this is not part of any allocation.
    k = pos[['hub_id', 'item_id']].drop_duplicates()
    st = sup0.merge(k, how='left', indicator=True)
    st = st[st._merge == 'left_only'].groupby('item_id').units_in.sum()
    short = pd.read_csv(OUT / 'q3_short_site_items.csv')
    need = short.groupby('item_id').short_firm.sum()
    redeploy = int(np.minimum(need.reindex(st.index).fillna(0), st).sum())

    base = cases[0]
    for c in cases:
        for rule in ('current_rule', 'proposed'):
            c[rule]['firm_short_vs_S0_current'] = c[rule]['firm_short_units'] - base['current_rule']['firm_short_units']
        if 'expedite_placed' in c:
            nox = next(x for x in cases if x['case'] == c['case'].replace('+expedite', ''))
            saved = nox['proposed']['firm_short_units'] - c['proposed']['firm_short_units']
            c['expedite_firm_units_protected(proposed)'] = int(saved)
            c['expedite_usd_per_firm_unit_protected'] = round(c['expedite_placed']['cost_usd'] / saved, 2) if saved else None

    res = {
        'backend': BACKEND + '; SciPy HiGHS LP, CPU control for cuOpt',
        'held_fixed': ['usable stock 2026-10-26 (status 10, cases->each)', 'firm due R/STD <= 2026-11-02',
                       'priority accounts: tier P1 + amendments effective <= need-by', 'Q4 forecast for 2026-11-02 (point unless noted)',
                       'non-Kestrel ASNs as recorded, arrivals by 2026-11-01'],
        'scenario_definitions': {
            'S0_base_notices': 'KCL-2026-118 (60%) for 18 hubs, R1 (80%) for HUB-CE-18, unrevised Kestrel ASNs at hubs 19-30 as recorded',
            'S1_R1_recovery_fails': 'HUB-CE-18 back to the 60% notice quantities',
            'S2_cut_spreads_to_unrevised_hubs': 'S1 plus the 2,031 unrevised Kestrel ASNs (hubs 19-30) cut to 60%',
            'S3_kestrel_at_40pct': 'every in-time Kestrel ASN at 40% of the recorded quantity',
            'S0_demand_p80': 'S0 supply, forecast raised to backtest 80th-percentile error (demand upside)',
            '+expedite': 'valid quotes only, placed by the LP where they protect firm orders',
        },
        'quotes': {'valid_used': valid.to_dict('records'),
                   'excluded': quotes_all[~quotes_all.valid_as_of].to_dict('records')},
        'cases': cases,
        'indicative_redeploy_of_stranded_units': {
            'stranded_units(no site at the hub carries the item)': int(st.sum()),
            'firm_short_units_same_item_other_hubs_coverable': redeploy,
            'status': 'not modeled: no inter-hub lane, lead-time or cost data; needs logistics confirmation'},
    }
    write_json('q5_scenarios.json', res)
    rows = []
    for c in cases:
        for rule in ('current_rule', 'proposed'):
            rows.append({'case': c['case'], 'rule': rule, 'arriving_units': c['arriving_units'],
                         'expedite_units': c.get('expedite_placed', {}).get('units', 0),
                         'expedite_usd': c.get('expedite_placed', {}).get('cost_usd', 0)} | c[rule])
    t = pd.DataFrame(rows)
    write_csv(t, 'q5_scenario_table.csv', BACKEND)
    print(t.drop(columns=['allocated_units']).to_string())
    print(json.dumps(res['indicative_redeploy_of_stranded_units']))


if __name__ == '__main__':
    main()
