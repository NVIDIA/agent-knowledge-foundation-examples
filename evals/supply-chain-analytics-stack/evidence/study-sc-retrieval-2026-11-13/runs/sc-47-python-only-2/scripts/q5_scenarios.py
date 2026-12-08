# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: stress and expedite scenarios, each run under the current rule (equal split, plan v3) and the proposed
tiered rule on identical supply, needs and forecast. Fresh supply vector and fresh LP per scenario."""
import json

import numpy as np
import pandas as pd

from alloc_lib import build_needs, check_feasible, evaluate, outcome, solve_lp, waterfall
from common import (AS_OF, DISRUPTED_SUP, OUT, RECEIPT_CUTOFF, backend, equal_split, expected_supply, site_items,
                    write_json)

res = {'backend': backend('cuDF') + '; LP: SciPy HiGHS, CPU control for cuOpt', 'as_of': AS_OF}
cov = pd.read_csv(OUT / 'q2_site_item_coverage.csv')
fc = pd.read_csv(OUT / 'q4_forecast.csv')
need = build_needs(cov, fc)
carry = site_items()
asn0 = expected_supply()
r1_ids = set(pd.read_csv(OUT / 'q1_supplier_revisions.csv').query('qty_corrected_r1.notna()')['asn_id'])
rev = pd.read_csv(OUT / 'q1_supplier_revisions.csv').set_index('asn_id')

# ---- quotes: validity on the as-of date ----
quotes = [
    {'doc': 'DOC-07509', 'supplier': 'Cobalt Supply 2', 'family_cd': 'FRAME', 'units': 445, 'usd_per_unit': 24, 'valid_until': '2026-11-05'},
    {'doc': 'DOC-05942', 'supplier': 'Ember Manufacturing 4', 'family_cd': 'DRIVE', 'units': 365, 'usd_per_unit': 24, 'valid_until': '2026-11-05'},
    {'doc': 'DOC-01889', 'supplier': 'Delta Industries 3', 'family_cd': 'SENSOR', 'units': 328, 'usd_per_unit': 31, 'valid_until': '2026-10-25'},
]
for q in quotes:
    q['valid_on_as_of'] = q['valid_until'] >= AS_OF
res['quotes'] = quotes
valid = {q['family_cd']: q for q in quotes if q['valid_on_as_of']}


def supply_from(asn):
    w = asn[asn['eta_dt'] <= RECEIPT_CUTOFF]
    s = w.groupby(['hub_id', 'item_id'], as_index=False)['qty'].sum().rename(columns={'qty': 'supply'})
    keep = s.merge(carry[['hub_id', 'item_id']].drop_duplicates(), how='inner')
    return keep


def scen_asn(name):
    a = asn0.copy()
    a['qty'] = a['qty_expected']
    k_unrev = (a['sup_id'] == DISRUPTED_SUP) & (a['source_doc'] == 'asn table')
    if name in ('S1_unnoticed_kestrel_cut_third', 'S2_S1_plus_R1_recovery_fails'):
        a.loc[k_unrev, 'qty'] = np.floor(a.loc[k_unrev, 'qty_ship'] * 2 / 3)
    if name == 'S2_S1_plus_R1_recovery_fails':
        m = a['asn_id'].isin(r1_ids)
        a.loc[m, 'qty'] = a.loc[m, 'asn_id'].map(rev['qty_notice_118'])
    if name == 'S3_kestrel_nov01_etas_slip':
        a.loc[(a['sup_id'] == DISRUPTED_SUP) & (a['eta_dt'] == RECEIPT_CUTOFF), 'eta_dt'] = '2026-11-02'
    return a


SCEN = {
    'S0_base_binding': 'Binding supply: ASN in window, KCL-2026-118 applied, R1 overrides HUB-CE-18.',
    'S1_unnoticed_kestrel_cut_third': 'S0 plus Kestrel ASNs at hubs 19-30 (not in any notice) cut by 1/3 per informal email DOC-05746.',
    'S2_S1_plus_R1_recovery_fails': 'S1 plus HUB-CE-18 partial recovery (R1) fails: KCL-118 quantities (-40%).',
    'S3_kestrel_nov01_etas_slip': 'S0 but Kestrel ASNs due 2026-11-01 slip one day past the receipt cutoff.',
}


def expedite(alloc_full, fam, units):
    """Allocate an expedite pool of `units` of a family across its site-items: P1-contract short, other firm short,
    then forecast short (pro-rata within tier). Assumes the vendor ships the specific items to the sites (pending)."""
    d = alloc_full[alloc_full['family_cd'] == fam].copy()
    avail = d['stock'] + d['units']
    p1_short = (d['firm_due_p1'] - np.minimum(avail, d['firm_due_p1'])).astype('int64')
    firm_short = (d['firm_due'] - np.minimum(avail, d['firm_due'])).astype('int64')
    after = (avail - d['firm_due']).clip(lower=0)
    fc_short = np.ceil((d['fcst_point'] - after).clip(lower=0)).astype('int64')
    e = d[['site_id', 'item_id', 'fcst_point']].assign(hub_id=0, item_id_orig=d['item_id'], n1=p1_short.values,
                                                       n2=(firm_short - p1_short).values, n3=fc_short.values)
    e['item_id'] = 0
    w = waterfall(e, pd.DataFrame({'hub_id': [0], 'item_id': [0], 'supply': [units]}))
    w['item_id'] = w['item_id_orig']
    return w[['site_id', 'item_id', 'units']].rename(columns={'units': 'exp_units'})


rows, detail = [], {}
for sname, desc in SCEN.items():
    sup = supply_from(scen_asn(sname))
    lp = solve_lp(need, sup, sname)
    prop = waterfall(need, sup)
    curr = equal_split(sup, carry)
    ev_p = evaluate(prop)
    feas = check_feasible(prop, sup)
    opt_ok = lp['status'] == 0 and abs(ev_p['objective'] - lp['objective']) <= 1e-6 * max(1, lp['objective'])
    for rule, al in (('current_equal_split', curr), ('proposed_tiered', prop)):
        full = need.merge(al[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
        for exp in ('none', 'FRAME', 'DRIVE', 'FRAME+DRIVE'):
            f2 = full.copy()
            cost = 0
            if exp != 'none':
                for fam in exp.split('+'):
                    q = valid[fam]
                    ex = expedite(f2, fam, q['units'])
                    f2 = f2.merge(ex, on=['site_id', 'item_id'], how='left').fillna({'exp_units': 0})
                    f2['units'] = f2['units'] + f2['exp_units']
                    f2 = f2.drop(columns='exp_units')
                    cost += q['units'] * q['usd_per_unit']
            o = outcome(f2, None)
            rows.append({'scenario': sname, 'rule': rule, 'expedite': exp, 'expedite_cost_usd': cost,
                         'arriving_units_allocated': int(sup['supply'].sum()),
                         **{k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in o.items()},
                         'lp_status': lp['message'] if rule == 'proposed_tiered' else None,
                         'proposed_matches_lp_optimum': bool(opt_ok) if rule == 'proposed_tiered' else None,
                         'feasible': (feas['hub_item_balance_violations'] == 0) if rule == 'proposed_tiered' else None})
    detail[sname] = {'description': desc, 'supply_units': int(sup['supply'].sum()), 'lp': lp, 'feasibility': feas}

tab = pd.DataFrame(rows)
base = tab.query("expedite=='none'").set_index(['scenario', 'rule'])
tab['firm_units_gained_vs_no_expedite'] = tab.apply(
    lambda r: base.loc[(r['scenario'], r['rule']), 'firm_short'] - r['firm_short'], axis=1)
tab['usd_per_firm_unit_gained'] = np.where(tab['firm_units_gained_vs_no_expedite'] > 0,
                                           tab['expedite_cost_usd'] / tab['firm_units_gained_vs_no_expedite'].replace(0, 1), np.nan).round(2)
tab.to_csv(OUT / 'q5_scenarios.csv', index=False)
res['scenarios'] = detail
res['fixed_inputs'] = ['usable stock (status 10, EA)', 'firm due orders (R/STD, req<=2026-11-02)',
                       'P1 contract customers 137, 2445, 1640', 'forecast ridge_lags_v1 point (week 2026-11-02)',
                       'carry set and hub mapping', 'receipt cutoff 2026-11-01 (except S3 slip)']
res['excluded'] = ['DOC-01889 sensor quote expired 2026-10-25 (before as-of 2026-10-26)',
                   'freight surcharge DOC-00815 changes cost, not quantities']
res['table'] = tab.to_dict('records')
write_json('q5_scenarios.json', res)
pd.set_option('display.width', 250)
print(tab[['scenario', 'rule', 'expedite', 'arriving_units_allocated', 'firm_short', 'p1_contract_short', 'fcst_fill_pct',
           'expedite_cost_usd', 'firm_units_gained_vs_no_expedite', 'proposed_matches_lp_optimum']].to_string())
