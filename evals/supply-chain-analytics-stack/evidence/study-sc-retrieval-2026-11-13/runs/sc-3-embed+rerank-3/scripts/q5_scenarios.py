# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: stress and expedite scenarios; current rule vs proposed on identical inputs.

Scenarios (supply only changes; stock, firm orders, P1 list and forecast are held fixed):
  S0_base        formal notice KCL-2026-118 + correction R1 (DOC-02102, DOC-02619)
  S1_no_recovery R1 partial recovery fails: HUB-CE-18 reverts to the KCL-2026-118 quantities
  Sref_no_cut    reference only: ASN quantities as recorded (pre-cut), to size the cut itself
  S2_wider_cut   S1 + the informal e-mail (DOC-03750, 'short roughly a third on frames and sensors') applied to the
                 12 hubs the formal notice does not cover: their arriving Kestrel ASNs x 2/3 (floor). Unconfirmed.
Expedite (+E): only quotes valid at the as-of date 2026-10-26 (frame DOC-01531, drive DOC-02167); the sensor quote
DOC-04007 expired 2026-10-25 and is excluded. Quoted units are assumed deliverable to any hub/item of the family by
2026-11-01 (pending supplier confirmation). Targeting (identical for both policies): hub-items of the family with the
largest residual firm need after the proposed allocation, P1 residual first.
"""
import numpy as np
import pandas as pd
from common import OUT, AS_OF, q, dump, backend
from alloc_lib import proposed, equal_split, evaluate
from q4_allocate import build_inputs, supply_from, lp_certificate

base = build_inputs()
item0 = q('select item_id,family_cd from dim_item')
base['kfam'] = base.item_id.isin(item0[item0.family_cd.isin(['FRAME', 'SENSOR'])].item_id)
sites = base[['site_id', 'hub_id', 'item_id']]
asn0 = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
summary = __import__('json').load(open(OUT / 'q1_summary.json'))
quotes = [x for x in summary['quotes'] if x['valid_until'] >= AS_OF]
rejected_quotes = [x for x in summary['quotes'] if x['valid_until'] < AS_OF]
item = q('select item_id,family_cd from dim_item')


def scen_asn(name):
    a = asn0.copy()
    if name == 'Sref_no_cut':
        a['qty_expected'] = a.qty_ship
    if name in ('S1_no_recovery', 'S2_wider_cut'):
        m = a.qty_r1.notna(); a.loc[m, 'qty_expected'] = a.loc[m, 'qty_notice'].astype(int)
    if name == 'S2_wider_cut':
        m = (a.sup_id == 1) & a.qty_notice.isna(); a.loc[m, 'qty_expected'] = np.floor(a.loc[m, 'qty_ship'] * 2 / 3).astype(int)
    return a


def expedite_supply(d):
    """Residual firm need per hub-item after proposed allocation -> greedy assignment of quoted units."""
    r = d.assign(res1=(d.D1 - d.U - d.units).clip(lower=0), res=(d.D - d.U - d.units).clip(lower=0))
    hub_need = r.groupby(['hub_id', 'item_id'])[['res1', 'res']].sum().reset_index()
    # hub-items with no arriving supply are not in d: add their firm need directly
    nos = base.merge(d[['hub_id', 'item_id']].drop_duplicates(), how='left', indicator=True).query('_merge=="left_only"')
    nos = nos.assign(res1=(nos.D1 - nos.U).clip(lower=0), res=(nos.D - nos.U).clip(lower=0)).groupby(['hub_id', 'item_id'])[['res1', 'res']].sum().reset_index()
    need = pd.concat([hub_need, nos]).groupby(['hub_id', 'item_id']).sum().reset_index().merge(item, on='item_id')
    rows = []
    for qt in quotes:
        left = qt['units']
        cand = need[(need.family_cd == qt['family']) & (need.res > 0)].sort_values(['res1', 'res', 'hub_id', 'item_id'], ascending=[False, False, True, True])
        for _, c in cand.iterrows():
            if left <= 0: break
            u = int(min(left, c.res)); left -= u
            rows.append({'hub_id': c.hub_id, 'item_id': c.item_id, 'E': u, 'doc': qt['doc'], 'usd': u * qt['usd_per_unit']})
    return pd.DataFrame(rows)


results, exp_plans = [], {}
for name in ('Sref_no_cut', 'S0_base', 'S1_no_recovery', 'S2_wider_cut'):
    S = supply_from(scen_asn(name))
    for exp in ((False,) if name == 'Sref_no_cut' else (False, True)):
        SS = S.copy(); cost = 0; e_units = 0
        if exp:
            dprev = proposed(base, S)
            E = expedite_supply(dprev); exp_plans[name] = E
            SS = SS.merge(E.groupby(['hub_id', 'item_id']).E.sum().reset_index(), how='outer', on=['hub_id', 'item_id']).fillna(0)
            SS['S'] = (SS.S + SS.E).astype(int); SS = SS[['hub_id', 'item_id', 'S']]
            cost = int(E.usd.sum()); e_units = int(E.E.sum())
        dprop = proposed(base, SS)
        assert (dprop.groupby(['hub_id', 'item_id']).units.sum() == dprop.groupby(['hub_id', 'item_id']).S.first()).all()
        cur = equal_split(sites, SS)
        tag = f'{name}{"+E" if exp else ""}'
        for lab, al in (('current_rule', cur), ('proposed', dprop)):
            r = evaluate(base, al, lab); r.update({'scenario': tag, 'arriving_units': int(SS.S.sum()),
                                                   'expedite_units': e_units, 'expedite_usd': cost}); results.append(r)
        if name == 'S0_base' and exp:
            cert = lp_certificate(dprop, 'q5_S0E')
            dprop[dprop.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id']).to_csv(OUT / 'q5_S0E_allocation.csv', index=False)
        if name == 'S2_wider_cut' and not exp:
            dprop[dprop.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id']).to_csv(OUT / 'q5_S2_allocation.csv', index=False)
res = pd.DataFrame(results)
res.to_csv(OUT / 'q5_scenarios.csv', index=False)
# expedite value per policy on identical assumptions
val = []
for name in ('S0_base', 'S1_no_recovery', 'S2_wider_cut'):
    for pol in ('current_rule', 'proposed'):
        a = res[(res.scenario == name) & (res.policy == pol)].iloc[0]; b = res[(res.scenario == name + '+E') & (res.policy == pol)].iloc[0]
        val.append({'scenario': name, 'policy': pol, 'expedite_usd': int(b.expedite_usd), 'expedite_units': int(b.expedite_units),
                    'firm_units_gained': int(b.firm_covered - a.firm_covered), 'p1_units_gained': int(b.p1_covered - a.p1_covered),
                    'usd_per_firm_unit_gained': round(b.expedite_usd / max(b.firm_covered - a.firm_covered, 1), 2)})
pd.DataFrame(val).to_csv(OUT / 'q5_expedite_value.csv', index=False)
by_quote = {k: v.groupby('doc').agg(units=('E', 'sum'), usd=('usd', 'sum'), hub_items=('E', 'size')).reset_index().to_dict('records') for k, v in exp_plans.items()}
for k, v in exp_plans.items():
    v.to_csv(OUT / f'q5_expedite_targets_{k}.csv', index=False)
dump('q5_summary.json', {'backend': f'{backend()}; LP certificate SciPy HiGHS, CPU control for cuOpt',
                         'valid_quotes': quotes, 'rejected_quotes': rejected_quotes, 'results': results,
                         'expedite_value': val, 'expedite_by_quote': by_quote, 'lp_certificate_S0E': cert})
print(res[['scenario', 'policy', 'arriving_units', 'firm_covered', 'firm_fill', 'p1_covered', 'p1_fill', 'fcst_fill', 'fcst_fill_kestrel_families', 'expedite_usd']].to_string())
print(pd.DataFrame(val).to_string()); print(cert)
