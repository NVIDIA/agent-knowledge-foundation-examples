# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: What if it gets worse, or we pay to expedite? Proposed rule vs current rule (released plan pro-rata) on
identical supply/needs per scenario. Only quotes valid on 2026-10-26 are used. Expedite placement is an LP
(SciPy HiGHS, CPU control for cuOpt); arrays saved for cuOpt."""
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog

from alloc_lib import build_needs, evaluate, waterfall
from common import DISRUPTED_SUP, OUT, backend, prorata_scale, sql, write_json

BK = backend()
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
needs = build_needs()
plan = sql("select l.site_id, l.item_id, l.qty_alloc, s.hub_id from alloc_line l join dim_site s using(site_id) "
           "where plan_id = (select plan_id from alloc_plan where status_cd='REL' order by version desc limit 1)")
items = sql('select item_id, family_cd from dim_item')
key = ['hub_id', 'item_id']
kes = asn.sup_id == DISRUPTED_SUP
unrev = kes & asn.qty_source.str.startswith('ASN table')


def supply_for(qty, arrive):
    a = asn.assign(q=qty)[arrive]
    return a.groupby(key, as_index=False).q.sum().rename(columns={'q': 'supply'})


SCEN = {
    'S0_base_notice_plus_R1': ('KCL-2026-118 with R1 correction (base)', asn.qty_effective, asn.arrives_by_cutoff),
    'S1_R1_recovery_fails': ('HUB-CE-18 back to KCL-2026-118 quantities (60%)', asn.qty_notice_only,
                             asn.arrives_by_cutoff),
    'S2_cut_extends_to_unrevised_hubs': ('S1 + Kestrel ASNs not in the notice (12 hubs) also cut to 60%',
                                         np.where(unrev, np.floor(asn.qty_ship * 0.6), asn.qty_notice_only).astype(int),
                                         asn.arrives_by_cutoff),
    'S3_kestrel_2day_slip': ('base quantities; Kestrel ETAs slip 2 days so ETA >= 2026-10-31 misses the cutoff',
                             asn.qty_effective, asn.arrives_by_cutoff & ~(kes & (asn.eta_dt >= '2026-10-31'))),
}
results, detail = [], {}
for name, (desc, qty, arrive) in SCEN.items():
    sup = supply_for(qty, arrive)
    prop = waterfall(needs, sup)
    cur = prorata_scale(plan, sup)
    for rule, al in [('proposed', prop), ('current_rule', cur)]:
        r = evaluate(al, needs)
        r.update({'scenario': name, 'description': desc, 'rule': rule, 'supply_arriving': int(sup.supply.sum())})
        results.append(r)
    detail[name] = prop

# ---------------- expedite (valid quotes only) on top of base ----------------
valid = quotes[quotes.valid_as_of].copy()
invalid = quotes[~quotes.valid_as_of]
base_prop = detail['S0_base_notice_plus_R1']
ev = needs.merge(base_prop[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
ev = ev.merge(items, on='item_id')
avail = ev.usable_units + ev.units
ev['prio_gap'] = (ev.prio_units - avail).clip(lower=0)
ev['firm_gap'] = (ev.firm_units - avail).clip(lower=0) - ev.prio_gap
exp_rows, exp_alloc = [], []
for q in valid.itertuples():
    cand = ev[(ev.family_cd == q.family_cd) & ((ev.prio_gap > 0) | (ev.firm_gap > 0))].reset_index(drop=True)
    n = len(cand)
    # variables: priority units then other firm units per candidate site-item; max 1000*prio + 1*firm
    c = np.r_[np.full(n, -1000.0), np.full(n, -1.0)]
    ub = np.r_[cand.prio_gap, cand.firm_gap].astype(float)
    A = np.ones((1, 2 * n)); b = np.array([float(q.units)])
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.c_[np.zeros(2 * n), ub], method='highs', integrality=np.ones(2 * n))
    np.savez_compressed(OUT / f'q5_expedite_milp_{q.family_cd.lower()}_for_cuopt.npz', c=c, A_ub=A, b_ub=b,
                        lb=np.zeros(2 * n), ub=ub, integrality=np.ones(2 * n))
    x = np.round(res.x).astype(int)
    cand['exp_prio'], cand['exp_firm'] = x[:n], x[n:]
    cand['exp_units'] = cand.exp_prio + cand.exp_firm
    used = cand[cand.exp_units > 0]
    exp_alloc.append(used.assign(quote_doc=q.doc_id)[['site_id', 'hub_id', 'item_id', 'family_cd', 'exp_prio',
                                                      'exp_firm', 'exp_units', 'quote_doc']])
    exp_rows.append({'quote_doc': q.doc_id, 'supplier': q.supplier, 'family': q.family_cd, 'quoted_units': q.units,
                     'usd_per_unit': q.usd_per_unit, 'status': res.message, 'units_usable': int(x.sum()),
                     'priority_units_closed': int(cand.exp_prio.sum()), 'firm_units_closed': int(cand.exp_units.sum()),
                     'cost_usd_if_all_quoted_units': int(q.units * q.usd_per_unit),
                     'cost_usd_if_only_usable_units': int(x.sum() * q.usd_per_unit),
                     'family_firm_gap_before': int((cand.prio_gap + cand.firm_gap).sum()),
                     'family_priority_gap_before': int(cand.prio_gap.sum()),
                     'supplier_in_sourcing_for_family': bool(q.supplier_in_sourcing_for_family),
                     'family_disrupted_by_kestrel': bool(q.family_disrupted)})
exp_alloc = pd.concat(exp_alloc) if exp_alloc else pd.DataFrame()
exp_alloc.to_csv(OUT / 'q5_expedite_placement.csv', index=False)

# evaluate base + expedite under both rules on identical assumptions (same expedite placement added to both)
cur0 = prorata_scale(plan, supply_for(asn.qty_effective, asn.arrives_by_cutoff))
for label, fams in [('E1_base_plus_frame_quote', ['FRAME']), ('E2_base_plus_frame_and_drive_quotes', ['FRAME', 'DRIVE'])]:
    add = exp_alloc[exp_alloc.family_cd.isin(fams)].groupby(['site_id', 'item_id'], as_index=False).exp_units.sum()
    for rule, al in [('proposed', base_prop), ('current_rule', cur0)]:
        a = al[['site_id', 'item_id', 'units']].merge(add, on=['site_id', 'item_id'], how='outer').fillna(0)
        a['units'] = a.units + a.exp_units
        r = evaluate(a, needs)
        r.update({'scenario': label, 'description': 'base + expedite units placed by LP on firm/priority gaps of '
                  + '/'.join(fams), 'rule': rule, 'supply_arriving': None})
        results.append(r)

res_df = pd.DataFrame(results)
res_df.to_csv(OUT / 'q5_scenario_comparison.csv', index=False)
out = {'backend': BK, 'solver': f'scipy {scipy.__version__} linprog/HiGHS (MILP for expedite), CPU control for cuOpt',
       'scenarios': {k: v[0] for k, v in SCEN.items()}, 'results': results, 'expedite': exp_rows,
       'quotes_excluded': invalid[['doc_id', 'supplier', 'family_cd', 'units', 'valid_until']].to_dict('records'),
       'fixed_inputs': ['usable stock (status 10, cases converted)', 'firm due orders R/STD <= 2026-11-02',
                        'priority set (tier P1 + amendments in force)', 'forecast q4 ridge point for wk 2026-11-02',
                        'released plan v3 shares for the current rule']}
write_json('q5_summary.json', out)
pd.set_option('display.width', 200)
print(res_df[['scenario', 'rule', 'supply_arriving', 'firm_short', 'priority_short', 'sites_firm_short',
              'fcst_cover_rate', 'allocated_units']])
print(pd.DataFrame(exp_rows).T)
