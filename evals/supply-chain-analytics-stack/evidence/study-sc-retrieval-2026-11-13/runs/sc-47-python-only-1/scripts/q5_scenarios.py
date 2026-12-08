# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse-supply and expedite scenarios; proposed LP vs current rule on identical inputs.

Fixed in every case: usable stock (SOP-114), firm due lines, contract P1 customers, model forecast for week of
2026-11-02, plan v3 shares (current rule). Only supply (and expedite availability) changes."""
import re
import numpy as np
import pandas as pd
from common import OUT, DOCS, AS_OF, NEED_BY, RECEIPT_CUTOFF, DISRUPTED_SUP, backend, sql, write_json
from alloc_lib import SOLVER, solve_proposed, current_rule, metrics

BK = backend('cuDF')

# ---- quotes ------------------------------------------------------------------------------------------------
sourcing = sql("select distinct sup_id from sourcing")['sup_id'].tolist()
sups = sql("select sup_id, sup_nm from dim_supplier")
quotes = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    if t.startswith('# Expedite quotation'):
        m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit, delivered before the need-by date\. This quotation is valid until (\S+?)\.', t)
        frm = re.search(r'From: (.+?) Sales', t).group(1)
        sid = sups.loc[sups['sup_nm'] == frm, 'sup_id']
        sid = int(sid.iloc[0]) if len(sid) else None
        quotes.append({'doc': f.name, 'supplier': frm, 'sup_id': sid, 'units': int(m.group(1)), 'family_cd': m.group(2).upper(),
                       'usd_per_unit': float(m.group(3)), 'valid_until': m.group(4), 'quote_date': re.search(r'Date: (\S+)', t).group(1),
                       'valid_as_of': m.group(4) >= AS_OF, 'supplier_in_sourcing_table': sid in sourcing,
                       'supplier_has_asn_history': False})
q = pd.DataFrame(quotes)
asn_sups = set(sql("select distinct sup_id from asn")['sup_id'])
q['supplier_has_asn_history'] = q['sup_id'].isin(asn_sups)
q.to_csv(OUT / 'q5_quotes.csv', index=False)
valid = q[q['valid_as_of']]
expedite = {r.family_cd: r.units for r in valid.itertuples()}
exp_cost = {r.family_cd: r.units * r.usd_per_unit for r in valid.itertuples()}

# ---- scenario supply tables ----------------------------------------------------------------------------------
asn = pd.read_csv(OUT / 'q1_asn_planning.csv')
cut_hubs = sorted(asn.loc[asn['qty_source'] != 'ASN table (no supplier revision)', 'hub_id'].unique())


def supply_of(a):
    a = a[a['eta_dt'] <= RECEIPT_CUTOFF]
    return a.groupby(['hub_id', 'item_id'], as_index=False).agg(arriving=('qty_planning', 'sum'))


S = {}
S['S0_base_formal_notices'] = (asn, {}, 'DOC-06881 + correction DOC-02853 (CE-18 partial recovery)')
a1 = asn.copy()
notice_only = a1['qty_source'] == 'DOC-02853 KCL-2026-118-R1'
# R1 recovery fails: CE-18 back to the original notice (~40% cut). Recompute from the notice file.
from common import parse_supplier_notices
notice, _ = parse_supplier_notices()
a1 = a1.drop(columns=['qty_planning']).merge(notice[['asn_id', 'notice_qty']].rename(columns={'notice_qty': 'nq'}), on='asn_id', how='left')
a1['qty_planning'] = a1['nq'].fillna(a1['qty_ship']).astype(int)
S['S1_worse_R1_recovery_fails'] = (a1, {}, 'CE-18 at DOC-06881 quantities (R1 recovery not realised)')
a2 = asn.copy()
m2 = (a2['sup_id'] == DISRUPTED_SUP) & a2['hub_id'].isin(cut_hubs)
a2.loc[m2, 'qty_planning'] = np.floor(a2.loc[m2, 'qty_planning'] * 0.75).astype(int)
S['S2_worse_further_25pct_cut'] = (a2, {}, 'Kestrel arrivals at the 18 cut hubs a further 25% below the notices')
a3 = asn.copy()
a3['eta_dt'] = a3['eta_dt'].astype(str)
m3 = a3['sup_id'] == DISRUPTED_SUP
a3['eta_dt'] = np.where(m3, (pd.to_datetime(a3['eta_dt']) + pd.Timedelta(days=2)).dt.strftime('%Y-%m-%d'), a3['eta_dt'])
S['S3_worse_kestrel_eta_slip_2d'] = (a3, {}, 'all Kestrel ETAs +2 days (10-31 and later miss the 11-01 cutoff)')
S['S4_base_plus_valid_expedite'] = (asn, expedite, 'S0 + valid quotes only: ' + ', '.join(f'{k} {v}' for k, v in expedite.items()))
S['S5_further_cut_plus_valid_expedite'] = (a2, expedite, 'S2 + valid quotes only')

req = pd.read_csv(OUT / 'q4_requirements.csv')
plan = pd.read_csv(OUT / 'q2_current_plan_lines.csv')
rows, lp_info = [], {}
for name, (a, exp, desc) in S.items():
    sup = supply_of(a)
    tag = name.split('_')[0]
    r, info = solve_proposed(req, sup, expedite=exp, save_arrays=OUT / f'q5_lp_arrays_{tag}.npz')
    lp_info[name] = info
    prop = r[['site_id', 'item_id', 'units', 'expedite_units']]
    if exp:
        prop[prop['expedite_units'] > 0].to_csv(OUT / f'q5_expedite_placement_{tag}.csv', index=False)
    cur = current_rule(plan, sup, req, expedite=exp)
    for label, al in [('current_rule', cur), ('proposed_lp', prop)]:
        mm = metrics(req, al, label)
        mm.update({'scenario': name, 'description': desc, 'arriving_units': int(sup['arriving'].sum()),
                   'kestrel_arriving': int(a.loc[(a['sup_id'] == DISRUPTED_SUP) & (a['eta_dt'] <= RECEIPT_CUTOFF), 'qty_planning'].sum()),
                   'expedite_cost_usd_if_bought': float(sum(exp_cost[f] for f in exp)) if exp else 0.0})
        if label == 'proposed_lp' and exp:
            used = r.groupby('family_cd')['expedite_units'].sum()
            mm['expedite_used_by_family'] = {f: int(used.get(f, 0)) for f in exp}
            mm['expedite_cost_usd_used'] = float(sum(used.get(f, 0) * valid.set_index('family_cd').loc[f, 'usd_per_unit'] for f in exp))
        rows.append(mm)
    print(name, 'done', info['status'])
res = pd.DataFrame(rows)
res.to_csv(OUT / 'q5_scenarios.csv', index=False)
write_json('q5_summary.json', {'backend': BK, 'solver': SOLVER, 'quotes': q.to_dict('records'),
                               'excluded_quotes': q[~q['valid_as_of']].to_dict('records'),
                               'fixed_inputs': ['usable stock (q1_usable_stock.csv)', 'firm due lines (q1_firm_due_lines.csv)',
                                                'P1 contract customers 137/2445/1640', 'model forecast wk 2026-11-02 (q4_forecast_site_item.csv)',
                                                'plan v3 shares for the current rule'],
                               'lp': lp_info, 'results': rows})
pd.set_option('display.width', 250)
print(res[['scenario', 'case', 'arriving_units', 'p1_covered', 'firm_covered_total', 'firm_coverage_pct', 'sites_with_firm_short',
           'fcst_need_coverage_pct', 'expedite_units']].to_string())
print(q.to_string())
