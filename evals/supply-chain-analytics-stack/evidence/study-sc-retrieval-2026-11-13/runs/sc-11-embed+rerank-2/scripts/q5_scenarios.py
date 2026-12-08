# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: downside and expedite scenarios; proposed LP vs today's equal-split rule on identical supply in each case."""
import json, re
import numpy as np
import pandas as pd
from common import q, OUT, DATA, save_json, backend, AS_OF, NEED_BY
from alloc_lp import solve, evaluate
from rules import equal_split

need = pd.read_csv(OUT / 'q4_need_table.csv')
asn = pd.read_csv(OUT / 'q1_supply_asn_revised.csv'); arr = asn[asn.arrives_by_cutoff].copy()
items = q("select item_id,family_cd from dim_item"); hubs = q("select hub_id,hub_cd from dim_hub")
plan = q("select l.site_id,l.item_id,s.hub_id from alloc_line l join dim_site s using(site_id) where plan_id=2")

# ---- quotes: parse from documents; valid iff validity date >= as-of date ----
quotes = []
for p in sorted((DATA / 'docs').glob('*.md')):
    t = p.read_text()
    if t.startswith('# Expedite quotation'):
        m = re.search(r'From: (.+?) Sales.*?Date: (\S+).*?expedite (\d+) (\w+) units at USD (\d+) per unit.*?valid until (\S+?)\.', t, re.S)
        sup, dt, qty, fam, price, valid = m.groups()
        quotes.append({'doc': p.stem, 'supplier': sup, 'quote_date': dt, 'units': int(qty), 'family_cd': fam.upper(),
                       'usd_per_unit': float(price), 'valid_until': valid, 'valid_as_of': valid >= AS_OF})
sup_master = q("select s.sup_id,s.sup_nm,group_concat(distinct r.family_cd) fams from dim_supplier s left join sourcing r using(sup_id) group by 1,2")
for qt in quotes:
    r = sup_master[sup_master.sup_nm == qt['supplier']]
    qt['current_sourcing_families_of_supplier'] = None if r.empty else r.fams.iloc[0]
valid = [qt for qt in quotes if qt['valid_as_of']]

def supply_of(df): return df[['hub_id', 'item_id']].assign(qty=df.qty_v.astype(int))
base = arr.assign(qty_v=arr.qty_expected)
no_r1 = base.copy(); m = no_r1.qty_r1.notna(); no_r1.loc[m, 'qty_v'] = no_r1.loc[m, 'qty_118']
broad = no_r1.copy(); m = (broad.sup_id == 1) & broad.qty_118.isna(); broad.loc[m, 'qty_v'] = np.round(broad.loc[m, 'qty_ship'] * 0.6)
def pools(qs):
    return [{'name': f"{qt['doc']}:{qt['family_cd']}", 'qty': qt['units'],
             'targets': pd.DataFrame([(h, i) for h in hubs.hub_id for i in items[items.family_cd == qt['family_cd']].item_id], columns=['hub_id', 'item_id'])}
            for qt in qs]

SCEN = {
    'S0_base': ('KCL-2026-118 + R1 (formal notices), no expedite', base, []),
    'S1_r1_recovery_fails': ('HUB-CE-18 back to KCL-2026-118 quantities (R1 partial recovery does not materialise)', no_r1, []),
    'S2_broad_cut': ('S1 + Kestrel ASNs at hubs 19-30 (not in any formal notice) cut to 60% like hubs 1-18; informal email DOC-06360 hints "roughly a third"', broad, []),
    'S3_base_expedite': ('S0 + valid quotes only (frame DOC-03113, drive DOC-04612); sensor DOC-01695 expired 2026-10-25', base, valid),
    'S4_broad_cut_expedite': ('S2 + valid quotes', broad, valid),
}
res = {}
for k, (desc, df, qs) in SCEN.items():
    sup = supply_of(df)
    alloc, seg, exp, meta, arrays, hi = solve(need, sup, pools(qs))
    np.savez_compressed(OUT / f'q5_lp_arrays_{k}.npz', **arrays)
    # current rule on identical supply: equal split over REL-plan sites per hub-item; expedite units sent to the
    # same hub-items the LP chose (identical assumptions), then split by the same rule
    sup_cur = sup.copy()
    if len(exp):
        e = exp.groupby(['hub_id', 'item_id']).units.sum().reset_index().rename(columns={'units': 'qty'})
        sup_cur = pd.concat([sup_cur, e]).groupby(['hub_id', 'item_id'], as_index=False).qty.sum()
    cur = equal_split(plan, sup_cur)
    cost = sum(int(exp[exp.pool.str.startswith(qt['doc'])].units.sum()) * qt['usd_per_unit'] for qt in qs) if len(exp) else 0.0
    P, C = evaluate(need, alloc), evaluate(need, cur)
    fam_alloc = alloc.merge(items, on='item_id').groupby('family_cd').units.sum().astype(int).to_dict()
    res[k] = {'description': desc, 'supply_arriving': int(sup.qty.sum()),
              'kestrel_arriving': int(df[df.sup_id == 1].qty_v.sum()),
              'lp': {kk: meta[kk] for kk in ['status', 'message', 'objective', 'n_vars', 'integral_vertex', 'feasibility_check']},
              'expedite_used': {} if not len(exp) else exp.merge(items, on='item_id').groupby('pool').units.sum().astype(int).to_dict(),
              'expedite_cost_usd': cost,
              'expedite_destinations': [] if not len(exp) else exp.merge(hubs, on='hub_id').to_dict('records'),
              'proposed': {x: P[x] for x in ['firm_short_units', 'firm_fill_pct_of_due', 'advisory_filled', 'advisory_fill_pct', 'forward_cover_filled', 'units_beyond_need']}
                          | {'firm_master_p1_filled': P['by_segment']['firm_master_p1']['filled'], 'firm_contract_need': P['by_segment']['firm_contract']['need']},
              'current_rule': {x: C[x] for x in ['firm_short_units', 'firm_fill_pct_of_due', 'advisory_filled', 'advisory_fill_pct', 'forward_cover_filled', 'units_beyond_need']}
                          | {'firm_master_p1_filled': C['by_segment']['firm_master_p1']['filled']},
              'proposed_alloc_by_family': fam_alloc}
    alloc.to_csv(OUT / f'q5_alloc_{k}.csv', index=False)
for k in res:
    if 'expedite' in k:
        ref = 'S0_base' if k == 'S3_base_expedite' else 'S2_broad_cut'
        d = res[ref]['proposed']['firm_short_units'] - res[k]['proposed']['firm_short_units']
        res[k]['firm_units_recovered_vs_' + ref] = d
        res[k]['usd_per_firm_unit_recovered'] = round(res[k]['expedite_cost_usd'] / d, 2) if d else None
out = {'backend': backend() + '; SciPy HiGHS LP, CPU control for cuOpt', 'quotes': quotes,
       'fixed_across_scenarios': 'need table (firm due, usable stock, model forecast wk1, forward-cover assumption), site->hub mapping, REL plan site set for the current rule, receipt cutoff 2026-11-01',
       'scenarios': res}
save_json('q5_scenarios.json', out)
print(json.dumps(out, indent=1, default=str)[:9000])
