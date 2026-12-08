# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse-supply and expedite scenarios; current rule vs proposed LP on identical assumptions.

Supply scenarios (each changes only supply; stock, firm lines, priority set, forecast held fixed):
  S0_base        revised receipts (KCL-2026-118 + R1) arriving by 2026-11-01
  S1_cut_spreads Kestrel ASNs NOT covered by the notice (hubs 19-30, ETA <= 11-01) also cut to 60% (notice ratio)
  S2_cut_and_slip S1 + every Kestrel ASN with ETA 2026-11-01 slips past the receipt cutoff
Policies:
  current  REL plan v3 (plan_id 2) scaled pro-rata within each hub x item to scenario supply (no reallocation)
  proposed alloc_lib LP re-solved on the scenario supply
Expedite (only quotes valid on 2026-10-26: q1_quotes.csv valid_as_of): units added on top of each policy's
result and placed on the remaining firm shortfall of that family (priority first, then largest gaps) - an
UPPER BOUND because the quotes name no item, hub or site (pending confirmation). Expired quote excluded.
Outputs: outputs/q5_scenarios.csv, outputs/q5_summary.json
"""
import numpy as np
from common import *
from alloc_lib import build_needs, allocate, coverage, SCIPY

site, cust, item = table('dim_site'), table('dim_customer'), table('dim_item')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm_lines = pd.read_csv(OUT / 'q1_firm_lines.csv')
pc = pd.read_csv(OUT / 'q1_priority_customers.csv')
prio_ids = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(pc.loc[pc.in_force_by_need_by, 'cust_id'].astype(int))
fc = pd.read_csv(OUT / 'q4_forecast.csv')
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
valid_q = quotes[quotes.valid_as_of & (quotes.valid_until >= AS_OF)]
sup0 = pd.read_csv(OUT / 'q1_supply.csv')
plan = table('alloc_line'); plan = plan[plan.plan_id == 2].merge(site[['site_id', 'hub_id']], on='site_id')

# whole firm population at site x item (for fill over all due orders incl. items with no arrival)
fl = firm_lines.assign(pr=firm_lines.cust_id.isin(prio_ids))
allfirm = fl.groupby(['site_id', 'item_id']).agg(firm=('qty_ord', 'sum'), prio=('qty_ord', lambda q: q[fl.loc[q.index, 'pr']].sum())).reset_index()
allfirm = allfirm.merge(stock[['site_id', 'item_id', 'usable_ea']], on=['site_id', 'item_id'], how='left').fillna(0) \
    .merge(item[['item_id', 'family_cd']], on='item_id')


def scenario_supply(name):
    s = sup0.copy()
    kes_unrev = (s.sup_id == DISRUPTED_SUP) & (s.revision_source == 'asn_table')
    if name in ('S1_cut_spreads', 'S2_cut_and_slip'):
        s.loc[kes_unrev, 'revised_qty'] = np.floor(s.loc[kes_unrev, 'qty_ship'] * 0.6)
    if name == 'S2_cut_and_slip':
        s.loc[(s.sup_id == DISRUPTED_SUP) & (s.eta_dt == '2026-11-01'), 'arrives_by_cutoff'] = False
    s = s[s.arrives_by_cutoff]
    return s.groupby(['hub_id', 'item_id']).revised_qty.sum().rename('S').reset_index()


def expedite(a, units_by_family):
    """a: allfirm with 'alloc'; place expedite units on remaining firm gaps (priority first). Upper bound."""
    a = a.copy()
    a['gap_p'] = (a.prio - (a.usable_ea + a.alloc)).clip(lower=0)
    a['gap'] = (a.firm - (a.usable_ea + a.alloc)).clip(lower=0)
    a['exp'] = 0.0
    for fam, u in units_by_family.items():
        m = a.family_cd == fam
        for col in ('gap_p', 'gap'):
            idx = a[m].sort_values(col, ascending=False).index
            for i in idx:
                if u <= 0:
                    break
                need = a.at[i, col] - (a.at[i, 'exp'] if col == 'gap' else 0)
                take = min(u, max(need, 0))
                a.at[i, 'exp'] += take
                u -= take
    return a


def metrics(a, col):
    avail = a.usable_ea + a[col]
    return {'firm_fill': round(float(np.minimum(a.firm, avail).sum() / a.firm.sum()), 4),
            'firm_short_units': round(float((a.firm - np.minimum(a.firm, avail)).sum()), 1),
            'prio_fill': round(float(np.minimum(a.prio, avail).sum() / a.prio.sum()), 4),
            'prio_short_units': round(float((a.prio - np.minimum(a.prio, avail)).sum()), 1),
            'frame_sensor_firm_short': round(float(((a.firm - np.minimum(a.firm, avail)) * a.family_cd.isin(['FRAME', 'SENSOR'])).sum()), 1)}


rows_out, detail = [], {}
for sc in ['S0_base', 'S1_cut_spreads', 'S2_cut_and_slip']:
    shi = scenario_supply(sc)
    rows = build_needs(shi, stock, firm_lines, prio_ids, fc, site)
    prop, _ = allocate(rows, shi)
    p = plan.merge(shi, on=['hub_id', 'item_id'], how='inner')
    p['exec'] = p.qty_alloc * (p.S / p.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')).clip(upper=1)
    rows = prop.merge(p[['site_id', 'item_id', 'exec']], on=['site_id', 'item_id'], how='left').fillna({'exec': 0})
    for pol, col in (('current', 'exec'), ('proposed', 'units')):
        a = allfirm.merge(rows[['site_id', 'item_id', col]].rename(columns={col: 'alloc'}), on=['site_id', 'item_id'], how='left').fillna({'alloc': 0})
        cv = coverage(rows, col)
        fam_fc = rows.merge(item[['item_id', 'family_cd']], on='item_id')
        fam_fc = fam_fc[fam_fc.family_cd.isin(['FRAME', 'SENSOR'])]
        base = {'scenario': sc, 'policy': pol, 'supply_units': int(shi.S.sum()), 'alloc_units': round(cv['alloc_units'], 1),
                **metrics(a, 'alloc'), 'fcst_fill_in_scope': round(cv['fcst_covered'] / cv['fcst_units'], 4),
                'frame_sensor_fcst_fill': round(coverage(fam_fc, col)['fcst_covered'] / fam_fc.fcst.sum(), 4),
                'expedite': 'none', 'expedite_cost_usd': 0.0}
        rows_out.append(base)
        # expedite with each valid quote alone and both together
        combos = {q.doc + ':' + q.family_cd: {q.family_cd: int(q.units)} for q in valid_q.itertuples()}
        combos['all_valid'] = valid_q.groupby('family_cd').units.sum().to_dict()
        for name, ub in combos.items():
            ae = expedite(a, ub)
            ae['alloc_e'] = ae.alloc + ae.exp
            m = metrics(ae, 'alloc_e')
            cost = float(sum(valid_q.loc[valid_q.family_cd == f, 'usd_per_unit'].iloc[0] * u for f, u in ub.items()))
            gained = base['firm_short_units'] - m['firm_short_units']
            rows_out.append({**base, **m, 'expedite': name, 'expedite_cost_usd': cost,
                             'firm_units_gained_upper_bound': round(gained, 1),
                             'usd_per_firm_unit_gained': round(cost / gained, 2) if gained > 0 else None})
df = pd.DataFrame(rows_out)
df.to_csv(OUT / 'q5_scenarios.csv', index=False)
summary = {'backend': SCIPY + '; pandas ' + pd.__version__ + ', CPU control for cuDF',
           'valid_quotes': valid_q[['doc', 'supplier', 'family_cd', 'units', 'usd_per_unit', 'valid_until']].to_dict('records'),
           'excluded_quotes': quotes[~quotes.valid_as_of][['doc', 'supplier', 'family_cd', 'valid_until']].to_dict('records'),
           'held_fixed': ['usable stock (q1)', 'firm due lines (q1)', 'priority set (P1 + in-force amendments)', 'forecast q4 ridge'],
           'table': df.to_dict('records')}
write_json('q5_summary.json', summary)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(df.drop(columns=['alloc_units']).to_string())
