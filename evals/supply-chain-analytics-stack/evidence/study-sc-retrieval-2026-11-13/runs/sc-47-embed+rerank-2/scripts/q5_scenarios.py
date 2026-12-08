# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse-supply and expedite scenarios; current rule vs proposed waterfall on identical inputs per scenario.
Only quotes valid on the as-of date (2026-10-26) are used."""
import json, re
import numpy as np
import pandas as pd
from common import OUT, DATA, AS_OF, ARRIVE_BY, sql, dump, to_csv
from alloc_core import demand_table, waterfall, equal_split_rule, evaluate

sites = sql('select site_id, hub_id from dim_site'); items = sql('select item_id, family_cd from dim_item')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv'); stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
fc = pd.read_csv(OUT / 'q4_forecast_wk20261102.csv')
sup = pd.read_csv(OUT / 'q1_supply_asn_revised.csv')
arr = sup[sup.arrives_by].copy()
d = demand_table(firm, stock, fc, sites)

# --- quotes: parse and validate against as-of date
quotes = []
for doc in ['DOC-01889', 'DOC-07509', 'DOC-05942']:
    t = (DATA / 'docs' / f'{doc}.md').read_text()
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d\d-\d\d)', t)
    frm = re.search(r'From: (.*)', t).group(1); dt = re.search(r'Date: (.*)', t).group(1)
    fam = {'sensor': 'SENSOR', 'frame': 'FRAME', 'drive': 'DRIVE'}[m.group(2)]
    quotes.append({'doc': doc, 'from': frm, 'date': dt, 'family_cd': fam, 'units': int(m.group(1)), 'usd_per_unit': int(m.group(3)),
                   'valid_until': m.group(4), 'valid_on_as_of': m.group(4) >= AS_OF})
valid = [q for q in quotes if q['valid_on_as_of']]


def supply_of(df):
    return df.groupby(['hub_id', 'item_id'], as_index=False).qty.sum()


base = arr.assign(qty=arr.qty_expected)
s1 = arr.assign(qty=np.where(arr.qty_source.str.contains('R1'), arr.qty_118, arr.qty_expected))   # R1 recovery fails
kes_unrev = (arr.sup_id == 1) & (arr.qty_source == 'ASN (no revision notice)')
s2 = base.assign(qty=np.where(kes_unrev, np.floor(base.qty * 2 / 3), base.qty))                      # informal "a third short" spreads
s3 = s1.assign(qty=np.where(kes_unrev, np.floor(s1.qty * 2 / 3), s1.qty))


def expedite_adds(dd, quotes_used):
    """Place expedite units on firm net shortfalls left by the proposed base allocation: priority first, then earliest due."""
    wf = waterfall(dd, supply_of(base))
    firm_t = wf.firm_prio + wf.firm_other
    wf['short'] = (firm_t - np.minimum(firm_t, wf.usable_ea + wf.units)).astype(int)
    due = firm.groupby(['site_id', 'item_id']).req_dt.min().rename('first_due').reset_index()
    wf = wf.merge(due, how='left').merge(items)
    rows = []
    for q in quotes_used:
        c = wf[(wf.family_cd == q['family_cd']) & (wf.short > 0)].copy()
        c['prio_short'] = c.firm_prio > 0
        c = c.sort_values(['prio_short', 'first_due', 'short', 'site_id'], ascending=[False, True, False, True])
        left = q['units']
        for r in c.itertuples():
            if left <= 0:
                break
            u = min(left, r.short); left -= u
            rows.append({'doc': q['doc'], 'site_id': r.site_id, 'hub_id': r.hub_id, 'item_id': r.item_id, 'family_cd': q['family_cd'],
                         'units': int(u), 'priority_contract': bool(r.prio_short), 'first_due': r.first_due})
    return pd.DataFrame(rows)


exp = expedite_adds(d, valid)
to_csv(exp, 'q5_expedite_placement.csv')
exp_supply = exp.groupby(['hub_id', 'item_id'], as_index=False).units.sum().rename(columns={'units': 'qty'})
scen = {
    'S0_base (KCL-2026-118 + R1)': supply_of(base),
    'S1_R1_recovery_fails (HUB-CE-18 back to 60%)': supply_of(s1),
    'S2_unrevised_Kestrel_arrivals_cut_1/3 (hypothetical, informal email)': supply_of(s2),
    'S3_S1+S2 combined': supply_of(s3),
    'S4_stress_no_Kestrel_receipts_by_11-01 (bound)': supply_of(base.assign(qty=np.where(base.sup_id == 1, 0, base.qty))),
    'E1_base + valid expedites (frame 445, drive 365)': pd.concat([supply_of(base), exp_supply]).groupby(['hub_id', 'item_id'], as_index=False).qty.sum(),
}
rows = []
fam_rows = []
for name, s in scen.items():
    for lab, fn in [('current_rule', equal_split_rule), ('proposed', waterfall)]:
        r = fn(d, s)
        e = evaluate(r, lab); e['scenario'] = name; e['supply_units'] = int(s.qty.sum())
        rows.append(e)
        rf = r.merge(items)
        ft = rf.firm_prio + rf.firm_other
        rf['cov'] = np.minimum(ft, rf.usable_ea + rf.units); rf['ft'] = ft
        for f, gg in rf.groupby('family_cd'):
            fam_rows.append({'scenario': name, 'policy': lab, 'family_cd': f, 'firm': int(gg.ft.sum()), 'firm_covered': int(gg['cov'].sum()),
                             'units': int(gg.units.sum())})
res = pd.DataFrame(rows)[['scenario', 'policy', 'supply_units', 'units_allocated', 'firm_units', 'firm_covered', 'firm_fill', 'firm_short_units',
                          'firm_short_site_items', 'prio_units', 'prio_covered', 'fcst_need_units', 'fcst_need_covered', 'fcst_fill']]
to_csv(res, 'q5_scenario_comparison.csv'); to_csv(pd.DataFrame(fam_rows), 'q5_scenario_by_family.csv')
cost = sum(q['units'] * q['usd_per_unit'] for q in valid)
b0 = res[(res.scenario.str.startswith('S0')) & (res.policy == 'proposed')].iloc[0]
e1 = res[(res.scenario.str.startswith('E1')) & (res.policy == 'proposed')].iloc[0]
dump('q5_scenarios_summary.json', {
    'quotes': quotes, 'quotes_used': [q['doc'] for q in valid], 'expedite_cost_usd': cost,
    'expedite_firm_units_gained_proposed': int(e1.firm_covered - b0.firm_covered),
    'expedite_priority_units_gained_proposed': int(e1.prio_covered - b0.prio_covered),
    'usd_per_firm_unit_gained': round(cost / max(1, e1.firm_covered - b0.firm_covered), 2),
    'scenario_definitions': {
        'S0': 'ASN eta<=2026-11-01; KCL-2026-118 quantities; R1 quantities for HUB-CE-18', 'S1': 'as S0 but HUB-CE-18 at KCL-2026-118 (60%) quantities',
        'S2': 'as S0 and Kestrel ASNs with no revision (hubs 19-30 + eta 11-01) cut to 2/3 per informal email DOC-05746 (not binding)',
        'S3': 'S1 and S2 together', 'S4': 'stress bound: no Kestrel (sup 1) receipts by 2026-11-01', 'E1': 'S0 plus valid expedite quotes placed on firm net shortfalls (priority first, then earliest due)'},
    'held_fixed': 'usable stock, firm due orders, priority customers, forecast wk 2026-11-02, eligible sites, no transfers',
    'results': res.to_dict('records')})
pd.set_option('display.width', 250)
print(json.dumps(quotes, indent=0)); print(res.drop(columns=['fcst_need_units']).to_string()); print(exp.groupby(['doc', 'priority_contract']).units.sum())
