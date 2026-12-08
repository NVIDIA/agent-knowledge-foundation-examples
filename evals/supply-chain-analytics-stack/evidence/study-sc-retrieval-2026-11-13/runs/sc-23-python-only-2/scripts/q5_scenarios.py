# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite? Current rule vs proposed LP on identical inputs per scenario.
Only quotes valid on the as-of date are modeled (q1_quotes.csv)."""
from alloc_lib import *

d = load_inputs()
asn = pd.read_csv(OUT / 'q1_asn_expected.csv')
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
valid = quotes[quotes.valid_as_of]
invalid = quotes[~quotes.valid_as_of]

SCEN = {
    'S0_base_revised': {'desc': 'Kestrel per KCL-2026-118 + R1 correction (HUB-CE-18); others per ASN; ETA <= 2026-11-01'},
    'S1_no_R1_recovery': {'no_r1': True, 'desc': 'R1 partial recovery at HUB-CE-18 does not materialise (back to KCL-2026-118 -40%)'},
    'S2_kestrel_50pct': {'kestrel_pct_of_original': 0.5, 'desc': 'Kestrel ships 50% of original ASN qty on every arriving ASN (incl. ASNs not in the notice)'},
    'S3_kestrel_50pct_slip': {'kestrel_pct_of_original': 0.5, 'kestrel_slip_from': '2026-11-01', 'desc': 'S2 plus Kestrel ASNs due 2026-11-01 slip past the receipt cutoff'},
}
rows, exp_rows, infos = [], [], {}
for name, sc in SCEN.items():
    sup = supply_table(asn, sc)
    base_cur = evaluate(d, equal_split(d, sup), 'current rule')
    alloc, info, _ = solve_lp(d, sup)
    base_lp = evaluate(d, alloc, 'proposed LP')
    infos[name] = info
    for r in (base_cur, base_lp):
        rows.append({'scenario': name, 'description': sc['desc'], 'arriving_units': int(sup.supply.sum()),
                     'kestrel_arriving_units': int(sup.merge(d[['item_id', 'family_cd']].drop_duplicates(), on='item_id').query("family_cd in ['FRAME','SENSOR']").supply.sum()),
                     'expedite': None, 'expedite_cost_usd': 0, **r})
    if name in ('S0_base_revised', 'S3_kestrel_50pct_slip'):
        for qt in valid.itertuples():
            ex = {'family': qt.family, 'units': int(qt.units), 'usd_per_unit': int(qt.usd_per_unit)}
            alloc_e, info_e, tab = solve_lp(d, sup, expedite=ex)
            r = evaluate(d, alloc_e, 'proposed LP + expedite')
            r_ref = base_lp
            cost = qt.units * qt.usd_per_unit
            gain_firm = r_ref['firm_short'] - r['firm_short']; gain_week = r['week_demand_covered'] - r_ref['week_demand_covered']
            rows.append({'scenario': name, 'description': sc['desc'], 'arriving_units': int(sup.supply.sum()) + int(info_e['expedite_units_used']),
                         'kestrel_arriving_units': None, 'expedite': f'{qt.doc} {qt.units} {qt.family} @ USD {qt.usd_per_unit}', 'expedite_cost_usd': int(cost), **r})
            exp_rows.append({'scenario': name, 'quote': qt.doc, 'supplier': qt._2 if False else quotes.loc[quotes.doc == qt.doc, 'from'].iloc[0], 'family': qt.family,
                             'units': int(qt.units), 'cost_usd': int(cost), 'units_placed': info_e['expedite_units_used'],
                             'firm_short_reduction_units': int(gain_firm), 'week_demand_coverage_gain_units': int(gain_week),
                             'usd_per_firm_unit_recovered': round(cost / gain_firm, 2) if gain_firm > 0 else None,
                             'hub_items_receiving': int(len(tab)) if tab is not None else 0,
                             'placement_top': tab.sort_values('expedite', ascending=False).head(10).to_dict('records') if tab is not None else []})
res_df = pd.DataFrame(rows)
res_df.drop(columns=['firm_short_by_family']).to_csv(OUT / 'q5_scenarios.csv', index=False)
res = {'backend': f'pandas {pd.__version__}, CPU control for cuDF; scipy {scipy.__version__} linprog(HiGHS), CPU control for cuOpt LP',
       'fixed_inputs': 'usable stock (q1_usable_stock.csv), firm due by 2026-11-02 incl. priority contracts (q1_firm_due_site_item.csv), forecast (q4_forecast.csv, hgb h1 / ridge h2), tier weights; only supply changes',
       'scenarios': SCEN, 'results': rows, 'expedite': exp_rows, 'lp_runs': infos,
       'quotes_excluded': invalid.to_dict('records'),
       'expedite_assumptions': ['quoted units are fungible across SKUs in the family and can be delivered to any hub before 2026-11-01 (quote says "before the need-by date")',
                                'Cobalt Manufacturing 2 and Ember Manufacturing 4 are not current sources in `sourcing`; qualification needs confirmation',
                                'no shortage penalty cost exists in the source, so cost-effectiveness is reported as USD per unit recovered, not a buy decision']}
write_json('q5_summary.json', res)
print(res_df[['scenario', 'policy', 'expedite', 'arriving_units', 'firm_short', 'firm_coverage_pct', 'priority_short', 'week_demand_coverage_pct', 'expedite_cost_usd']].to_string())
print(json.dumps(exp_rows, indent=1, default=str)[:3000])
