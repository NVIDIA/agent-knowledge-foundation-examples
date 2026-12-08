# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite? Proposed LP policy vs current rules on identical assumptions per
scenario. Only quotes valid on the as-of date are used. LP: SciPy HiGHS (CPU control for cuOpt)."""
from common import *
from alloc_lib import build_needs, solve, evaluate, current_rules

firm = load('q1_firm_due_lines.parquet')
usable = load('q1_usable_stock.parquet')
fcst = load('q4_forecast_wk1102.parquet')
asn = load('q1_asn_revised.parquet')
needs = load('q4_needs.parquet')
quotes = load('q1_expedite_quotes.csv')
site = q('select s.site_id, s.hub_id, h.hub_cd from dim_site s join dim_hub h using(hub_id)')
rel = q('select a.site_id, a.item_id, s.hub_id, a.qty_alloc from alloc_line a join dim_site s using(site_id) '
        'join alloc_plan p using(plan_id) where p.status_cd = "REL" and p.version = (select max(version) from alloc_plan where status_cd = "REL")')

valid = quotes[quotes.valid_as_of]
expedite = [{'family': r.family, 'units': int(r.units), 'usd_per_unit': float(r.usd_per_unit), 'doc_id': r.doc_id,
             'supplier': r.supplier} for r in valid.itertuples()]
excluded = quotes[~quotes.valid_as_of][['doc_id', 'supplier', 'family', 'units', 'usd_per_unit', 'valid_until']].to_dict('records')


def supply_for(scn):
    a = asn.copy()
    a['q'] = a.qty_expected
    if scn in ('worse_kestrel_all_hubs', 'worse_kestrel_plus_slip'):
        k = a.sup_id == 1
        a.loc[k, 'q'] = np.floor(a.loc[k, 'qty_ship'] * 0.6)   # notice ratio extended; HUB-CE-18 recovery not realised
    arrive = a.eta_dt <= RECEIPT_CUTOFF
    if scn == 'worse_kestrel_plus_slip':
        arrive = a.eta_dt < RECEIPT_CUTOFF                         # ETA-2026-11-01 ASNs slip one day past cut-off
    return a[arrive].groupby(['hub_id', 'item_id'], as_index=False).q.sum().rename(columns={'q': 'supply'})


SCN = {'base': 'revised ASN (notice + correction), ETA <= 11-01',
       'worse_kestrel_all_hubs': 'Kestrel ASNs at all 30 hubs at 60% of original (notice ratio), HUB-CE-18 recovery (80%) not realised',
       'worse_kestrel_plus_slip': 'as worse_kestrel_all_hubs, plus every ASN due 2026-11-01 slips past the cut-off'}
rows, solves = [], []
for scn, desc in SCN.items():
    sup = supply_for(scn)
    for exp_on in (False, True):
        tag = f'{scn}{"_expedite" if exp_on else ""}'
        alloc, ex, st = solve(needs, sup, expedite=expedite if exp_on else None, tag=f'q5_{tag}', save_arrays=True)
        st['scenario'] = tag; solves.append(st)
        if alloc is None:
            rows.append({'scenario': tag, 'policy': 'proposed (LP)', 'status': 'solver failed'}); continue
        sup_eff = sup.copy()
        exp_units, exp_cost = 0, 0.0
        if ex is not None and len(ex):
            add = ex.groupby(['hub_id', 'item_id'], as_index=False).e.sum()
            add['e'] = np.floor(add.e + 1e-6)
            sup_eff = sup_eff.merge(add, on=['hub_id', 'item_id'], how='outer').fillna(0)
            sup_eff['supply'] = sup_eff.supply + sup_eff.e
            price = {e['family']: e['usd_per_unit'] for e in expedite}
            exp_units = int(add.e.sum())
            exp_cost = float(sum(price[f] * u for f, u in ex.assign(e=np.floor(ex.e + 1e-6)).groupby('family_cd').e.sum().items()))
            ex.assign(scenario=tag, backend=backend() + '; ' + st['solver']).to_csv(OUT / f'q5_expedite_placement_{tag}.csv', index=False)
        cur = current_rules(rel, sup_eff, needs)
        for pol, al in (('current rules', cur), ('proposed (LP)', alloc)):
            tot, _ = evaluate(needs, al, pol)
            rows.append({'scenario': tag, 'scenario_desc': desc + (' + valid expedite quotes' if exp_on else ''),
                         'policy': pol, 'supply_units': float(sup_eff.supply.sum()), 'expedite_units': exp_units,
                         'expedite_cost_usd': exp_cost, **{k: v for k, v in tot.items() if k != 'label'}})
res = pd.DataFrame(rows)
save(res, 'q5_scenarios.csv', fixed_inputs='usable stock, firm due orders, P1 list, forecasts identical in every case',
     excluded_quotes=excluded)

# marginal value of expedite: firm / P1 units closed per scenario under the proposed policy
mv = []
for scn in SCN:
    a = res[(res.scenario == scn) & (res.policy == 'proposed (LP)')].iloc[0]
    b = res[(res.scenario == f'{scn}_expedite') & (res.policy == 'proposed (LP)')].iloc[0]
    closed = a.firm_short - b.firm_short
    mv.append({'scenario': scn, 'expedite_units': int(b.expedite_units), 'cost_usd': b.expedite_cost_usd,
               'firm_units_closed': closed, 'p1_units_closed': a.p1_short - b.p1_short,
               'usd_per_firm_unit_closed': b.expedite_cost_usd / closed if closed > 0 else None})
mv = pd.DataFrame(mv)
save(mv, 'q5_expedite_value.csv')

# lateral transfer opportunity (information only: no lane, cost or permission data in the source)
nd = needs.copy()
nd['surplus'] = (nd.usable_ea - nd.firm_due - nd.fcst_used).clip(lower=0)
short = nd[(nd.n1 + nd.n2) > 0]
base_alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
short = short.merge(base_alloc, on=['site_id', 'item_id'], how='left').fillna({'units': 0})
short['rem'] = (short.n1 + short.n2 - short.units).clip(lower=0)
sib = nd.groupby(['hub_id', 'item_id']).surplus.sum().rename('hub_surplus').reset_index()
short = short.merge(sib, on=['hub_id', 'item_id'], how='left')
short['transferable'] = np.minimum(short.rem, short.hub_surplus.fillna(0))
xfer = {'firm_short_after_proposal': float(short.rem.sum()),
        'coverable_by_same_hub_sibling_surplus': float(short.transferable.sum()),
        'p1_part': float(np.minimum(short.n1 - np.minimum(short.units, short.n1), short.transferable).clip(lower=0).sum()),
        'definition': 'sibling surplus = usable stock - firm due - wk 11-02 forecast, same hub and item; not costed, not authorised'}

out = {'scenarios': SCN, 'valid_quotes_used': expedite, 'quotes_excluded': excluded, 'solves': solves,
       'results': res.to_dict('records'), 'expedite_value': mv.to_dict('records'), 'lateral_transfer_opportunity': xfer}
write_json('q5_summary.json', out)
cols = ['scenario', 'policy', 'supply_units', 'expedite_units', 'expedite_cost_usd', 'p1_short', 'firm_short', 'firm_fill',
        'fcst_fill_after_firm', 'sites_firm_short', 'sites_p1_short']
print(res[cols].to_string()); print(mv.to_string()); print(xfer)
print(pd.DataFrame(solves)[['scenario', 'status', 'message', 'check_supply_ok', 'check_need_ok']].to_string())
