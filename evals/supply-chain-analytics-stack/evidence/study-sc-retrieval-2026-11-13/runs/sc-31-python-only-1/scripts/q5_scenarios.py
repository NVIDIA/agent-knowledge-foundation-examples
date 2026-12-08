# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse-supply and expedite scenarios; proposed tiered rule vs current rule (REL plan v3 shares scaled pro rata),
both evaluated on identical supply assumptions. Only quotes valid as of 2026-10-26 are used."""
import json
import numpy as np
import pandas as pd
from common import sql, OUT, AS_OF, write_json, write_csv, fill_lines, coverage_summary, waterfall_allocate, build_needs
from q4_allocate import load_candidates

cand, fl = load_candidates()
sup = pd.read_csv(OUT / 'q1_asn_supply.csv')
site = sql('select site_id, hub_id from dim_site')
item = sql('select item_id, family_cd from dim_item')
plan = sql('select site_id, item_id, qty_alloc from alloc_line where plan_id=(select plan_id from alloc_plan where status_cd="REL" order by version desc limit 1)').merge(site, on='site_id')
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
valid_q = quotes[quotes.valid_as_of]
stock = cand.set_index(['site_id', 'item_id']).usable_ea

# ---------- supply scenarios (all per ASN, then cutoff) ----------
def supply_case(name):
    s = sup.copy()
    q = s.revised_qty.astype(float)
    kes = s.sup_id == 1
    if name in ('S1_worse', 'S2_severe', 'S4_worse_plus_expedite'):
        # R1 recovery at HUB-CE-18 does not materialise (fall back to KCL-2026-118 quantities)
        q = np.where(s.r1_qty.notna(), s.notice_qty, q)
        # Kestrel ASNs due 2026-11-01 not covered by the notice are cut like the noticed ones (60% of ASN)
        q = np.where(kes & s.notice_qty.isna(), np.round(s.qty_ship * 0.6), q)
    if name == 'S2_severe':
        q = np.where(kes, np.round(s.qty_ship * 0.45), q)          # deeper cut: 45% of original on all Kestrel ASNs
        s = s.assign(arrives_by_cutoff=s.eta_dt <= '2026-10-31')    # 2026-11-01 receipts slip past the cutoff (all suppliers)
    s = s.assign(q=q)
    return s[s.arrives_by_cutoff].groupby(['hub_id', 'item_id']).q.sum()

def expedite_lines(base_alloc):
    """Place valid quote units where firm need remains uncovered after the base proposal (P1 first, then largest gap).
    ASSUMPTION pending supplier confirmation: quoted units can be any item of the family, shipped to the needed hub."""
    c = build_needs(cand).set_index(['site_id', 'item_id'])
    got = base_alloc.reindex(c.index).fillna(0)
    gap_p1 = (c.t1_p1_firm - got).clip(lower=0)
    gap_all = (c.t1_p1_firm + c.t2_other_firm - got).clip(lower=0)
    g = pd.DataFrame({'gap_p1': gap_p1, 'gap_all': gap_all}).join(c[['hub_id', 'family_cd']]).reset_index()
    rows = []
    for q in valid_q.itertuples():
        d = g[(g.family_cd == q.family_cd) & (g.gap_all > 0)].sort_values(['gap_p1', 'gap_all'], ascending=False)
        left = q.units
        for r in d.itertuples():
            take = min(left, r.gap_all)
            if take <= 0: break
            rows.append({'doc': q.doc, 'site_id': r.site_id, 'item_id': r.item_id, 'hub_id': r.hub_id, 'family_cd': q.family_cd, 'units': take,
                         'usd': take * q.usd_per_unit})
            left -= take
        if left > 0:
            rows.append({'doc': q.doc, 'site_id': None, 'item_id': None, 'hub_id': None, 'family_cd': q.family_cd, 'units': left, 'usd': left * q.usd_per_unit,
                         'note': 'no remaining firm gap in family; not needed'})
    return pd.DataFrame(rows)

def current_rule(supply):
    p = plan.copy()
    tot = p.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    av = supply.reindex(pd.MultiIndex.from_frame(p[['hub_id', 'item_id']])).fillna(0).to_numpy()
    p['units'] = np.floor(p.qty_alloc * np.minimum(1, av / tot)).astype(int)  # never above plan qty; surplus stays at hub
    return p.set_index(['site_id', 'item_id']).units

def evaluate(alloc, supply, extra_cost=0.0):
    f = fill_lines(fl, stock.add(alloc, fill_value=0))
    cov = coverage_summary(f)
    c = build_needs(cand).set_index(['site_id', 'item_id'])
    got = alloc.reindex(c.index).fillna(0)
    to_fc = (got - c.t1_p1_firm - c.t2_other_firm).clip(lower=0)
    covered = np.minimum(c.stock_after_firm + to_fc, c.forecast)
    kf = c.family_cd.isin(['FRAME', 'SENSOR'])
    return {'supply_units': int(supply.sum()), 'allocated_units': int(alloc.sum()),
            'firm_unit_fill_pct': cov['all_firm']['unit_fill_pct'], 'firm_units_short': cov['all_firm']['units_short'],
            'p1_unit_fill_pct': cov['priority']['unit_fill_pct'], 'p1_units_short': cov['priority']['units_short'],
            'p1_lines_full_pct': cov['priority']['line_fill_pct'],
            'forecast_coverage_pct': round(100 * covered.sum() / c.forecast.sum(), 2),
            'forecast_coverage_frame_sensor_pct': round(100 * covered[kf].sum() / c.forecast[kf].sum(), 2),
            'expedite_cost_usd': extra_cost}

results, exp_records = [], {}
base_supply = supply_case('S0_base')
base_prop, _ = waterfall_allocate(cand, base_supply)
base_alloc = base_prop.set_index(['site_id', 'item_id']).units
exp = expedite_lines(base_alloc)
write_csv('q5_expedite_placement.csv', exp)
exp_used = exp[exp.site_id.notna()]
for name in ['S0_base', 'S1_worse', 'S2_severe', 'S3_base_plus_expedite', 'S4_worse_plus_expedite']:
    s = supply_case(name if 'expedite' not in name else ('S1_worse' if 'worse' in name else 'S0_base'))
    cost = 0.0
    if 'expedite' in name:
        if 'worse' in name:
            prop_w, _ = waterfall_allocate(cand, s)
            e = expedite_lines(prop_w.set_index(['site_id', 'item_id']).units)
            e = e[e.site_id.notna()]
        else:
            e = exp_used
        add = e.groupby(['hub_id', 'item_id']).units.sum()
        add.index = pd.MultiIndex.from_arrays([add.index.get_level_values(0).astype(int), add.index.get_level_values(1).astype(int)])
        s = s.add(add, fill_value=0)
        cost = float(e.usd.sum())
        exp_records[name] = {'units': int(e.units.sum()), 'usd': cost, 'by_doc': e.groupby('doc').units.sum().to_dict()}
    prop, held = waterfall_allocate(cand, s)
    pa = prop.set_index(['site_id', 'item_id']).units
    for rule, a in [('proposed_tiered', pa), ('current_rel_plan_prorata', current_rule(s))]:
        r = evaluate(a, s, cost)
        results.append({'scenario': name, 'rule': rule, **r})
res = pd.DataFrame(results)
write_csv('q5_scenario_results.csv', res)
base_p = res[(res.scenario == 'S0_base') & (res.rule == 'proposed_tiered')].iloc[0]
for name in ['S3_base_plus_expedite', 'S4_worse_plus_expedite']:
    ref = res[(res.scenario == ('S0_base' if name.startswith('S3') else 'S1_worse')) & (res.rule == 'proposed_tiered')].iloc[0]
    row = res[(res.scenario == name) & (res.rule == 'proposed_tiered')].iloc[0]
    gain = ref.firm_units_short - row.firm_units_short
    exp_records[name]['firm_units_gained'] = int(gain)
    exp_records[name]['p1_units_gained'] = int(ref.p1_units_short - row.p1_units_short)
    exp_records[name]['usd_per_firm_unit_gained'] = round(row.expedite_cost_usd / gain, 2) if gain else None
write_json('q5_summary.json', {
    'as_of': AS_OF,
    'quotes': quotes.to_dict('records'),
    'quotes_used': valid_q.doc.tolist(), 'quotes_excluded': quotes[~quotes.valid_as_of][['doc', 'valid_until']].to_dict('records'),
    'scenario_definitions': {
        'S0_base': 'KCL-2026-118 + R1 revised quantities; other ASNs as recorded; receipts by 2026-11-01',
        'S1_worse': 'R1 recovery at HUB-CE-18 fails (back to KCL-2026-118 qty); Kestrel 2026-11-01 ASNs not in the notice also cut to 60%',
        'S2_severe': 'all Kestrel ASNs at 45% of original; 2026-11-01 receipts (all suppliers) slip past cutoff',
        'S3_base_plus_expedite': 'S0 + valid quotes (DOC-02556 Cobalt FRAME 344 @ USD18, DOC-05578 Ember DRIVE 749 @ USD31) placed on uncovered firm need',
        'S4_worse_plus_expedite': 'S1 + same valid quotes',
    },
    'fixed_inputs': 'usable stock (status 10, CS->EA), firm due lines (R/STD, req<=2026-11-02), priority set, q4 forecast; current rule = REL v3 shares scaled pro rata, never above plan qty',
    'expedite': exp_records,
    'results': res.to_dict('records'),
})
print(res.to_string())
print(json.dumps(exp_records, indent=1))
