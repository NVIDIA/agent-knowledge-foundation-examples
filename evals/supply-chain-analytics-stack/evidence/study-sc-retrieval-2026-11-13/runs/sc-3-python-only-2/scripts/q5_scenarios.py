# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse-supply scenarios and expedite options; proposed policy vs current rule on identical assumptions."""
import json
import numpy as np
import pandas as pd
from common import *
from alloc_core import *

d = load_core()
fc = pd.read_csv(OUT / 'q4_forecast_wk20261102.csv')
needs = build_needs(d, fc)
asn = d['asn'].copy()
rel = d['alloc']
site_hub = d['site'][['site_id', 'hub_id']]
fam = d['item'][['item_id', 'family_cd']]
k = asn.sup_id == DISRUPTED_SUP

def supply_of(qcol, mask=None):
    a = asn[asn.arrives_by] if mask is None else asn[asn.arrives_by & mask]
    return a.groupby(['hub_id', 'item_id'], as_index=False)[qcol].sum().rename(columns={qcol: 'S'})

# --- scenario supply definitions (each changes only what is stated)
asn['q_base'] = asn.qty_expected
asn['q_worse1'] = asn.qty_expected
asn.loc[asn.qty_corr.notna(), 'q_worse1'] = asn.qty_notice           # R1 partial recovery at HUB-CE-18 fails
unrev = k & asn.qty_revised.isna()
asn.loc[unrev, 'q_worse1'] = np.floor(asn.qty_ship * 0.6)              # unrevised Kestrel ASNs (incl. ETA 11-01) also cut 40%
asn['q_worse2'] = asn.q_worse1
asn.loc[k, 'q_worse2'] = np.floor(asn.q_worse1 * 0.75)                 # a further 25% Kestrel shortfall
late_mask = ~(k & (asn.eta_dt >= '2026-10-31'))                        # worse3: Kestrel ETA 10-31/11-01 slip past need-by
scen = {
    'base_revised': (supply_of('q_base'), 'notice DOC-02102 + correction DOC-02619; unrevised ASNs at ASN qty'),
    'worse1_no_recovery_all_cut40': (supply_of('q_worse1'), 'R1 recovery at HUB-CE-18 fails (back to notice qty); unrevised Kestrel ASNs arriving by 11-01 cut 40%'),
    'worse2_further_25pct': (supply_of('q_worse2'), 'worse1 and Kestrel arrivals a further 25% lower (~55% total cut)'),
    'worse3_late_kestrel': (supply_of('q_base', late_mask), 'base qty but Kestrel ETA 2026-10-31/11-01 ASNs miss the need-by'),
}
q2 = pd.read_csv(OUT / 'q2_plan_lines.csv')

def current_rule(sup):
    a = rel.merge(site_hub).merge(sup, on=['hub_id', 'item_id'])
    a['units'] = largest_remainder(a, ['hub_id', 'item_id'], 'qty_alloc', 'S')
    return a[['site_id', 'item_id', 'units']]

rows, alloc_store = [], {}
for name, (sup, desc) in scen.items():
    long, hi, diag = solve_lp(needs, sup)
    prop, held = integerize(long, hi, needs, rel, sup)
    alloc_store[name] = prop
    cur = current_rule(sup)
    for pol, a in [('proposed_tiered_LP', prop), ('current_rule_REL_pro_rata', cur)]:
        kp = kpis(evaluate(needs, a))
        kf = {}
        ev = evaluate(needs, a).merge(fam)
        for f in ['FRAME', 'SENSOR']:
            e = ev[ev.family_cd == f]
            kf[f'{f}_firm_short'] = float((e.short_priority + e.short_other).sum()); kf[f'{f}_fcst_cover'] = float(1 - e.fcst_gap.sum() / e.qty_fcst.sum())
        rows.append({'scenario': name, 'policy': pol, 'description': desc, 'supply_units': int(sup.S.sum()),
                     'kestrel_supply_units': int(sup.merge(fam).query("family_cd in ['FRAME','SENSOR']").S.sum()),
                     'lp_status': diag['message'] if pol.startswith('proposed') else 'n/a (rule)', 'lp_feasible_check': diag['primal_feasible_check'],
                     **kp, **kf})
res = pd.DataFrame(rows)

# --- expedite options on top of base (only quotes valid as of 2026-10-26)
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
base_prop = alloc_store['base_revised']
ev0 = evaluate(needs, base_prop)
exp_rows = []
for q in quotes.itertuples():
    if not q.valid_as_of:
        exp_rows.append({'quote': q.doc_id, 'family': q.family, 'status': f'EXCLUDED: expired {q.valid_until} (before as-of {AS_OF})'}); continue
    # residual needs of this family after the base proposal, any hub (assumption: quoted units can be routed to any hub/SKU)
    r = ev0.merge(fam).query('family_cd == @q.family').copy()
    r['N1'] = r.short_priority; r['N2'] = r.short_other; r['N3'] = np.ceil(r.fcst_gap)
    pool = r[['site_id', 'item_id', 'N1', 'N2', 'N3']].assign(hub_id=0)
    sup = pd.DataFrame({'hub_id': [0], 'item_id': [0], 'S': [q.units]})
    pool['item_id_real'] = pool.item_id; pool['item_id'] = 0      # one pooled 'item' so units can go to any SKU of the family
    pool['site_id'] = np.arange(len(pool))
    long, hi, diag = solve_lp(pool, sup)
    t = long.groupby('tier').y.sum()
    # current-rule comparator: restore REL lines lost to the cut, pro rata, for this family
    lost = q2.merge(fam).query('family_cd == @q.family').assign(lost=lambda x: x.qty_alloc - x.alloc_rel_scaled)
    lost = lost[lost.lost > 0].copy()
    if len(lost):
        lost['g'] = 0; lost['T'] = q.units
        lost['units'] = largest_remainder(lost, ['g'], 'lost', 'T')
        add = lost[['site_id', 'item_id', 'units']]
    else:
        add = pd.DataFrame(columns=['site_id', 'item_id', 'units'])
    base_cur = current_rule(scen['base_revised'][0])
    cur_plus = pd.concat([base_cur, add]).groupby(['site_id', 'item_id'], as_index=False).units.sum()
    k0, k1 = kpis(evaluate(needs, base_cur)), kpis(evaluate(needs, cur_plus))
    exp_rows.append({'quote': q.doc_id, 'family': q.family, 'supplier': q.supplier, 'units': q.units, 'usd_per_unit': q.usd_per_unit,
                     'cost_usd': q.units * q.usd_per_unit, 'status': 'valid until ' + q.valid_until,
                     'supplier_in_sourcing_for_family': bool(q.supplier_in_sourcing_for_family),
                     'family_residual_priority_short': float(r.N1.sum()), 'family_residual_other_short': float(r.N2.sum()),
                     'proposed_priority_units_covered': float(t.get(1, 0)), 'proposed_other_firm_units_covered': float(t.get(2, 0)),
                     'proposed_advisory_units_covered': float(t.get(3, 0)),
                     'usd_per_firm_unit_covered_proposed': q.units * q.usd_per_unit / max(t.get(1, 0) + t.get(2, 0), 1e-9),
                     'current_rule_firm_units_covered': float((k0['priority_short_units'] + k0['other_short_units']) - (k1['priority_short_units'] + k1['other_short_units'])),
                     'current_rule_priority_units_covered': float(k0['priority_short_units'] - k1['priority_short_units']),
                     'lp_status': diag['message']})
exp = pd.DataFrame(exp_rows)

# --- context: could late ASNs or lateral stock cover the structural firm gap? (information only, not in allocation)
gap = ev0[(ev0.short_priority + ev0.short_other) > 0][['site_id', 'item_id', 'hub_id', 'short_priority', 'short_other']]
late = asn[~asn.arrives_by].groupby(['hub_id', 'item_id'], as_index=False).agg(late_qty=('qty_expected', 'sum'), first_late_eta=('eta_dt', 'min'))
gap = gap.merge(late, on=['hub_id', 'item_id'], how='left')
ctx = {'structural_firm_gap_units': float((gap.short_priority + gap.short_other).sum()),
       'of_which_priority': float(gap.short_priority.sum()),
       'gap_units_with_a_late_asn_at_hub': float((gap.short_priority + gap.short_other)[gap.late_qty.notna()].sum()),
       'late_eta_distribution': gap.first_late_eta.value_counts().sort_index().to_dict()}
write_csv('q5_scenarios.csv', res)
write_csv('q5_expedite.csv', exp)
write_csv('q5_structural_gap.csv', gap)
write_json('q5_summary.json', {'scenarios': res.to_dict('records'), 'expedite': exp.to_dict('records'), 'structural_gap_context': ctx,
                               'fixed_across_scenarios': 'usable stock, firm due orders, priority list, forecast (q4), tier policy, arrive-by 2026-11-01'})
pd.set_option('display.width', 250)
print(res[['scenario', 'policy', 'supply_units', 'kestrel_supply_units', 'priority_short_units', 'other_short_units', 'firm_fill', 'advisory_fcst_cover', 'FRAME_fcst_cover', 'SENSOR_fcst_cover']].to_string())
print(exp.T.to_string()); print(ctx)
