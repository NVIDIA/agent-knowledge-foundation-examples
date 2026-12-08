# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse-supply and expedite scenarios; proposed tiered policy vs current rules (REL plan shares scaled to arrivals)
on identical supply, stock, firm-order and forecast assumptions. Only quotes valid at as-of (2026-10-26) are used."""
import json
import numpy as np
import pandas as pd
from common import sql, OUT, backend, write_json, AS_OF
from alloc_lib import site_needs, build_allocation, evaluate, metrics, round_shares, current_plan

site = sql('select site_id, hub_id from dim_site'); item = sql('select item_id, family_cd from dim_item')
asn = pd.read_parquet(OUT / 'q1_asn_expected.parquet')
stock = pd.read_parquet(OUT / 'q1_usable_stock_site_item.parquet'); firm = pd.read_parquet(OUT / 'q1_firm_due_lines.parquet')
fc = pd.read_parquet(OUT / 'q4_forecast_site_item.parquet')
needs = site_needs(stock, firm, fc.rename(columns={'fcst_wk1': 'fcst'}))
prepos = fc[['site_id', 'item_id']].assign(w=fc.fcst_wk2)
_, pid = current_plan()
plan = sql('select site_id, item_id, qty_alloc from alloc_line where plan_id=?', (pid,)).merge(site, on='site_id')
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
valid_q = quotes[quotes.valid_until >= AS_OF]
excluded_q = quotes[quotes.valid_until < AS_OF]
kest = asn.sup_nm.eq('Kestrel Components Ltd')
listed = asn.qty_source.ne('asn table')
base_cut = 1 - asn.loc[kest & listed & asn.arrives_by_cutoff, 'qty_expected'].sum() / asn.loc[kest & listed & asn.arrives_by_cutoff, 'qty_ship'].sum()

def supply_for(sc):
    a = asn.copy(); q = a.qty_expected.astype(float)
    if sc.get('cut_unlisted_kestrel'):
        q = np.where(kest & ~listed, np.floor(a.qty_ship * (1 - base_cut)), q)
    if sc.get('kestrel_factor'):
        q = np.where(kest, np.floor(q * sc['kestrel_factor']), q)
    arrive = a.eta_dt <= sc.get('cutoff', '2026-11-01')
    a['qty'] = q
    return a.loc[arrive, ['hub_id', 'item_id', 'qty']]

def current_rules(sup, exp_hi=None):
    s = sup.groupby(['hub_id', 'item_id'], as_index=False).qty.sum()
    x = plan.merge(s, on=['hub_id', 'item_id'], how='left').fillna({'qty': 0})
    x['cap'] = np.minimum(x.qty, x.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum'))
    x = round_shares(x, ['hub_id', 'item_id'], 'qty_alloc', 'cap')
    out = x[['site_id', 'item_id', 'alloc']].rename(columns={'alloc': 'units'})
    if exp_hi is not None and len(exp_hi):   # same expedited units, same hub-items; plan shares, else firm-order shares
        w = plan[['site_id', 'item_id', 'hub_id', 'qty_alloc']].rename(columns={'qty_alloc': 'w'})
        fw = firm.groupby(['site_id', 'item_id', 'hub_id'], as_index=False).qty_ord.sum().rename(columns={'qty_ord': 'w'})
        e = exp_hi[['hub_id', 'item_id', 'expedite']]
        wp = w.merge(e, on=['hub_id', 'item_id'])
        wf = fw.merge(e[~e.set_index(['hub_id', 'item_id']).index.isin(wp.set_index(['hub_id', 'item_id']).index)], on=['hub_id', 'item_id'])
        d = round_shares(pd.concat([wp, wf]), ['hub_id', 'item_id'], 'w', 'expedite')
        out = pd.concat([out, d[['site_id', 'item_id', 'alloc']].rename(columns={'alloc': 'units'})]).groupby(['site_id', 'item_id'], as_index=False).units.sum()
    return out

catalog = [
    dict(id='S0_base', desc='Formal notice KCL-2026-118 + correction R1 (HUB-CE-18); unlisted Kestrel ASNs at ASN qty'),
    dict(id='S1_cut_extends', desc=f'Worse: cut also hits unlisted Kestrel ASNs (hubs 19-30) at the notice average cut {base_cut:.1%}', cut_unlisted_kestrel=True),
    dict(id='S2_deeper_cut', desc='Worse: S1 and all Kestrel arrivals a further 50% below notice', cut_unlisted_kestrel=True, kestrel_factor=0.5),
    dict(id='S3_late', desc='Worse: all 2026-11-01 ETAs slip past the receipt cut-off (S0 quantities)', cutoff='2026-10-31'),
]
for _, q in valid_q.iterrows():
    catalog.append(dict(id=f'E_{q.family}_on_S0', desc=f'S0 + valid quote {q.doc_id}: {q.units} {q.family} units @ USD {q.usd_per_unit} ({q.supplier})', quote=q.to_dict()))
    catalog.append(dict(id=f'E_{q.family}_on_S2', desc=f'S2 + valid quote {q.doc_id}', cut_unlisted_kestrel=True, kestrel_factor=0.5, quote=q.to_dict()))

rows, details = [], {}
for sc in catalog:
    sup = supply_for(sc)
    extra = None
    if 'quote' in sc:
        q = sc['quote']
        fam_items = item[item.family_cd == q['family']]
        el = needs.merge(site, on='site_id').merge(fam_items, on='item_id')[['hub_id', 'item_id']].drop_duplicates()
        extra = dict(eligible_keys=el, total=q['units'])
    alloc, hi, info = build_allocation(sup, needs, site, prepos_weight=prepos, extra=extra)
    exp_hi = hi[hi.expedite > 0] if extra else None
    cr = current_rules(sup, exp_hi)
    ev_p, ev_c = evaluate(alloc[['site_id', 'item_id', 'units']], needs, site, item), evaluate(cr, needs, site, item)
    for pol, ev, al in [('proposed_tiered', ev_p, alloc), ('current_rules', ev_c, cr)]:
        m = metrics(ev)
        m.update(scenario=sc['id'], policy=pol, arriving_units=int(sup.qty.sum()) + (int(hi.expedite.sum()) if extra else 0),
                 allocated_total=int(al.units.sum()), kestrel_arriving=int(sup.merge(item, on='item_id').query("family_cd in ['FRAME','SENSOR']").qty.sum()),
                 expedite_units=int(hi.expedite.sum()) if extra else 0,
                 expedite_cost_usd=int(hi.expedite.sum() * sc['quote']['usd_per_unit']) if extra else 0,
                 lp_status=info['status'], lp_vs_greedy_max_diff=info['max_abs_diff_lp_vs_greedy_units'], lp_max_cap_violation=info['max_capacity_violation'])
        rows.append(m)
    if extra:
        details[sc['id']] = hi[hi.expedite > 0][['hub_id', 'item_id', 'qty', 'need_prio', 'need_firm', 'need_fcst', 'expedite']].to_dict('records')[:50]
res = pd.DataFrame(rows)
cols = ['scenario', 'policy', 'arriving_units', 'kestrel_arriving', 'expedite_units', 'expedite_cost_usd', 'firm_short_units', 'firm_fill_pct', 'priority_short_units',
        'sites_with_firm_short', 'fcst_short_units', 'fcst_net_need_fill_pct', 'allocated_total', 'lp_status', 'lp_vs_greedy_max_diff']
res = res[cols + [c for c in res.columns if c not in cols]]
res.to_csv(OUT / 'q5_scenarios.csv', index=False)
# value of expedite = proposed metrics vs its own base, same policy
val = []
for sc in catalog:
    if 'quote' not in sc: continue
    ref = 'S0_base' if sc['id'].endswith('S0') else 'S2_deeper_cut'
    a = res[(res.scenario == sc['id']) & (res.policy == 'proposed_tiered')].iloc[0]; b = res[(res.scenario == ref) & (res.policy == 'proposed_tiered')].iloc[0]
    firm_gain = int(b.firm_short_units - a.firm_short_units); fc_gain = int(b.fcst_short_units - a.fcst_short_units)
    val.append(dict(scenario=sc['id'], vs=ref, quote=sc['quote']['doc_id'], family=sc['quote']['family'], cost_usd=int(a.expedite_cost_usd),
                    firm_units_recovered=firm_gain, fcst_units_recovered=fc_gain,
                    usd_per_service_unit=round(a.expedite_cost_usd / max(firm_gain + fc_gain, 1), 2)))
out = dict(backend=backend('cuDF') + '; ' + backend('cuOpt'), catalog=catalog, notice_average_cut=round(float(base_cut), 4),
           quotes_used=valid_q.to_dict('records'), quotes_excluded=[dict(r, reason='expired before as-of 2026-10-26') for r in excluded_q.to_dict('records')],
           fixed_inputs='usable stock (status 10, EA), firm due orders, contract priority (3 accounts), forecast wk1/wk2 (q4), sourcing hub per site; only supply changes',
           results=res.to_dict('records'), expedite_value=val, expedite_placements_sample=details)
write_json('q5_summary.json', out)
pd.set_option('display.width', 250)
print(res[cols].to_string()); print(pd.DataFrame(val).to_string())
