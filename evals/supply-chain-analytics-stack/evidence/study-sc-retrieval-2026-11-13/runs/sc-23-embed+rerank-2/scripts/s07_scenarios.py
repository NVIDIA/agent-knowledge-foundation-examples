# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse-supply / worse-demand / expedite scenarios. Each scenario is solved fresh with the proposed LP and
compared with the current equal-split rule on identical inputs. Only quotes valid on 2026-10-26 are used."""
import json
import numpy as np
import pandas as pd
from common import OUT, backend, write_json, AS_OF
from alloc_lib import needs, solve, equal_split, evaluate, TIERS

panel = pd.read_csv(OUT / 'q1_site_item_panel.csv')
fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')
fc_cols = ['site_id', 'item_id', 'fc_2026-11-02', 'fc_2026-11-09', 'fc_2026-11-16', 'fc_2026-11-23']
fsum = json.load(open(OUT / 'q4_forecast_summary.json'))
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
rv = pd.read_csv(OUT / 'supplier_revisions.csv')
quotes = pd.read_csv(OUT / 'expedite_quotes.csv')
valid = quotes[quotes.valid_until >= AS_OF]
rejected = quotes[quotes.valid_until < AS_OF]
POOL = {r.family: int(r.units) for r in valid.itertuples()}
PRICE = {r.family: float(r.usd_per_unit) for r in valid.itertuples()}
cut_ratio = rv.rev_118.sum() / rv.notice_orig.sum()


def supply_for(kind):
    a = asn.copy()
    if kind in ('wider_cut',):
        # hypothetical: R1 partial recovery does not materialise; the KCL-2026-118 cut ratio also hits Kestrel ASNs at the 12 hubs not in the notice
        r118 = a.asn_id.map(rv.set_index('asn_id').rev_118)
        a['qty_rev'] = np.where(r118.notna(), r118, a.qty_rev)
        other = (a.sup_id == 1) & r118.isna()
        a.loc[other, 'qty_rev'] = np.floor(a.loc[other, 'qty_ship'] * cut_ratio)
    cutoff = '2026-11-01'
    if kind == 'eta_slip':
        cutoff = '2026-10-30'  # hypothetical 2-day slip on every open ASN: eta 10-31 and 11-01 miss the cutoff
    a = a[a.eta_dt <= cutoff]
    return a.groupby(['hub_id', 'item_id'], as_index=False).qty_rev.sum().rename(columns={'qty_rev': 'S'})


SCEN = [
    dict(id='S0_base', supply='base', fc_mult=1.0, expedite=False, changes='none (formal revisions KCL-2026-118 + R1)'),
    dict(id='S1_wider_kestrel_cut', supply='wider_cut', fc_mult=1.0, expedite=False,
         changes=f'R1 recovery not realised (CE-18 at KCL-118 qty) and Kestrel ASNs at the 12 other hubs cut to {cut_ratio:.3f} of ASN'),
    dict(id='S2_two_day_slip', supply='eta_slip', fc_mult=1.0, expedite=False, changes='all open ASNs slip 2 days: eta 2026-10-31/11-01 miss cutoff'),
    dict(id='S3_demand_p90', supply='base', fc_mult=1 + fsum['upside_p90_relative_uplift'], expedite=False,
         changes=f"forecast x {1 + fsum['upside_p90_relative_uplift']:.4f} (backtest p90 under-forecast)"),
    dict(id='S4_base_expedite', supply='base', fc_mult=1.0, expedite=True, changes=f'base + valid expedite quotes {POOL}'),
    dict(id='S5_wider_cut_expedite', supply='wider_cut', fc_mult=1.0, expedite=True, changes=f'S1 + valid expedite quotes {POOL}'),
    dict(id='S6_slip_expedite', supply='eta_slip', fc_mult=1.0, expedite=True, changes=f'S2 + valid expedite quotes {POOL}'),
]
rows, details = [], {}
for sc in SCEN:
    sup = supply_for(sc['supply'])
    full = needs(panel, fc[fc_cols], sc['fc_mult'])
    pool = POOL if sc['expedite'] else None
    sol, info = solve(full, sup, pool, tag=sc['id'], out_dir=OUT if sc['id'] in ('S4_base_expedite',) else None)
    if sol is None:
        rows.append(dict(scenario=sc['id'], status='solver_failed', info=info)); continue
    full = full.merge(sol[['site_id', 'item_id', 'units', 'units_hub', 'units_exp']], on=['site_id', 'item_id'], how='left')
    full[['units', 'units_hub', 'units_exp']] = full[['units', 'units_hub', 'units_exp']].fillna(0).astype(int)
    # current rule on identical inputs; expedited units given to the same hub-items, then split equally (rule has no expedite step)
    sup_cur = sup.copy()
    if sc['expedite']:
        e = full[full.units_exp > 0].groupby(['hub_id', 'item_id'], as_index=False).units_exp.sum()
        sup_cur = sup_cur.merge(e, on=['hub_id', 'item_id'], how='outer').fillna(0)
        sup_cur['S'] = (sup_cur.S + sup_cur.units_exp).astype(int); sup_cur = sup_cur[['hub_id', 'item_id', 'S']]
    cur = equal_split(full, sup_cur).rename(columns={'units': 'units_cur'})
    full = full.merge(cur, on=['site_id', 'item_id'], how='left'); full['units_cur'] = full.units_cur.fillna(0).astype(int)
    ep, ec = evaluate(full, 'units', sc['fc_mult']), evaluate(full, 'units_cur', sc['fc_mult'])
    exp_used = info['exp_pool_used']
    cost = sum(exp_used.get(f, 0) * PRICE[f] for f in exp_used)
    exp_firm = full[full.units_exp > 0]
    exp_to_firm = int(np.minimum(exp_firm.units_exp, (exp_firm.firm_due - exp_firm.usable_ea - exp_firm.units_hub).clip(lower=0)).sum())
    by_fam = {}
    for fam, g in full.groupby('family_cd'):
        by_fam[fam] = dict(prop_firm_short=int((g.firm_due - np.minimum(g.firm_due, g.usable_ea + g.units)).sum()),
                           cur_firm_short=int((g.firm_due - np.minimum(g.firm_due, g.usable_ea + g.units_cur)).sum()))
    rows.append(dict(scenario=sc['id'], changes=sc['changes'], lp_status=info['message'], supply_units=int(sup.S.sum()),
                     lp_checks={k: info[k] for k in ('hub_pool_violations', 'exp_pool_violations', 'negative_units', 'max_fractional_part')},
                     tier_order_violations=info.get('tier_order_violations'),
                     proposed=ep, current_rule=ec,
                     firm_short_gain_units=ec['firm_short_units'] - ep['firm_short_units'],
                     expedite_used=exp_used, expedite_cost_usd=cost, expedite_units_to_firm_need=exp_to_firm,
                     usd_per_firm_unit=round(cost / exp_to_firm, 2) if exp_to_firm else None, by_family=by_fam))
    if sc['expedite']:
        full[full.units_exp > 0][['site_id', 'item_id', 'hub_id', 'family_cd', 'units_exp', 'firm_due', 'usable_ea', 'units_hub']] \
            .to_csv(OUT / f"q5_{sc['id']}_expedite_destinations.csv", index=False)
    print(sc['id'], ep['firm_short_units'], ec['firm_short_units'], ep['fcst_wk1_coverage'], ec['fcst_wk1_coverage'], exp_used, cost, exp_to_firm)

base = next(r for r in rows if r['scenario'] == 'S0_base')
for r in rows:
    if r.get('proposed'):
        r['delta_vs_S0_proposed_firm_short'] = r['proposed']['firm_short_units'] - base['proposed']['firm_short_units']
write_json('q5_scenarios.json', dict(
    backend=f"scipy HiGHS LP (CPU control for cuOpt); {backend()}",
    fixed_inputs='usable stock, firm due orders, priority accounts, forecast (except S3), LP weights, current-rule definition',
    quotes_valid=valid.to_dict('records'), quotes_rejected=[dict(r, reason=f"expired {r['valid_until']} before as-of {AS_OF}") for r in rejected.to_dict('records')],
    quote_assumptions=['quoted units can be any item of the family and delivered to any hub before 2026-11-02 (quotes do not specify item/hub) - needs confirmation',
                       'partial acceptance of a quote allowed - needs confirmation', 'no shortage penalty price exists in the data, so cost is reported per firm unit covered, not netted'],
    kestrel_cut_ratio_from_notice=round(float(cut_ratio), 4), scenarios=rows))
