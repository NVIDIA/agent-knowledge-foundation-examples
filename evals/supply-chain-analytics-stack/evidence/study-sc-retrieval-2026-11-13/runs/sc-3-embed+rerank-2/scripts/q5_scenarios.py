# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: stress and expedite scenarios. Each scenario is built fresh and evaluated under BOTH the proposed LP rule and the
current equal-split rule on identical supply/demand/stock inputs. Quotes: only those valid on the as-of date (2026-10-26)."""
import json
import numpy as np, pandas as pd
from common import *
from alloc_lib import solve_lp, equal_split, metrics
from q4_allocate import load_site_items

si0 = load_site_items()
asn = pd.read_csv(OUT / 'q1_expected_supply_asn.csv')
kes = asn[asn.sup_id == KESTREL].copy()
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
valid = quotes[quotes.valid_as_of]
frame_q = valid[valid.family_cd == 'FRAME'].iloc[0]


def supply_of(df, col='qty_expected', window=ARRIVE_BY):
    return df[df.eta_dt <= window].groupby(['hub_id', 'item_id'])[col].sum()


notice_hubs = set(kes[kes.qty_notice.notna()].hub_id)
s_fail = kes.copy(); s_fail['q'] = s_fail.qty_notice.fillna(s_fail.qty_ship)                      # R1 recovery at HUB-CE-18 does not happen
s_deep = kes.copy(); s_deep['q'] = np.where(s_deep.hub_id.isin(notice_hubs), np.floor(s_deep.qty_ship * 0.5), s_deep.qty_expected)  # 50% cut at all notice hubs
s_late = kes.copy(); s_late['q'] = s_late.qty_expected; s_late.loc[s_late.eta_dt >= '2026-10-31', 'eta_dt'] = '2026-11-08'   # last two in-window days slip
si_hi = si0.copy(); si_hi['week_demand'] = np.maximum(si_hi.firm_due, si_hi.fcst_p80_wk_2026_10_26)
exp = {'family': 'FRAME', 'units': int(frame_q.units), 'usd': float(frame_q.usd_per_unit)}

SCEN = {
    'S0_base_revised': dict(si=si0, supply=supply_of(kes), desc='binding notice KCL-2026-118 + correction R1; ETA <= 2026-11-01; model forecast'),
    'S1_CE18_recovery_fails': dict(si=si0, supply=s_fail[s_fail.eta_dt <= ARRIVE_BY].groupby(['hub_id', 'item_id']).q.sum(), desc='HUB-CE-18 stays at KCL-2026-118 quantities (-40%) instead of R1 (-20%)'),
    'S2_deeper_cut_50pct': dict(si=si0, supply=s_deep[s_deep.eta_dt <= ARRIVE_BY].groupby(['hub_id', 'item_id']).q.sum(), desc='assumption: all 18 notice hubs receive 50% of original ASN (worse than -40%/-20%)'),
    'S3_late_slip': dict(si=si0, supply=s_late[s_late.eta_dt <= ARRIVE_BY].groupby(['hub_id', 'item_id']).q.sum(), desc='assumption: Kestrel ASNs due 2026-10-31/11-01 miss the window'),
    'S4_demand_P80': dict(si=si_hi, supply=supply_of(kes), desc='base supply; week demand at forecast P80 (holdout residual quantile)'),
    'E1_expedite_FRAME_base': dict(si=si0, supply=supply_of(kes), expedite=exp, desc=f'base + {frame_q.doc} quote: {frame_q.units} FRAME at USD {frame_q.usd_per_unit}, valid to {frame_q.valid_until}; LP places units by hub-item'),
    'E2_expedite_FRAME_deeper_cut': dict(si=si0, supply=SCEN_DEEP if (SCEN_DEEP := s_deep[s_deep.eta_dt <= ARRIVE_BY].groupby(['hub_id', 'item_id']).q.sum()) is not None else None, expedite=exp, desc='S2 + FRAME expedite'),
}
rows, place = [], {}
for name, sc in SCEN.items():
    prop, info, e = solve_lp(sc['si'], sc['supply'], expedite=sc.get('expedite'))
    sup_eff = prop.groupby(['hub_id', 'item_id']).supply.first()  # includes any expedite units
    cur = equal_split(sc['si'], sup_eff)
    for rule, df in (('proposed_lp', prop), ('current_equal_split', cur)):
        m = metrics(df); m.update({'scenario': name, 'rule': rule, 'supply_units': int(sup_eff.sum()), 'lp_status': info['message'] if rule == 'proposed_lp' else None,
                                   'expedite_units': int(round(e.sum())) if sc.get('expedite') else 0,
                                   'expedite_usd': round(float(round(e.sum()) * sc['expedite']['usd']), 2) if sc.get('expedite') else 0.0,
                                   'description': sc['desc']})
        rows.append(m)
    if sc.get('expedite'):
        ex = prop[prop.expedite_units_hub_item > 0].groupby(['hub_cd', 'item_id']).expedite_units_hub_item.first().reset_index()
        place[name] = ex.to_dict('records')
res = pd.DataFrame(rows)
base = res[res.scenario == 'S0_base_revised'].set_index('rule')
for col in ('firm_short', 'wk1_short', 'priority_firm_short'):
    res[f'{col}_vs_S0_same_rule'] = res.apply(lambda r: r[col] - base.loc[r.rule, col], axis=1)
save(res, 'q5_scenarios.csv')
# expedite value: change vs its parent scenario under the proposed rule
val = {}
for e_name, parent in (('E1_expedite_FRAME_base', 'S0_base_revised'), ('E2_expedite_FRAME_deeper_cut', 'S2_deeper_cut_50pct')):
    a = res[(res.scenario == e_name) & (res.rule == 'proposed_lp')].iloc[0]; b = res[(res.scenario == parent) & (res.rule == 'proposed_lp')].iloc[0]
    val[e_name] = {'parent': parent, 'usd': a.expedite_usd, 'units': int(a.expedite_units),
                   'priority_short_reduction': b.priority_firm_short - a.priority_firm_short,
                   'firm_short_reduction': b.firm_short - a.firm_short, 'wk1_short_reduction': round(b.wk1_short - a.wk1_short, 1),
                   'usd_per_firm_unit_recovered': round(a.expedite_usd / max(b.firm_short - a.firm_short, 1e-9), 2)}
out = {'backend': f'{backend()}; scipy HiGHS LP, CPU control for cuOpt',
       'quotes_used': valid.to_dict('records'), 'quotes_excluded': quotes[~quotes.valid_as_of].to_dict('records'),
       'quote_scope_note': 'DRIVE quote (DOC-02167) is valid but DRIVE is not supplied by Kestrel and is not part of this allocation; not modelled.',
       'fixed_inputs': 'usable stock (status 10, EA), firm due orders R/STD req<=2026-11-02, priority contracts in effect, forecast from q4_forecast, carrying-site set',
       'results': res.to_dict('records'), 'expedite_value': val, 'expedite_placement': place}
write_json(out, 'q5_summary.json')
pd.set_option('display.width', 250)
print(res[['scenario', 'rule', 'supply_units', 'priority_firm_short', 'firm_short', 'firm_fill', 'wk1_short', 'wk1_fill', 'sites_firm_short', 'sites_wk1_short', 'expedite_units', 'expedite_usd']].to_string())
print(json.dumps(val, indent=1, default=str)); print(json.dumps(place, default=str)[:1500])
