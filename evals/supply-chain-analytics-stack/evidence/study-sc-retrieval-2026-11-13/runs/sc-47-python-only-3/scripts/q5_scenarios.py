# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse supply and paid expedite, comparing the current rule (equal split) and the proposed waterfall on
identical inputs. Only valid quotes are used (as-of 2026-10-26): frame (DOC-07509, valid to 11-05) and drive
(DOC-05942, valid to 11-05). The sensor quote (DOC-01889) expired 2026-10-25 and is excluded."""
import numpy as np
import pandas as pd

from alloc_lib import current_rule, evaluate, load_base, lp_certificate, supply_by_hub_item, waterfall, weighted_obj
from common import OUT, backend, write_json

d = load_base()
asn0 = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
CE18 = 18
KES = asn0.sup_id == 1
NOT_IN_NOTICE = KES & (asn0.rev_source == 'asn table')


def scen(name):
    a = asn0.copy()
    if name in ('S1_R1_recovery_fails', 'S3_combined'):
        m = a.qty_r1.notna()
        a.loc[m, 'qty_rev'] = a.loc[m, 'qty_notice'].astype(int)
    if name in ('S2_cut_extends_hubs19_30', 'S3_combined'):
        a.loc[NOT_IN_NOTICE, 'qty_rev'] = np.round(a.loc[NOT_IN_NOTICE, 'qty_ship'] * 0.6).astype(int)
    if name == 'S3_combined':
        a.loc[KES & (a.eta_dt == '2026-11-01'), 'by_cutoff'] = False
    if name == 'S4_no_kestrel_by_cutoff':
        a.loc[KES, 'by_cutoff'] = False
    return a


def with_expedite(sup, base_eval_df, family, units):
    """Assumption (pending confirmation): quote delivers `units` of `family` to ONE hub, item mix flexible.
    Choose the hub with the largest residual firm shortfall in that family; spread across its items by shortfall."""
    e = base_eval_df[(base_eval_df.family_cd == family) & (base_eval_df.short_firm > 0) & base_eval_df.carried].copy()
    e['short_prio'] = e.firm_prio_ea - e.covered_prio
    e['score'] = e.short_firm + 1000 * e.short_prio          # same priority ordering as the allocation policy
    hi = e.groupby(['hub_id', 'item_id'])[['short_firm', 'short_prio', 'score']].sum().reset_index()
    hub = hi.groupby('hub_id').score.sum().idxmax()
    h = hi[hi.hub_id == hub].sort_values(['short_prio', 'short_firm'], ascending=False)
    left, add = units, []
    for r in h.itertuples():
        t = int(min(left, r.short_firm)); left -= t
        if t:
            add.append((r.hub_id, r.item_id, t))
        if left == 0:
            break
    if left and add:   # any excess goes to the largest-shortfall item
        hh, ii, t = add[0]; add[0] = (hh, ii, t + left)
    add = pd.DataFrame(add, columns=['hub_id', 'item_id', 'supply'])
    s2 = pd.concat([sup, add]).groupby(['hub_id', 'item_id'], as_index=False).supply.sum()
    return s2, dict(hub_id=int(hub), items=len(add), units=int(add.supply.sum()), hub_residual_family_short=int(h.short_firm.sum()))


quotes = {'frame': dict(doc='DOC-07509', supplier='Cobalt Supply 2', family='FRAME', units=445, usd_per_unit=24, valid_to='2026-11-05', valid=True),
          'drive': dict(doc='DOC-05942', supplier='Ember Manufacturing 4', family='DRIVE', units=365, usd_per_unit=24, valid_to='2026-11-05', valid=True),
          'sensor': dict(doc='DOC-01889', supplier='Delta Industries 3', family='SENSOR', units=328, usd_per_unit=31, valid_to='2026-10-25', valid=False)}

rows, lp_rows = [], []
base_eval_by_rule = {}
for sc in ['S0_base_formal_notices', 'S1_R1_recovery_fails', 'S2_cut_extends_hubs19_30', 'S3_combined', 'S4_no_kestrel_by_cutoff']:
    a = scen(sc)
    sup = supply_by_hub_item(a, 'qty_rev')
    kes_sup = int(a[a.by_cutoff & (a.sup_id == 1)].qty_rev.sum())
    variants = [('none', sup, None)]
    for rule_name, fn in [('current_equal_split', current_rule), ('proposed_waterfall', waterfall)]:
        al = fn(d, sup)
        ev, e = evaluate(d, al)
        base_eval_by_rule[(sc, rule_name)] = e
        kes_short = int(e[e.family_cd.isin(['FRAME', 'SENSOR'])].short_firm.sum())
        rows.append(dict(scenario=sc, expedite='none', rule=rule_name, kestrel_supply_by_cutoff=kes_sup, cost_usd=0,
                         kestrel_family_firm_short=kes_short, **ev))
        if rule_name == 'proposed_waterfall':
            lp, _ = lp_certificate(al)
            lp_rows.append(dict(scenario=sc, expedite='none', lp_status=lp['status'], lp_obj=lp['objective'], waterfall_obj=weighted_obj(al, al.units.values)))
    # expedite on top (valid quotes only), assumptions identical across rules
    for qn in ('frame', 'drive'):
        qd = quotes[qn]
        sup_x, info = with_expedite(sup, base_eval_by_rule[(sc, 'proposed_waterfall')], qd['family'], qd['units'])
        for rule_name, fn in [('current_equal_split', current_rule), ('proposed_waterfall', waterfall)]:
            al = fn(d, sup_x)
            ev, e = evaluate(d, al)
            kes_short = int(e[e.family_cd.isin(['FRAME', 'SENSOR'])].short_firm.sum())
            rows.append(dict(scenario=sc, expedite=f"{qn} {qd['units']} @ USD {qd['usd_per_unit']} to hub {info['hub_id']}", rule=rule_name,
                             kestrel_supply_by_cutoff=kes_sup, cost_usd=qd['units'] * qd['usd_per_unit'],
                             kestrel_family_firm_short=kes_short, **ev))
        if sc in ('S0_base_formal_notices', 'S3_combined'):
            al = waterfall(d, sup_x); lp, _ = lp_certificate(al)
            lp_rows.append(dict(scenario=sc, expedite=qn, lp_status=lp['status'], lp_obj=lp['objective'], waterfall_obj=weighted_obj(al, al.units.values)))

r = pd.DataFrame(rows)
base = r[r.expedite == 'none'].set_index(['scenario', 'rule']).firm_covered
r['firm_units_gained_vs_no_expedite'] = r.apply(lambda x: x.firm_covered - base[(x.scenario, x.rule)], axis=1)
r['usd_per_firm_unit_gained'] = np.where(r.firm_units_gained_vs_no_expedite > 0, r.cost_usd / r.firm_units_gained_vs_no_expedite.where(r.firm_units_gained_vs_no_expedite > 0, 1), np.nan)
r.to_csv(OUT / 'q5_scenarios.csv', index=False)
write_json('q5_scenarios.json', dict(
    backend=backend(solver='scipy linprog(method="highs"), CPU control for cuOpt'),
    scenarios={'S0_base_formal_notices': 'KCL-2026-118 + R1; Kestrel ASNs not in the notice (hubs 19-30) at ASN qty',
               'S1_R1_recovery_fails': 'HUB-CE-18 back to KCL-2026-118 quantities (R1 partial recovery not realized)',
               'S2_cut_extends_hubs19_30': 'the 40% cut also hits the Kestrel ASNs the notice does not list (hubs 19-30)',
               'S3_combined': 'S1 + S2 + Kestrel ETA 2026-11-01 receipts slip past the receipt cutoff',
               'S4_no_kestrel_by_cutoff': 'stress: no Kestrel receipts by cutoff'},
    held_fixed='usable stock (status 10, EA), firm due orders, contract-priority list, forecast fcst_used, carried site set, non-Kestrel ASNs',
    quotes=quotes, expedite_assumption='quote does not name hub or item: modeled as delivered to ONE hub (largest residual firm shortfall of that family under the proposed rule in the same scenario), item mix flexible; units arrive by cutoff as quoted',
    lp_certificates=lp_rows, results=r.to_dict('records')))
pd.set_option('display.width', 250)
print(r[['scenario', 'expedite', 'rule', 'kestrel_supply_by_cutoff', 'firm_covered', 'firm_short', 'firm_fill', 'kestrel_family_firm_short', 'prio_covered', 'fcst_covered_after_firm', 'firm_units_gained_vs_no_expedite', 'usd_per_firm_unit_gained']].to_string())
print(pd.DataFrame(lp_rows))
