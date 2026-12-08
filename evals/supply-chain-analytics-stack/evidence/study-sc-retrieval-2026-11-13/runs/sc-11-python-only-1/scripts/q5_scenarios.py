# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: downside supply/demand scenarios and expedite options; proposed rule vs today's equal-split rule on identical inputs."""
import numpy as np
import pandas as pd
from common import *
from alloc_lib import TIERS, needs, tiered_allocate, equal_split, evaluate

base = pd.read_csv(OUT / 'q1_site_item_base.csv')
fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')[['site_id', 'item_id', 'fcst_plan', 'fcst_plan_p90']]
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
plan = pd.read_csv(OUT / 'q2_current_plan_site_item.csv')[['site_id', 'item_id', 'alloc_rel_plan']]
q1 = json.loads((OUT / 'q1_summary.json').read_text())
quotes = [q for q in q1['expedite_quotes'] if q['valid_as_of']]
rejected = [q for q in q1['expedite_quotes'] if not q['valid_as_of']]
d0 = base.merge(fc, on=['site_id', 'item_id'], how='left').fillna({'fcst_plan': 0, 'fcst_plan_p90': 0})
plan_keys = plan[plan.alloc_rel_plan > 0][['site_id', 'item_id']].merge(base[['site_id', 'item_id', 'hub_id']])

arr = asn[asn.arrives_by_cutoff].copy()
k_unrev = (arr.sup_id == KESTREL_SUP_ID) & arr.qty_notice.isna()
supply_defs = {
    'S0_base_revised': arr.qty_revised,
    'S1_correction_fails_CE18_at_60pct': arr.qty_notice_only,
    'S2_cut_extends_to_unnoticed_kestrel_hubs_19_30': np.where(k_unrev, np.floor(arr.qty_ship * 0.6), arr.qty_revised),
    'S3_S1_plus_S2_all_kestrel_at_60pct': np.where(k_unrev, np.floor(arr.qty_ship * 0.6), arr.qty_notice_only),
}


def supply_of(name):
    s = arr.assign(supply=np.asarray(supply_defs[name], dtype=float)).groupby(['hub_id', 'item_id']).supply.sum().reset_index()
    return s


def run(sup, fcst_col='fcst_plan', expedite=None):
    d = d0.copy(); d['fcst_plan'] = d[fcst_col]
    d = needs(d)
    if expedite is not None:
        sup = pd.concat([sup, expedite[['hub_id', 'item_id', 'supply']]]).groupby(['hub_id', 'item_id']).supply.sum().reset_index()
    el = d.merge(sup, on=['hub_id', 'item_id'])
    prop = tiered_allocate(el, 'supply')
    rp = d.merge(prop[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    # today's rule: equal split over the REL plan's sites; hub-items with no plan lines (only expedite) -> equal split over sites carrying the item
    keys = pd.concat([plan_keys, d[['site_id', 'item_id', 'hub_id']].merge(sup[['hub_id', 'item_id']]).merge(plan_keys[['hub_id', 'item_id']].drop_duplicates(), how='left', indicator=True).query('_merge=="left_only"').drop(columns='_merge')])
    cur = equal_split(keys.merge(sup, on=['hub_id', 'item_id']), 'supply')
    rc = d.merge(cur[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    return rp, rc, sup


def place_expedite(rp, quotes):
    """Place quoted units on the hub-items (of the quoted family) with remaining firm shortfall after the proposed allocation:
    priority shortfall first, then other firm shortfall, largest hub-item shortfall first. Buy only what covers firm shortfall."""
    avail = rp.usable_stock + rp.units
    rp = rp.assign(short_p=(rp.firm_due_priority - avail).clip(lower=0), short_all=(rp.firm_due - avail).clip(lower=0))
    rows = []
    for q in quotes:
        fam = q['family'].upper()
        hi = rp[rp.family_cd == fam].groupby(['hub_id', 'item_id'])[['short_p', 'short_all']].sum().reset_index()
        hi = hi[hi.short_all > 0].sort_values(['short_p', 'short_all'], ascending=False)
        left = q['units']
        for r in hi.itertuples():
            if left <= 0: break
            u = min(left, int(r.short_all)); left -= u
            rows.append({'hub_id': r.hub_id, 'item_id': r.item_id, 'supply': u, 'quote_doc': q['doc'], 'family': fam})
    return pd.DataFrame(rows)


results, exp_detail = [], []
cases = [('S0_base_revised', 'fcst_plan'), ('S1_correction_fails_CE18_at_60pct', 'fcst_plan'), ('S2_cut_extends_to_unnoticed_kestrel_hubs_19_30', 'fcst_plan'),
         ('S3_S1_plus_S2_all_kestrel_at_60pct', 'fcst_plan'), ('S0_base_revised', 'fcst_plan_p90'), ('S3_S1_plus_S2_all_kestrel_at_60pct', 'fcst_plan_p90')]
for sname, fcol in cases:
    sup = supply_of(sname)
    rp, rc, _ = run(sup, fcol)
    tag = f'{sname}|demand={fcol}'
    results.append({'scenario': tag, 'expedite': 'none', 'rule': 'proposed_tiered', 'supply_units': float(sup.supply.sum()), **evaluate(rp)})
    results.append({'scenario': tag, 'expedite': 'none', 'rule': 'current_equal_split', 'supply_units': float(sup.supply.sum()), **evaluate(rc)})
    if fcol == 'fcst_plan' and sname in ('S0_base_revised', 'S3_S1_plus_S2_all_kestrel_at_60pct'):
        ex = place_expedite(rp, quotes)
        cost = float(ex.supply.sum() * 18) if len(ex) else 0.0
        cost = float(sum(ex[ex.quote_doc == q['doc']].supply.sum() * q['usd_per_unit'] for q in quotes)) if len(ex) else 0.0
        rpe, rce, supe = run(sup, fcol, ex)
        for rule, r in (('proposed_tiered', rpe), ('current_equal_split', rce)):
            results.append({'scenario': tag, 'expedite': '+valid quotes (frame DOC-03113, drive DOC-04612)', 'rule': rule, 'supply_units': float(supe.supply.sum()),
                            'expedite_units': float(ex.supply.sum()), 'expedite_cost_usd': cost, **evaluate(r)})
        ex['scenario'] = tag; exp_detail.append(ex)

res = pd.DataFrame(results)
base_firm = res[(res.expedite == 'none')][['scenario', 'rule', 'firm_covered']]
res = res.merge(base_firm.rename(columns={'firm_covered': 'firm_covered_no_expedite'}), on=['scenario', 'rule'], how='left')
res['expedite_firm_units_gained'] = np.where(res.expedite != 'none', res.firm_covered - res.firm_covered_no_expedite, np.nan)
res['usd_per_firm_unit_gained'] = res.expedite_cost_usd / res.expedite_firm_units_gained
write_csv(res, 'q5_scenarios.csv')
ex = pd.concat(exp_detail); write_csv(ex, 'q5_expedite_placement.csv')
summ = {'fixed_inputs': 'usable stock (status 10, EA), firm due R/STD<=2026-11-02, priority = master P1 + in-force amendments, REL plan v3 site lists, receipt cutoff 2026-11-01, history forecast (q4)',
        'scenarios': {k: 'see name' for k in supply_defs}, 'valid_quotes': quotes, 'rejected_quotes': [{**q, 'reason': 'expired before as-of 2026-10-26'} for q in rejected],
        'expedite_placement_rule': 'hub-items of quoted family with remaining firm shortfall after proposed allocation, priority first; only units that cover firm shortfall are bought',
        'expedite_placement': ex.groupby(['scenario', 'quote_doc', 'family']).agg(hub_items=('item_id', 'size'), units=('supply', 'sum')).reset_index().to_dict('records'),
        'results': res.to_dict('records')}
write_json('q5_summary.json', summ)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(res[['scenario', 'expedite', 'rule', 'supply_units', 'firm_fill', 'firm_short_units', 'priority_fill', 'contract_priority_fill', 'fcst_fill', 'expedite_units', 'expedite_cost_usd', 'expedite_firm_units_gained']].to_string())
print(summ['expedite_placement'])
