# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: supply-downside and expedite scenarios; proposed rule vs current rule (REL plan pro rata) on identical inputs."""
import json
import numpy as np
import pandas as pd
from alloc_lib import needs, allocate, outcome, summarize
from common import q, dump, backend, OUT, AS_OF, NEED_BY

si = pd.read_csv(OUT / 'site_item_base.csv')
firm = pd.read_csv(OUT / 'firm_due_lines.csv')
fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')
facts = json.load(open(OUT / 'doc_facts.json'))
pri = [p['cust_id'] for p in facts['priority'] if p['effective'] <= NEED_BY]
asn = pd.read_csv(OUT / 'asn_expected.csv')
plan = pd.read_csv(OUT / 'q2_current_plan_lines.csv')[['site_id', 'item_id', 'qty_alloc']]
site = q('select site_id, hub_id from dim_site')
plan = plan.merge(site, on='site_id')
d0 = needs(si, pri, firm, fc)

# ---- quote validity (as of 2026-10-26; must deliver before need-by and still be valid)
quotes = pd.DataFrame(facts['quotes'])
quotes['valid_as_of'] = quotes.valid_until >= AS_OF
quotes['reason'] = np.where(quotes.valid_as_of, 'valid', 'expired ' + quotes.valid_until)

def supply(scn):
    a = asn.copy()
    k = a.sup_id == 1
    q_ = a.qty_expected.astype(float)
    if scn == 'S1_correction_fails':        # HUB-CE-18 reverts to notice quantities
        q_ = np.where(a.qty_corr.notna(), a.qty_notice, q_)
    if scn == 'S2_further_25pct_cut':       # Kestrel delivers 75% of revised quantities
        q_ = np.where(k, np.floor(q_ * 0.75), q_)
    if scn == 'S3_late_kestrel_slip':       # Kestrel ASNs due 10-31/11-01 slip past the window
        q_ = np.where(k & (a.eta_dt >= '2026-10-31'), 0, q_)
    a['supply'] = q_
    w = a[a.arrives_in_window]
    return w.groupby(['hub_id', 'item_id'], as_index=False).supply.sum()

def current_rule(arr):
    p = plan.merge(arr, on=['hub_id', 'item_id'], how='left').fillna({'supply': 0})
    tot = p.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    p['x_cur'] = np.floor(p.qty_alloc * np.minimum(1, p.supply / tot))   # pro rata to the released plan, never above plan
    return p[['site_id', 'item_id', 'x_cur']]

def expedite(d, fam, units):
    """allocate expedite units of a family to unmet firm need (priority first), assumption: deliverable to any hub / item in family."""
    o = d.copy()
    avail = o.usable + o.x
    o['un1'] = (o.prio_due - avail).clip(lower=0)
    o['un2'] = (o.firm_due - avail).clip(lower=0) - o.un1
    o['un3'] = np.where(o.history_supported, (o.demand_wk - (avail - o.firm_due).clip(lower=0)).clip(lower=0), 0)
    m = o.family_cd == fam
    left = float(units); add = np.zeros(len(o))
    for k in ['un1', 'un2', 'un3']:
        need = np.where(m, o[k], 0)
        T = need.sum()
        if T <= 0 or left <= 0: continue
        take = min(left, T); raw = need * take / T; base = np.floor(raw)
        extra = int(round(take - base.sum())); rem = raw - base
        if extra > 0: base[np.argsort(-rem, kind='stable')[:extra]] += 1
        add += base; left -= base.sum()
    o['x'] = o.x + add
    return o, int(add.sum())

scen = ['S0_base_revised', 'S1_correction_fails', 'S2_further_25pct_cut', 'S3_late_kestrel_slip']
rows, fams = [], []
for s in scen:
    arr = supply(s)
    a = allocate(d0, arr)
    full = d0.merge(a[['site_id', 'item_id', 'x']], on=['site_id', 'item_id'], how='left').fillna({'x': 0})
    full = full.merge(current_rule(arr), on=['site_id', 'item_id'], how='left').fillna({'x_cur': 0})
    assert abs(a.x.sum() - arr.merge(a[['hub_id', 'item_id']].drop_duplicates()).supply.sum()) < 1
    variants = {'current_rule': outcome(full, 'x_cur'), 'proposed': outcome(full, 'x')}
    cost = {'current_rule': 0, 'proposed': 0}
    for _, qt in quotes[quotes.valid_as_of].iterrows():
        e, used = expedite(full, qt.family, qt.units)
        variants[f'proposed+expedite_{qt.family}'] = outcome(e, 'x'); cost[f'proposed+expedite_{qt.family}'] = used * qt.usd_per_unit
    e = full
    tot_cost = 0
    for _, qt in quotes[quotes.valid_as_of].iterrows():
        e, used = expedite(e, qt.family, qt.units); tot_cost += used * qt.usd_per_unit
    variants['proposed+expedite_all_valid'] = outcome(e, 'x'); cost['proposed+expedite_all_valid'] = tot_cost
    for v, o in variants.items():
        rows.append({'scenario': s, 'policy': v, 'arriving_units': float(arr.supply.sum()), 'expedite_cost_usd': cost[v],  **summarize(o)})
        for f, g in o.groupby('family_cd'):
            fams.append({'scenario': s, 'policy': v, 'family_cd': f, **summarize(g)})
res = pd.DataFrame(rows)
res['firm_units_gained_vs_proposed'] = res.firm_cov_units - res.groupby('scenario').firm_cov_units.transform(lambda x: x[res.loc[x.index, 'policy'] == 'proposed'].iloc[0])
res['usd_per_firm_unit_gained'] = np.where(res.firm_units_gained_vs_proposed > 0, res.expedite_cost_usd / res.firm_units_gained_vs_proposed, np.nan)
res.to_csv(OUT / 'q5_scenarios.csv', index=False)
pd.DataFrame(fams).to_csv(OUT / 'q5_scenarios_by_family.csv', index=False)
out = {'backend': backend() + '; allocation engine verified against SciPy HiGHS in q4b (CPU control for cuOpt)',
       'scenarios': {'S0_base_revised': 'DOC-04067 notice + DOC-05188 correction (HUB-CE-18)',
                     'S1_correction_fails': 'HUB-CE-18 back to DOC-04067 quantities (-40%)',
                     'S2_further_25pct_cut': 'Kestrel delivers 75% of revised quantities (hypothetical stress)',
                     'S3_late_kestrel_slip': 'Kestrel ASNs with eta 2026-10-31/11-01 arrive after the window (hypothetical stress)'},
       'held_fixed': 'usable stock, firm due lines, active priority customers (1151, 3683), history forecast for wk 2026-11-02, non-Kestrel ASNs',
       'current_rule': 'REL plan v3 (plan_id 2) scaled pro rata to scenario arrivals per hub-item, floor-rounded; hub-items outside the plan stay unallocated',
       'quotes': quotes[['doc', 'from', 'family', 'units', 'usd_per_unit', 'valid_until', 'valid_as_of', 'reason']].to_dict('records'),
       'expedite_assumption': 'quoted units can be delivered to any hub and any item of the family before 2026-11-02 (quotes do not name hub/item: pending confirmation); placed on unmet priority, then firm, then forecast need',
       'results': res.to_dict('records')}
dump('q5_summary.json', out)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(res[['scenario', 'policy', 'arriving_units', 'expedite_cost_usd', 'priority_cov_pct', 'firm_cov_pct', 'firm_short_units', 'fcst_cov_pct', 'fcst_short_units', 'firm_units_gained_vs_proposed', 'usd_per_firm_unit_gained']])
