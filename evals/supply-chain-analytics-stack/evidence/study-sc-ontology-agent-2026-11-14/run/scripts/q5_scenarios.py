# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: stress scenarios and expedite, current rule vs proposed rule on identical inputs.
Scenarios (assumptions, not supplier statements):
  S0 base          ASN revised by KCL-2026-118 and R1 (what Q4 used)
  S1 R1 fails      HUB-CE-18 falls back to the KCL-2026-118 quantities (the partial recovery does not happen)
  S2 deeper cut    every Kestrel ASN arriving by the cutoff at 50% of its original ASN quantity
  S3 S2 + slip     as S2 and every ASN with ETA 2026-11-01 (all suppliers) slips one day, past the cutoff
Expedite: only quotes valid on the as-of date 2026-10-26 (DOC-01531 FRAME 517 @ USD 40, DOC-02167 DRIVE 660 @ USD 24;
DOC-04007 SENSOR expired 2026-10-25 and is excluded). MILP on SciPy HiGHS (CPU control for cuOpt MILP):
maximise weighted firm units covered from residual firm shortfall after the proposed allocation
(contract-amendment P1 = 100, master P1 = 10, other firm = 1); variant A delivers to any hub, variant B one hub
per quote (binary hub choice). Arrays saved to outputs/q5_milp_*.npz for cuOpt."""
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from alloc_lib import KEY, current_rule, evaluate, propose
from common import OUT, backend, load, save_csv, save_json

BK = backend('cuDF')
BKLP = f'SciPy {scipy.__version__} milp(HiGHS), CPU control for cuOpt MILP'
supply = pd.read_csv(OUT / 'q1_supply_asn.csv')
dem = pd.read_csv(OUT / 'q4_demand_site_item.csv')
plan_sites = pd.read_csv(OUT / 'q2_current_plan_lines.csv')[['site_id', 'hub_id', 'item_id']]
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
lines = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
hub = load('dim_hub')
hubcd = dict(zip(hub.hub_id, hub.hub_cd))
CE18 = hub.loc[hub.hub_cd == 'HUB-CE-18', 'hub_id'].iloc[0]


def scenario(name):
    s = supply.copy()
    if name in ('S1 R1 fails',):
        notice = s.qty_source.eq('KCL-2026-118-R1 (DOC-02619)')
        # fall back to the KCL-2026-118 quantity, re-read from the q1 parse
        import re
        from common import DOCS
        txt = (DOCS / 'DOC-02102.md').read_text()
        nq = {int(a): int(t) for a, t in re.findall(r'- ASN (\d+) \(HUB-CE-18, item [A-Z\-0-9]+\): \d+ -> (\d+)', txt)}
        s.loc[notice, 'qty_expected'] = s.loc[notice, 'asn_id'].map(nq)
    if name.startswith(('S2', 'S3')):
        k = s.kestrel & s.arrives_by_cutoff
        s.loc[k, 'qty_expected'] = (s.loc[k, 'qty_ship'] * 0.5).round().astype(int)
    if name.startswith('S3'):
        s.loc[s.eta_dt == '2026-11-01', 'arrives_by_cutoff'] = False
    return s[s.arrives_by_cutoff].groupby(KEY).qty_expected.sum().rename('avail').reset_index()


rows, prop_by_s = [], {}
for name in ['S0 base', 'S1 R1 fails', 'S2 deeper cut (Kestrel 50%)', 'S3 S2 + 11-01 ETAs slip']:
    arr = scenario(name)
    d, held = propose(arr, dem)
    prop_by_s[name] = d
    a_prop = d.loc[d.alloc > 0, ['site_id', 'item_id', 'alloc']]
    cur, cur_held = current_rule(arr, plan_sites)
    for rule, al, hd in [('proposed', a_prop, held.held.sum()), ('current', cur, cur_held.held.sum())]:
        r = {'scenario': name, 'rule': rule, 'arrivals': int(arr.avail.sum()), 'held_at_hub': int(hd)}
        r.update(evaluate(dem, al))
        kd = dem[dem.family_cd.isin(['FRAME', 'SENSOR'])]
        r.update({f'kestrel_{k}': v for k, v in evaluate(kd, al).items() if k in ('firm_fill_pct', 'p1_fill_pct',
                                                                                  'forecast_fill_pct')})
        rows.append(r)
res = pd.DataFrame(rows)
save_csv(res, 'q5_scenarios.csv', BK)

# ---------------- expedite ----------------
valid = quotes[quotes.valid_as_of]
amend_cust = set(lines.loc[lines.priority_src == 'contract amendment', 'cust_id'])


def residual(d):
    """residual firm shortfall per site-item after proposed allocation, split by priority class."""
    have = d.usable_ea + d.alloc
    p1_short = (d.firm_due_p1 - have).clip(lower=0)
    tot_short = (d.firm_due - have).clip(lower=0)
    am_short = np.minimum(d.amend_due, p1_short)
    out = d[['site_id', 'item_id', 'hub_id', 'family_cd']].assign(am=am_short, p1=p1_short - am_short,
                                                                  oth=tot_short - p1_short)
    return out[(out.am + out.p1 + out.oth) > 0]


def solve(r, single_hub):
    v = []
    for cls, w in [('am', 100.0), ('p1', 10.0), ('oth', 1.0)]:
        x = r.loc[r[cls] > 0, ['site_id', 'item_id', 'hub_id', 'family_cd', cls]].rename(columns={cls: 'ub'})
        x['cls'], x['w'] = cls, w
        v.append(x)
    v = pd.concat(v, ignore_index=True)
    v = v[v.family_cd.isin(valid.family_cd)].reset_index(drop=True)
    n = len(v)
    q = valid.set_index('family_cd')
    hubs = sorted(v.hub_id.unique()) if single_hub else []
    zidx = {(f, h): n + i for i, (f, h) in enumerate([(f, h) for f in q.index for h in hubs])}
    nv = n + len(zidx)
    c = np.zeros(nv)
    c[:n] = -v.w.values
    rows_, cols_, vals_, lo, hi = [], [], [], [], []
    for k, f in enumerate(q.index):  # quote capacity
        idx = np.where(v.family_cd.values == f)[0]
        rows_ += [k] * len(idx); cols_ += idx.tolist(); vals_ += [1.0] * len(idx); lo.append(0); hi.append(q.units[f])
    r0 = len(q)
    if single_hub:
        for k, f in enumerate(q.index):  # one hub per quote
            for h in hubs:
                rows_.append(r0 + k); cols_.append(zidx[(f, h)]); vals_.append(1.0)
            lo.append(0); hi.append(1)
        r0 += len(q)
        for i in range(n):  # y <= ub * z_hub
            rows_ += [r0 + i, r0 + i]; cols_ += [i, zidx[(v.family_cd[i], v.hub_id[i])]]
            vals_ += [1.0, -float(v.ub[i])]; lo.append(-np.inf); hi.append(0)
    A = sp.csr_matrix((vals_, (rows_, cols_)), shape=(len(lo), nv))
    ub = np.concatenate([v.ub.values.astype(float), np.ones(len(zidx))])
    integ = np.ones(nv, dtype=np.int8)
    m = milp(c, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(np.zeros(nv), ub), integrality=integ,
             options={'time_limit': 120})
    tag = 'single_hub' if single_hub else 'any_hub'
    np.savez_compressed(OUT / f'q5_milp_{tag}.npz', c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr,
                        A_shape=np.array(A.shape), con_lb=np.array(lo, float), con_ub=np.array(hi, float),
                        lb=np.zeros(nv), ub=ub, integrality=integ, backend=np.array(BKLP))
    v['y'] = np.round(m.x[:n]).astype(int)
    by = v.groupby(['family_cd', 'cls']).y.sum().unstack(fill_value=0)
    chosen = {f: [hubcd[h] for h in hubs if m.x[zidx[(f, h)]] > 0.5] for f in q.index} if single_hub else None
    units = v.groupby('family_cd').y.sum()
    cost = {f: int(units.get(f, 0) * q.usd_per_unit[f]) for f in q.index}
    return v[v.y > 0], {'variant': tag, 'status': m.message, 'objective': float(-m.fun), 'units_by_family_class':
                        by.reset_index().to_dict('records'), 'units_by_family': units.astype(int).to_dict(),
                        'cost_usd': cost, 'total_cost_usd': int(sum(cost.values())), 'hub_chosen': chosen,
                        'variables': int(nv), 'constraints': int(A.shape[0])}


exp = {}
for name in ['S0 base', 'S2 deeper cut (Kestrel 50%)']:
    r = residual(prop_by_s[name])
    exp[name] = {'residual_firm_short_by_family': r.groupby('family_cd')[['am', 'p1', 'oth']].sum().astype(int)
                 .reset_index().to_dict('records')}
    for single in (False, True):
        pick, info = solve(r, single)
        exp[name][info['variant']] = info
        if name == 'S0 base':
            save_csv(pick, f"q5_expedite_{info['variant']}.csv", BKLP)
            if not single:
                # evaluate S0 proposed + expedite (any hub)
                d = prop_by_s[name].copy()
                add = pick.groupby(['site_id', 'item_id']).y.sum().rename('exp').reset_index()
                d = d.merge(add, on=['site_id', 'item_id'], how='left')
                d['alloc'] = d.alloc + d.exp.fillna(0)
                exp[name]['with_expedite_any_hub'] = evaluate(dem, d[['site_id', 'item_id', 'alloc']])

out = {'backend': BK, 'milp_backend': BKLP,
       'quotes': quotes[['doc', 'from', 'family_cd', 'units', 'usd_per_unit', 'valid_until', 'valid_as_of']].to_dict('records'),
       'scenarios': res.to_dict('records'), 'expedite': exp}
save_json('q5_summary.json', out)
pd.set_option('display.width', 250)
print(res[['scenario', 'rule', 'arrivals', 'held_at_hub', 'firm_fill_pct', 'p1_fill_pct', 'contract_amendment_covered',
           'forecast_fill_pct', 'kestrel_firm_fill_pct', 'kestrel_forecast_fill_pct']])
for k, v in exp.items():
    print(k, v['residual_firm_short_by_family'])
    for t in ('any_hub', 'single_hub'):
        print(' ', t, v[t]['status'], v[t]['units_by_family'], v[t]['units_by_family_class'], v[t]['total_cost_usd'], v[t]['hub_chosen'])
print(exp['S0 base'].get('with_expedite_any_hub'))
