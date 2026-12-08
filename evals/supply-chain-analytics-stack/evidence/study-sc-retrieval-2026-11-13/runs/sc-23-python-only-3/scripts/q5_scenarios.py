# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: what if it gets worse, or we pay to expedite? Every scenario is evaluated under BOTH the current rule (REL v3 shares
scaled to arrivals) and the proposed tiered policy, on identical demand inputs (Q1 stock/firm orders, Q4 forecast).
Only quotes valid on the as-of date (2026-10-26) are used."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy import sparse
from common import *
import alloc_lib as L

BK = backend('df'); BKL = backend('lp')
q1 = json.load(open(OUT / 'q1_inputs.json'))
asn = rd('q1_asn_expected.csv')
c = L.candidates()


def supply_from(a, qty_col='qty_expected', cutoff=RECEIPT_CUTOFF):
    w = a[a.eta_dt <= cutoff]
    return w.groupby(['hub_id', 'item_id'], as_index=False)[qty_col].sum().rename(columns={qty_col: 'expected_qty'})


scen = {}
scen['S0_base'] = dict(desc='KCL-2026-118 as corrected by R1 (HUB-CE-18); other ASNs as notified', supply=supply_from(asn))
a1 = asn.copy(); m = a1.corr_qty.notna(); a1.loc[m, 'qty_expected'] = a1.loc[m, 'notice_qty'].astype(int)
scen['S1_R1_recovery_fails'] = dict(desc='HUB-CE-18 partial recovery (R1) does not materialise: back to KCL-2026-118 quantities', supply=supply_from(a1))
a2 = a1.copy(); m2 = (a2.sup_id == 1) & a2.notice_qty.isna()
a2.loc[m2, 'qty_expected'] = np.floor(a2.loc[m2, 'qty_ship'] * 0.6).astype(int)
scen['S2_worse'] = dict(desc='S1 + Kestrel ASNs not listed in the notice are also cut to 60% (same ratio as KCL-2026-118; cf. informal "short ~1/3" email DOC-02499)', supply=supply_from(a2))
scen['S3_one_day_slip'] = dict(desc='S0 quantities, but every ASN due 2026-11-01 slips one day and misses the receipt cutoff', supply=supply_from(asn, cutoff='2026-10-31'))

quotes = pd.DataFrame(q1['quotes'])
valid = quotes[quotes.valid_as_of]


def expedite_lp(supply, family, units, tag):
    """Choose where (hub x item within family) to place `units` expedited units: max weighted tier coverage (same weights as Q4 LP).
    Variables: y (site x item x tier segment), e (hub x item expedite). sum_seg y_g - e_g <= S_g ; sum e <= units. HiGHS."""
    cf = c[c.family_cd == family].copy()
    keys = cf[['hub_id', 'item_id']].drop_duplicates()
    sup = keys.merge(supply, on=['hub_id', 'item_id'], how='left').fillna({'expected_qty': 0})
    d = cf.merge(sup, on=['hub_id', 'item_id']).reset_index(drop=True)
    d['g'] = d.groupby(['hub_id', 'item_id']).ngroup()
    G = int(d.g.max() + 1)
    segs = [(d.need_t1.values, 1000.0), (d.need_t2.values, 100.0)]
    q = d.need_t3.values; b = q // 4; r = q - 4 * b
    segs += [(b + (r > k), w) for k, w in enumerate([4.0, 3.0, 2.0, 1.0])]
    ub, w, g = [], [], []
    for u, wt in segs:
        mm = u > 0; ub.append(u[mm]); w.append(np.full(mm.sum(), wt)); g.append(d.g.values[mm])
    ub = np.concatenate(ub).astype(float); w = np.concatenate(w); g = np.concatenate(g); n = len(ub)
    A_y = sparse.csr_matrix((np.ones(n), (g, np.arange(n))), shape=(G, n))
    A = sparse.vstack([sparse.hstack([A_y, -sparse.eye(G)]), sparse.hstack([sparse.csr_matrix((1, n)), sparse.csr_matrix(np.ones((1, G)))])]).tocsr()
    S = d.groupby('g').expected_qty.first().reindex(range(G)).values.astype(float)
    bvec = np.concatenate([S, [units]])
    cost = np.concatenate([-w, np.zeros(G)])
    bounds = np.vstack([np.column_stack([np.zeros(n), ub]), np.column_stack([np.zeros(G), np.full(G, units)])])
    res = linprog(cost, A_ub=A, b_ub=bvec, bounds=bounds, method='highs')
    np.savez_compressed(OUT / f'lp_{tag}_arrays.npz', c=cost, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=np.array(A.shape),
                        b_ub=bvec, lb=bounds[:, 0], ub=bounds[:, 1], integrality=np.zeros(n + G, dtype=np.int8))
    info = dict(status=int(res.status), message=res.message, n_vars=n + G, n_cons=G + 1, objective=float(-res.fun) if res.status == 0 else None)
    if res.status != 0:
        return None, info
    e = np.round(res.x[n:]).astype(int)
    viol = float(max(0, (A @ res.x - bvec).max()))
    info.update(max_violation=viol, integral=bool(np.allclose(res.x, np.round(res.x), atol=1e-6)), expedite_used=int(e.sum()))
    ex = d.groupby('g')[['hub_id', 'item_id']].first().reset_index(drop=True).assign(exp_qty=e)
    ex = ex[ex.exp_qty > 0]
    return ex, info


rows, plans = [], {}
for sname, s in scen.items():
    sup = s['supply']
    variants = [(sname, sup, None, None)]
    if sname in ('S0_base', 'S2_worse'):
        for qd in valid.itertuples():
            ex, info = expedite_lp(sup, qd.family, qd.units, f'q5_{sname}_{qd.family.lower()}_expedite')
            if ex is None:
                variants.append((f'{sname}+expedite_{qd.family}', None, qd, info)); continue
            sup2 = pd.concat([sup, ex.rename(columns={'exp_qty': 'expected_qty'})]).groupby(['hub_id', 'item_id'], as_index=False).expected_qty.sum()
            info['hubs'] = ex.merge(read('dim_hub'), on='hub_id').groupby('hub_cd').exp_qty.sum().to_dict()
            ex.assign(scenario=sname, quote=qd.doc, backend=BKL).to_csv(OUT / f'q5_{sname}_expedite_{qd.family.lower()}_placement.csv', index=False)
            variants.append((f'{sname}+expedite_{qd.family}', sup2, qd, info))
    for vname, sup_v, qd, info in variants:
        if sup_v is None:
            rows.append(dict(scenario=vname, status='LP failed', lp=info)); continue
        prop, held = L.proposed(c, sup_v)
        cur, held_c = L.current(sup_v)
        palloc = prop[prop.units > 0][['site_id', 'item_id', 'units']]
        for pol, al, h in [('proposed', palloc, held), ('current_rule', cur, held_c)]:
            ev = L.evaluate(c, al, pol)
            ev.update(scenario=vname, supply_units=int(sup_v.expected_qty.sum()), held_at_hub=int(h.sum()),
                      kestrel_supply=int(sup_v.merge(L.ITEM).query("family_cd in ['FRAME','SENSOR']").expected_qty.sum()))
            if qd is not None:
                ev.update(quote=qd.doc, quote_supplier=qd.sender, expedite_units=int(qd.units), expedite_cost_usd=int(qd.units * qd.usd_per_unit), lp=info)
            rows.append(ev)
        if vname == 'S2_worse':
            palloc.assign(backend=BK).to_csv(OUT / 'q5_allocation_S2_worse_proposed.csv', index=False)

tab = pd.DataFrame(rows)
# incremental effect of each valid quote vs its parent scenario, same policy
inc = []
for r in tab[tab.scenario.str.contains('expedite')].itertuples():
    parent = tab[(tab.scenario == r.scenario.split('+')[0]) & (tab.scenario_policy == r.scenario_policy)].iloc[0]
    df_ = r.firm_covered - parent.firm_covered; dp = parent.priority_short - r.priority_short
    inc.append(dict(scenario=r.scenario, policy=r.scenario_policy, cost_usd=r.expedite_cost_usd, extra_firm_units_covered=int(df_),
                    extra_priority_units_covered=int(dp), extra_fcst_units_covered=float(r.fcst_wk1_covered - parent.fcst_wk1_covered),
                    usd_per_extra_firm_unit=float(r.expedite_cost_usd / df_) if df_ > 0 else None))
cols = ['scenario', 'scenario_policy', 'supply_units', 'kestrel_supply', 'allocated_units', 'held_at_hub', 'firm_short', 'firm_coverage', 'priority_short',
        'kestrel_firm_short', 'fcst_fill', 'kestrel_fcst_fill', 'expedite_cost_usd']
tab[cols].assign(backend=BK).to_csv(OUT / 'q5_scenarios.csv', index=False)
res = dict(backend=BK, lp_backend=BKL, scenarios={k: v['desc'] for k, v in scen.items()},
           quotes_used=valid.to_dict('records'), quotes_excluded=quotes[~quotes.valid_as_of].to_dict('records'),
           fixed_inputs='usable stock (Q1), firm due orders and priority flags (Q1), forecast wk 2026-11-02 (Q4), site->hub mapping; only supply changes',
           results=tab.to_dict('records'), expedite_increment=inc)
dump(res, 'q5_scenarios.json')
pd.set_option('display.width', 250)
print(tab[cols].to_string()); print(pd.DataFrame(inc).to_string())
print([ (r['scenario'], r.get('lp', {}).get('hubs')) for r in rows if r.get('lp') and r['scenario_policy']=='proposed'])
