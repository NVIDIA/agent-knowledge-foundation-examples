# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4 (proposal) and Q5 (scenarios).

Decision: integer units x[s,i] of each arriving hub-item sent to each site of that hub (no cross-hub moves).
Needs per site-item are stacked in tiers, each netted against usable stock in order:
  T1 contract-priority firm due (R/STD, req <= 2026-11-02, customers with active contract amendments)
  T2 other firm due
  T3 week of 2026-11-02: max(forecast, firm orders requested 2026-11-03..11-08)   (advisory)
  T4 one more week of forecast (advisory cover)
  T5 two further weeks of forecast (advisory cover; 4 weeks total = BASE horizon)
Objective (maximise): sum_t w_t * served_t  +  eps_t * (min fill ratio of tier t within each hub-item),
w = 10000/1000/100/10/1, eps_t = (w_t - w_{t+1})/2, so tiers are lexicographic and ties are broken toward
equal fill ratios across sites. Units above all tiers stay at the hub (reported, never hidden).
Solved with SciPy HiGHS milp (CPU control for cuOpt); arrays saved for a cuOpt re-solve.
"""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, save_npz

from common import NEED_BY, OUT, backend, firm_due, load, order_lines, stock_by_status

W = [10000.0, 1000.0, 100.0, 10.0, 1.0]
EPS = [(W[k] - (W[k + 1] if k + 1 < len(W) else 0)) / 2 for k in range(len(W))]
TIERS = ['T1_priority_firm', 'T2_other_firm', 'T3_week_1102', 'T4_week2', 'T5_weeks3_4']


def build_needs(forecast, priority_ids=None, fc_col='forecast_units'):
    site = load('dim_site')
    st = stock_by_status()[['site_id', 'item_id', 'usable']]
    fd = firm_due(priority_ids=priority_ids)
    o = order_lines()
    nxt = o[o.firm & (o.req_dt > NEED_BY) & (o.req_dt <= '2026-11-08')].groupby(['site_id', 'item_id']) \
        .qty_ord.sum().rename('firm_next_week').reset_index()
    keys = pd.concat([forecast[['site_id', 'item_id']], fd[['site_id', 'item_id']]]).drop_duplicates()
    t = keys.merge(site[['site_id', 'hub_id']], on='site_id')
    for d in [st, fd, nxt, forecast[['site_id', 'item_id', fc_col]].rename(columns={fc_col: 'fc'})]:
        t = t.merge(d, on=['site_id', 'item_id'], how='left')
    t = t.fillna(0)
    stock = t.usable.values.astype(float)
    dem = [t.prio_units.values, t.other_units.values, np.maximum(t.fc.values, t.firm_next_week.values),
           t.fc.values, 2 * t.fc.values]
    for k, d in enumerate(dem):           # net each tier against remaining usable stock, in tier order
        use = np.minimum(stock, d)
        t[f'N{k + 1}'] = np.round(d - use, 1)
        stock = stock - use
    t['stock_left'] = stock
    return t.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)


def solve(arr, needs, expedite=None, save_as=None, time_limit=60, cross_hub=False, xhub_penalty=50.0):
    """arr: hub_id,item_id,arriving.
    expedite: dict(units=Q, items=[...]) -> integer extra supply e[h,i] chosen by the model over (hub, item) pairs
              for the listed items, sum e == Q (delivery hub/item split pending confirmation).
    cross_hub: allow units landing at one hub to serve sites of another hub, at `xhub_penalty` per unit
              (50 > w4: only firm or week-1 needs justify a transfer). Lane feasibility is NOT in the data."""
    arr = arr[arr.arriving > 0].copy()
    hubs = sorted(load('dim_site').hub_id.unique())
    sup_rows = arr[['hub_id', 'item_id']].copy()
    if expedite:
        sup_rows = pd.concat([sup_rows, pd.DataFrame([(h, i) for h in hubs for i in expedite['items']],
                                                     columns=['hub_id', 'item_id'])]).drop_duplicates()
    sup_rows = sup_rows.merge(arr, how='left').fillna({'arriving': 0}).sort_values(['hub_id', 'item_id'])
    names, lb, ub, integ, cost = [], [], [], [], []

    def var(name, lo, hi, isint, c):
        names.append(name); lb.append(lo); ub.append(hi); integ.append(1 if isint else 0); cost.append(c)
        return len(names) - 1

    rows, cols, vals, rlo, rhi = [], [], [], [], []

    def con(coefs, lo, hi):
        r = len(rlo)
        for j, v in coefs:
            rows.append(r); cols.append(j); vals.append(v)
        rlo.append(lo); rhi.append(hi)

    xkeys, ekeys, hkeys = [], [], []
    for i in sorted(sup_rows.item_id.unique()):
        S = sup_rows[sup_rows.item_id == i]
        src_hubs = S.hub_id.tolist()
        dem = needs[needs.item_id == i]
        if not cross_hub:
            dem = dem[dem.hub_id.isin(src_hubs)]
        out_by_hub = {h: [] for h in src_hubs}
        for dh, sub in dem.groupby('hub_id'):
            fair = [var(f'f[{dh},{i},{k + 1}]', 0, 1, False, -EPS[k]) for k in range(5)]
            for k in range(5):
                if (sub[f'N{k + 1}'] <= 0).all():
                    ub[fair[k]] = 0
            for r in sub.itertuples():
                tot = sum(getattr(r, f'N{k + 1}') for k in range(5))
                xs = []
                for h in src_hubs:
                    if h != dh and not cross_hub:
                        continue
                    x = var(f'x[{h},{r.site_id},{i}]', 0, np.ceil(tot), True, 0.0 if h == dh else xhub_penalty)
                    xs.append(x); out_by_hub[h].append(x); xkeys.append((x, int(r.site_id), i, int(dh), int(h)))
                ys = []
                for k in range(5):
                    N = getattr(r, f'N{k + 1}')
                    y = var(f'y[{r.site_id},{i},{k + 1}]', 0, N, False, -W[k])
                    ys.append(y)
                    if N > 0:
                        con([(y, 1.0), (fair[k], -N)], 0, np.inf)     # y >= f * N
                con([(x, 1.0) for x in xs] + [(y, -1.0) for y in ys], 0, np.inf)  # served <= shipped
        for r in S.itertuples():
            h, A = int(r.hub_id), float(r.arriving)
            hold = var(f'hold[{h},{i}]', 0, np.inf, False, 0.0)
            hkeys.append((hold, h, i))
            sup = [(x, 1.0) for x in out_by_hub[h]] + [(hold, 1.0)]
            if expedite and i in expedite['items']:
                e = var(f'exp[{h},{i}]', 0, expedite['units'], True, 0.0)
                ekeys.append((e, h, i))
                sup.append((e, -1.0))
            con(sup, A, A)                                            # every arriving unit is allocated or held
    if expedite:
        con([(e, 1.0) for e, _, _ in ekeys], expedite['units'], expedite['units'])
    c = np.array(cost); A = coo_matrix((vals, (rows, cols)), shape=(len(rlo), len(names))).tocsr()
    res = milp(c, constraints=LinearConstraint(A, rlo, rhi), integrality=np.array(integ),
               bounds=Bounds(np.array(lb), np.array(ub)),
               options={'time_limit': time_limit, 'mip_rel_gap': 1e-6, 'disp': False})
    if save_as:
        save_npz(OUT / f'{save_as}_A.npz', A)
        np.savez(OUT / f'{save_as}_arrays.npz', c=c, row_lower=np.array(rlo), row_upper=np.array(rhi),
                 var_lower=np.array(lb), var_upper=np.array(ub), integrality=np.array(integ),
                 var_names=np.array(names), sense='minimize')
    status = {0: 'Optimal', 1: 'IterationOrTimeLimit', 2: 'Infeasible', 3: 'Unbounded', 4: 'Other'}.get(res.status)
    if res.x is None:
        return None, None, {'status': status, 'message': res.message}
    xv = np.round(res.x).astype(int)
    moves = pd.DataFrame([{'site_id': s, 'item_id': i, 'hub_id': dh, 'from_hub': h, 'units': int(xv[j])}
                          for j, s, i, dh, h in xkeys])
    alloc = moves.groupby(['site_id', 'item_id', 'hub_id'], as_index=False).units.sum()
    held = pd.DataFrame([{'hub_id': h, 'item_id': i, 'units_unallocated': float(res.x[j])} for j, h, i in hkeys])
    exp = pd.DataFrame([{'hub_id': h, 'item_id': i, 'expedite_units': int(xv[j])} for j, h, i in ekeys])
    # independent checks on the rounded integer vector
    viol = float(np.max(np.r_[A @ res.x - np.array(rhi), np.array(rlo) - A @ res.x, 0]))
    shipped = moves.groupby(['from_hub', 'item_id']).units.sum().rename_axis(['hub_id', 'item_id']).reset_index()
    chk = shipped.merge(sup_rows, how='outer').fillna(0)
    if expedite and len(exp):
        chk = chk.merge(exp, how='left').fillna({'expedite_units': 0})
        chk['arriving'] = chk.arriving + chk.expedite_units
    over = float((chk.units - chk.arriving).max())
    info = {'status': status, 'mip_gap': getattr(res, 'mip_gap', None), 'objective_min': float(res.fun),
            'n_vars': len(names), 'n_int': int(sum(integ)), 'n_cons': len(rlo), 'max_constraint_violation': viol,
            'max_units_over_supply': over, 'backend': backend('cuOpt'), 'cross_hub': cross_hub,
            'cross_hub_units': int(moves.loc[moves.from_hub != moves.hub_id, 'units'].sum()),
            'expedite': exp.to_dict(orient='records'),
            'cross_hub_moves': moves[(moves.from_hub != moves.hub_id) & (moves.units > 0)].to_dict(orient='records')}
    assert over <= 1e-6 and viol <= 1e-6, info
    return alloc, held, info


def evaluate(alloc, needs, label):
    """Stacked tier service for any allocation (same rules for every policy)."""
    t = needs.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    left = t.units.values.astype(float)
    res = {'policy': label, 'units_allocated': int(t.units.sum())}
    for k in range(5):
        N = t[f'N{k + 1}'].values
        s = np.minimum(left, N); left = left - s
        t[f'S{k + 1}'] = s
        res[f'{TIERS[k]}_need'] = round(float(N.sum()), 1)
        res[f'{TIERS[k]}_served'] = round(float(s.sum()), 1)
        res[f'{TIERS[k]}_fill_pct'] = round(100 * float(s.sum() / N.sum()), 2) if N.sum() > 0 else None
    res['units_beyond_4wk_cover'] = round(float(left.sum()), 1)
    t3 = t[t.N3 > 0]
    res['site_items_week1_fill_lt50pct'] = int((t3.S3 / t3.N3 < 0.5).sum())
    return res, t
