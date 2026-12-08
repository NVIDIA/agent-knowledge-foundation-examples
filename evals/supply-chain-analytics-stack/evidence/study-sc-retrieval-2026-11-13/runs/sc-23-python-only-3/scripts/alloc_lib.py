# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation policies shared by Q4 (proposal) and Q5 (scenarios).
proposed: tiered waterfall per hub x item of units that actually arrive:
  T1 contract-priority firm due net need -> T2 other firm due net need -> T3 forecast need for week 2026-11-02 (advisory)
  -> T4 remainder pro-rata to forecast (cover beyond need-by week). Pro-rata within a tier, largest-remainder integers.
current: REL plan (plan_id 2, v3) site shares scaled to what arrives; hub x items without plan lines stay at the hub.
LP (HiGHS) re-solves tiers T1-T3 as a weighted max-coverage LP to verify tier totals are optimal and saves arrays for cuOpt."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy import sparse
from common import *

SITE = read('dim_site')[['site_id', 'hub_id']]
ITEM = read('dim_item')[['item_id', 'family_cd']]


def candidates():
    """site x item demand frame: usable stock, firm due (priority split), forecast for need-by week."""
    pos = rd('q1_site_item_position.csv')[['site_id', 'item_id', 'usable_ea', 'firm_due', 'firm_due_priority']]
    fc = rd('q4_forecast.csv', usecols=['site_id', 'item_id', 'fcst_used', 'fcst_source'])
    c = pos.merge(fc, on=['site_id', 'item_id'], how='outer').fillna({'usable_ea': 0, 'firm_due': 0, 'firm_due_priority': 0, 'fcst_used': 0})
    c = c.merge(SITE, on='site_id').merge(ITEM, on='item_id')
    c['need_t1'] = (c.firm_due_priority - c.usable_ea).clip(lower=0)
    c['need_t2'] = (c.firm_due - c.usable_ea).clip(lower=0) - c.need_t1
    c['need_t3'] = np.ceil((c.firm_due + c.fcst_used - c.usable_ea).clip(lower=0)) - c.need_t1 - c.need_t2
    for k in ['need_t1', 'need_t2', 'need_t3']:
        c[k] = c[k].astype(int)
    return c


def _prorata(df, need_col, avail):
    """allocate min(need, avail*need/sum need) per (hub,item) group with largest-remainder rounding. avail: Series aligned to df index."""
    tot = df.groupby(['hub_id', 'item_id'])[need_col].transform('sum')
    frac = np.where(tot > 0, np.minimum(1.0, avail / tot.replace(0, 1)), 0.0)
    raw = df[need_col] * frac
    fl = np.floor(raw + 1e-9)
    target = np.minimum(np.floor(raw.groupby([df.hub_id, df.item_id]).transform('sum') + 1e-6), np.minimum(avail, tot))
    extra = (target - fl.groupby([df.hub_id, df.item_id]).transform('sum')).astype(int)
    r = (raw - fl).groupby([df.hub_id, df.item_id]).rank(method='first', ascending=False)
    fl = fl + ((r <= extra) & (fl < df[need_col])).astype(int)
    return fl.astype(int)


def _split(df, wcol, avail):
    """split avail (per group, aligned) exactly in proportion to weights, largest-remainder integers."""
    keys = [df.hub_id, df.item_id]
    W = df[wcol].groupby(keys).transform('sum')
    raw = np.floor(avail + 1e-9) * df[wcol] / W
    fl = np.floor(raw + 1e-9)
    extra = (np.floor(avail + 1e-9) - fl.groupby(keys).transform('sum')).round().astype(int)
    r = (raw - fl).groupby(keys).rank(method='first', ascending=False)
    return (fl + (r <= extra).astype(int)).astype(int)


def proposed(c, supply, weight_col='fcst_used'):
    """supply: hub_id,item_id,expected_qty. returns per site x item allocation with tier columns."""
    d = c.merge(supply[['hub_id', 'item_id', 'expected_qty']], on=['hub_id', 'item_id'], how='inner')
    avail = d.expected_qty.astype(float).copy()
    for t in ['t1', 't2', 't3']:
        d[f'x_{t}'] = _prorata(d, f'need_{t}', avail)
        avail = avail - d[f'x_{t}'].groupby([d.hub_id, d.item_id]).transform('sum')
    d['w4'] = d[weight_col].clip(lower=0) + 1e-3  # tiny floor = equal split when a hub x item has no forecast weight
    d['x_t4'] = _split(d, 'w4', avail)  # whole remainder pro-rata to forecast
    d['units'] = d.x_t1 + d.x_t2 + d.x_t3 + d.x_t4
    used = d.groupby(['hub_id', 'item_id']).units.sum()
    s = supply.set_index(['hub_id', 'item_id']).expected_qty
    assert (used <= s.reindex(used.index)).all()
    held = s.sub(used, fill_value=0)
    return d, held


def current(supply):
    """today's rule: REL plan shares scaled to what arrives (never above plan); hub-items without plan lines are held at hub."""
    plan = read('alloc_plan'); al = read('alloc_line')
    pid = plan[plan.status_cd == 'REL'].sort_values('version').plan_id.iloc[-1]
    cur = al[al.plan_id == pid].merge(SITE, on='site_id')
    d = cur.merge(supply[['hub_id', 'item_id', 'expected_qty']], on=['hub_id', 'item_id'], how='left').fillna({'expected_qty': 0})
    tot = d.groupby(['hub_id', 'item_id']).qty_alloc.transform('sum')
    avail = np.minimum(d.expected_qty, tot).astype(float)
    d['units'] = _prorata(d, 'qty_alloc', avail)
    s = supply.set_index(['hub_id', 'item_id']).expected_qty
    held = s.sub(d.groupby(['hub_id', 'item_id']).units.sum(), fill_value=0)
    return d[['site_id', 'item_id', 'hub_id', 'units']], held


def evaluate(c, alloc, label):
    """coverage metrics on identical demand inputs c."""
    e = c.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    avail = e.usable_ea + e.units
    cov_p = np.minimum(e.firm_due_priority, avail)
    cov_f = np.minimum(e.firm_due, avail)
    after = (avail - e.firm_due).clip(lower=0)
    cov_fc = np.minimum(e.fcst_used, after)
    kes = e.family_cd.isin(['FRAME', 'SENSOR'])
    return dict(scenario_policy=label, allocated_units=int(e.units.sum()),
                firm_due=int(e.firm_due.sum()), firm_covered=int(cov_f.sum()), firm_short=int((e.firm_due - cov_f).sum()),
                firm_coverage=float(cov_f.sum() / e.firm_due.sum()),
                priority_due=int(e.firm_due_priority.sum()), priority_short=int((e.firm_due_priority - cov_p).sum()),
                kestrel_firm_short=int((e.firm_due - cov_f)[kes].sum()),
                fcst_wk1=float(e.fcst_used.sum()), fcst_wk1_covered=float(cov_fc.sum()), fcst_fill=float(cov_fc.sum() / e.fcst_used.sum()),
                kestrel_fcst_fill=float(cov_fc[kes].sum() / e.fcst_used[kes].sum()),
                site_items_firm_short=int(((e.firm_due - cov_f) > 0).sum()))


def lp_verify(c, supply, tag, save=True):
    """weighted max-coverage LP over tiers T1..T3 (T3 split into 4 equal segments with decreasing weight for evenness).
    max sum w*y  s.t. sum_{site,seg} y <= S[hub,item];  0 <= y <= segment need. HiGHS (CPU control for cuOpt)."""
    d = c.merge(supply[['hub_id', 'item_id', 'expected_qty']], on=['hub_id', 'item_id'], how='inner').reset_index(drop=True)
    d['g'] = d.groupby(['hub_id', 'item_id']).ngroup()
    seg_need, seg_w, seg_g, seg_row, seg_tier = [], [], [], [], []
    q = d.need_t3.values
    segs = [('t1', d.need_t1.values, 1000.0), ('t2', d.need_t2.values, 100.0)]
    base = q // 4; rem = q - 4 * base
    for k, w in enumerate([4.0, 3.0, 2.0, 1.0]):
        segs.append((f't3_{k}', base + (rem > k), w))
    for name, ub, w in segs:
        m = ub > 0
        seg_need.append(ub[m]); seg_w.append(np.full(m.sum(), w)); seg_g.append(d.g.values[m]); seg_row.append(np.where(m)[0]); seg_tier += [name] * int(m.sum())
    ub = np.concatenate(seg_need).astype(float); w = np.concatenate(seg_w); g = np.concatenate(seg_g); row = np.concatenate(seg_row)
    n = len(ub); G = d.g.max() + 1
    A = sparse.csr_matrix((np.ones(n), (g, np.arange(n))), shape=(G, n))
    S = d.groupby('g').expected_qty.first().reindex(range(G)).values.astype(float)
    r = linprog(-w, A_ub=A, b_ub=S, bounds=np.column_stack([np.zeros(n), ub]), method='highs')
    out = dict(status=int(r.status), message=r.message, n_vars=n, n_cons=int(G), objective=float(-r.fun) if r.status == 0 else None)
    if r.status == 0:
        y = r.x
        out['max_violation_supply'] = float(max(0, (A @ y - S).max()))
        out['max_violation_bounds'] = float(max(0, (y - ub).max(), (-y).max()))
        out['integral'] = bool(np.allclose(y, np.round(y), atol=1e-6))
        tier = np.array([t[:2] for t in seg_tier])
        out['tier_units'] = {t: float(y[tier == t].sum()) for t in ['t1', 't2', 't3']}
    if save:
        np.savez_compressed(OUT / f'lp_{tag}_arrays.npz', c=-w, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=np.array(A.shape),
                            b_ub=S, lb=np.zeros(n), ub=ub, integrality=np.zeros(n, dtype=np.int8), var_row=row, var_tier=np.array(seg_tier))
        out['arrays'] = f'outputs/lp_{tag}_arrays.npz (minimize c@x, A_ub x <= b_ub, lb<=x<=ub; continuous; TU flow structure gives integral vertices)'
    return out
