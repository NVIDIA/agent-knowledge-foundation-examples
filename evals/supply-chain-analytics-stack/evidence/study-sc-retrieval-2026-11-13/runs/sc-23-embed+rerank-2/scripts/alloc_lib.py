# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q4 (proposal) and Q5 (scenarios).

LP (HiGHS via SciPy; CPU control for cuOpt LP). For each site-item i and need tier t (1 priority-contract firm net need,
2 other firm net need, 3 forecast week 2026-11-02 net need, 4 forecast weeks 2026-11-09..23), the tier quantity d_it is cut
into K integer segments. y_itk = units filling segment k, 0 <= y_itk <= seg_itk.
Maximise sum w_t * (K-k+1)/K / d_it * y_itk   (concave in fill -> spreads shortage proportionally within a tier; weights
are scaled so every tier strictly dominates the next).
s.t. sum_tk y_itk = u_i + v_i                       (site-item balance)
     sum_{i in hub-item g} u_i <= S_g                (arrivals at the hub by 2026-11-01)
     sum_{i in family f} v_i <= Q_f                  (optional expedite pool, valid quotes only)
Units left after tier 4 stay at the hub (reported). Fractional break segments are rounded by largest remainder within
each pool, then the result is re-verified."""
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, save_npz

K = 4
TIERS = ['t1_priority_firm', 't2_firm', 't3_fcst_wk1', 't4_fcst_wk2_4']


def needs(panel, fc, fc_mult=1.0):
    """Tier quantities per site-item. panel: site_id,item_id,hub_id,family_cd,usable_ea,firm_due,firm_prio."""
    d = panel.merge(fc, on=['site_id', 'item_id'], how='left')
    s = d.usable_ea.to_numpy(float)
    prio = d.firm_prio.to_numpy(float); firm = d.firm_due.to_numpy(float)
    t1 = np.maximum(prio - s, 0)
    t2 = np.maximum(firm - s, 0) - t1
    left = np.maximum(s - firm, 0)
    w1 = np.ceil(d['fc_2026-11-02'].fillna(0).to_numpy(float) * fc_mult)
    w24 = np.ceil(d[['fc_2026-11-09', 'fc_2026-11-16', 'fc_2026-11-23']].fillna(0).sum(1).to_numpy(float) * fc_mult)
    t3 = np.maximum(w1 - left, 0)
    t4 = np.maximum(w24 - np.maximum(left - w1, 0), 0)
    for n, v in zip(TIERS, [t1, t2, t3, t4]):
        d[n] = v.astype(int)
    return d


def solve(d, hub_supply, exp_pool=None, tag='base', out_dir=None):
    """d: needs frame. hub_supply: hub_id,item_id,S. exp_pool: {family: units} or None."""
    d = d.reset_index(drop=True).copy()
    d = d.merge(hub_supply, on=['hub_id', 'item_id'], how='left')
    has_hub = d.S.notna().to_numpy()
    exp_pool = exp_pool or {}
    has_exp = d.family_cd.isin(list(exp_pool)).to_numpy()
    keep = has_hub | has_exp
    d = d[keep].reset_index(drop=True)
    has_hub, has_exp = has_hub[keep], has_exp[keep]
    n = len(d)
    # tier weights: w_{t+1} = w_t / (2*K*max d_t)
    w = [1.0]
    for t in TIERS[:-1]:
        w.append(w[-1] / (2 * K * max(d[t].max(), 1)))
    w = np.array(w) / w[-1]  # scale so the smallest weight is 1
    rows_site, cost, ub, seg_tier = [], [], [], []
    for ti, t in enumerate(TIERS):
        q = d[t].to_numpy()
        idx = np.nonzero(q > 0)[0]
        base, rem = q[idx] // K, q[idx] % K
        for k in range(K):
            seg = base + (k < rem)
            m = seg > 0
            rows_site.append(idx[m]); ub.append(seg[m])
            cost.append(-w[ti] * (K - k) / K / q[idx][m]); seg_tier.append(np.full(m.sum(), ti))
    rows_site = np.concatenate(rows_site); ub = np.concatenate(ub).astype(float)
    cost = np.concatenate(cost); seg_tier = np.concatenate(seg_tier)
    ny = len(rows_site)
    u_idx = np.nonzero(has_hub)[0]; v_idx = np.nonzero(has_exp)[0]
    nu, nv = len(u_idx), len(v_idx)
    nvar = ny + nu + nv
    # equality: sum y - u - v = 0 per site-item
    r = [rows_site, u_idx, v_idx]
    c = [np.arange(ny), ny + np.arange(nu), ny + nu + np.arange(nv)]
    vals = [np.ones(ny), -np.ones(nu), -np.ones(nv)]
    Aeq = coo_matrix((np.concatenate(vals), (np.concatenate(r), np.concatenate(c))), shape=(n, nvar)).tocsr()
    beq = np.zeros(n)
    # inequality: hub-item pools and expedite pools
    g = d.loc[u_idx, ['hub_id', 'item_id']].astype(str).agg('-'.join, axis=1)
    gcodes, guniq = pd.factorize(g)
    S = d.loc[u_idx].groupby(gcodes).S.first().to_numpy()
    fam = d.loc[v_idx, 'family_cd'].to_numpy()
    fams = sorted(exp_pool)
    fcodes = np.array([fams.index(f) for f in fam], dtype=int) if nv else np.zeros(0, int)
    Aub = coo_matrix((np.ones(nu + nv), (np.concatenate([gcodes, len(guniq) + fcodes]),
                                          np.concatenate([ny + np.arange(nu), ny + nu + np.arange(nv)]))),
                     shape=(len(guniq) + len(fams), nvar)).tocsr()
    bub = np.concatenate([S, [exp_pool[f] for f in fams]]).astype(float)
    cvec = np.concatenate([cost, np.zeros(nu + nv)])
    bounds = np.column_stack([np.zeros(nvar), np.concatenate([ub, np.full(nu + nv, np.inf)])])
    res = linprog(cvec, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method='highs')
    if out_dir is not None:
        save_npz(out_dir / f'lp_{tag}_A_ub.npz', Aub); save_npz(out_dir / f'lp_{tag}_A_eq.npz', Aeq)
        np.savez_compressed(out_dir / f'lp_{tag}_vectors.npz', c=cvec, b_ub=bub, b_eq=beq, lb=bounds[:, 0], ub=bounds[:, 1],
                            integrality=np.zeros(nvar, dtype=np.int8))
    info = dict(status=int(res.status), message=res.message, objective=float(res.fun) if res.x is not None else None,
                n_vars=int(nvar), n_eq=int(n), n_ub=int(len(bub)), solver=f'scipy {scipy.__version__} linprog HiGHS (CPU control for cuOpt LP)',
                tier_weights=dict(zip(TIERS, w.round(6).tolist())))
    if res.status != 0:
        return None, info
    x = res.x
    u = np.zeros(n); u[u_idx] = x[ny:ny + nu]
    v = np.zeros(n); v[v_idx] = x[ny + nu:]
    tierfill = np.zeros((n, len(TIERS)))
    np.add.at(tierfill, (rows_site, seg_tier), x[:ny])
    info['max_fractional_part'] = float(np.max(np.abs(x - np.round(x)))) if nvar else 0.0
    # integer rounding by largest remainder within each pool
    d['u_lp'] = u; d['v_lp'] = v
    d['units_hub'] = round_pool(u, np.where(has_hub, 0, -1), gcodes, u_idx, n)
    d['units_exp'] = round_pool(v, None, fcodes, v_idx, n)
    for ti, t in enumerate(TIERS):
        d['fill_' + t] = tierfill[:, ti]
    d['units'] = d.units_hub + d.units_exp
    # verification
    chk = d.loc[u_idx].groupby(gcodes).units_hub.sum().to_numpy()
    info['hub_pool_violations'] = int((chk > S + 1e-9).sum())
    info['exp_pool_used'] = {f: int(d.loc[v_idx][fam == f].units_exp.sum()) for f in fams}
    info['exp_pool_violations'] = int(sum(info['exp_pool_used'][f] > exp_pool[f] for f in fams))
    info['negative_units'] = int((d.units < 0).sum())
    # lexicographic check: inside each hub-item pool, no lower tier filled while a higher tier is unmet
    unmet = np.column_stack([d[t].to_numpy() - tierfill[:, i] for i, t in enumerate(TIERS)])
    fill = tierfill
    viol = 0
    gi = pd.Series(np.full(n, -1)); gi.iloc[u_idx] = gcodes
    if nv == 0:
        dfu = pd.DataFrame({'g': gi.to_numpy()[u_idx]})
        for a in range(len(TIERS) - 1):
            dfu['unmet'] = unmet[u_idx, a]; dfu['lower'] = fill[u_idx, a + 1:].sum(1)
            agg = dfu.groupby('g').agg(unmet=('unmet', 'max'), lower=('lower', 'sum'))
            viol += int(((agg.unmet > 1e-6) & (agg.lower > 1e-6)).sum())
        info['tier_order_violations'] = viol
    info['unallocated_hub_units'] = float(S.sum() - d.units_hub.sum())
    return d, info


def round_pool(val, _unused, codes, idx, n):
    out = np.zeros(n, dtype=int)
    if len(idx) == 0:
        return out
    v = np.clip(val[idx], 0, None)
    fl = np.floor(v + 1e-9)
    frac = v - fl
    df = pd.DataFrame({'g': codes, 'fl': fl, 'frac': frac, 'v': v})
    tot = df.groupby('g').v.transform('sum')
    flt = df.groupby('g').fl.transform('sum')
    extra = np.round(tot - flt + 1e-9).astype(int)
    rank = df.sort_values(['g', 'frac'], ascending=[True, False]).groupby('g').cumcount().reindex(df.index)
    add = (rank < extra) & (df.frac > 1e-9)
    out[idx] = (fl + add).astype(int)
    return out


def equal_split(d, hub_supply):
    """Current rule (reproduces REL plan 2 exactly on ASN quantities)."""
    s = d[['site_id', 'item_id', 'hub_id']].merge(hub_supply, on=['hub_id', 'item_id']).sort_values(['hub_id', 'item_id', 'site_id'])
    nn = s.groupby(['hub_id', 'item_id']).site_id.transform('size')
    r = s.groupby(['hub_id', 'item_id']).cumcount()
    q = s.S // nn; rem = s.S - q * nn
    s['units'] = (q + (r < rem)).astype(int)
    return s[['site_id', 'item_id', 'units']]


def evaluate(d, units_col='units', fc_mult=1.0):
    """Coverage metrics computed from raw quantities (independent of the LP's tier bookkeeping)."""
    x = d[units_col].fillna(0).to_numpy(float)
    s = d.usable_ea.to_numpy(float); firm = d.firm_due.to_numpy(float); prio = d.firm_prio.to_numpy(float)
    avail = s + x
    prio_cov = np.minimum(prio, avail)
    firm_cov = np.minimum(firm, avail)
    left = np.maximum(avail - firm, 0)
    w1 = np.ceil(d['fc_2026-11-02'].fillna(0).to_numpy(float) * fc_mult)
    w1_cov = np.minimum(w1, left)
    firm_short = firm - firm_cov
    return dict(units_allocated=int(x.sum()),
                priority_firm_due=int(prio.sum()), priority_firm_covered=int(prio_cov.sum()),
                firm_due=int(firm.sum()), firm_covered=int(firm_cov.sum()), firm_coverage=round(float(firm_cov.sum() / max(firm.sum(), 1)), 4),
                firm_short_units=int(firm_short.sum()), firm_short_site_items=int((firm_short > 0).sum()),
                firm_short_sites=int(d.loc[firm_short > 0, 'site_id'].nunique()),
                fcst_wk1_units=int(w1.sum()), fcst_wk1_covered=int(w1_cov.sum()),
                fcst_wk1_coverage=round(float(w1_cov.sum() / max(w1.sum(), 1)), 4),
                fcst_wk1_short_site_items=int((w1_cov < w1).sum()))
