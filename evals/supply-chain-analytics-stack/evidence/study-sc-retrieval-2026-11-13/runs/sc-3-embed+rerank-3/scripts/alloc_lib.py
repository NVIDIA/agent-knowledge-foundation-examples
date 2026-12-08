# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation policies and evaluation shared by q4 and q5.

Inputs at site x item: U usable stock (EA), D firm due units, D1 P1 firm due units, F forecast for week 2026-11-02.
Supply at hub x item: S (units arriving by 2026-11-01). Only sites that carry the item (have a forecast row) receive units.

Proposed policy (tiers, per hub-item):
  1. P1 firm net need     n1 = max(0, D1 - U)                (contract priority-one accounts)
  2. other firm net need  n2 = max(0, D - U) - n1
  3. remaining units water-filled so every carrying site reaches the same forecast cover ratio
     t = (max(0, U - D) + x3) / F, maximised (max-min fairness); F = 0 sites only receive units if all F = 0 (equal split).
  If a tier cannot be met in full it is shared pro rata to need. Integer units by largest remainder.
Current rule (inferred from REL plan v3, replayed exactly in q2): equal split of S across carrying sites.
"""
import numpy as np
import pandas as pd


def _lr_round(df, val, grp, total):
    """Largest-remainder rounding of df[val] within groups so that each group sums to total (Series by grp)."""
    fl = np.floor(df[val].values + 1e-9)
    rem = df[val].values - fl
    d = df[grp].copy(); d['fl'] = fl; d['rem'] = rem; d['i'] = np.arange(len(df))
    short = (total.reindex(pd.MultiIndex.from_frame(d[grp])).values - d.groupby(grp).fl.transform('sum').values)
    d['short'] = np.round(short).astype(int)
    d = d.sort_values(grp + ['rem', 'i'], ascending=[True] * len(grp) + [False, True])
    d['k'] = d.groupby(grp).cumcount()
    d['add'] = (d.k < d.short).astype(int)
    d = d.sort_values('i')
    return (d.fl + d['add']).astype(int).values


def equal_split(sites, supply):
    """sites: site_id,hub_id,item_id (carrying). supply: hub_id,item_id,S. Remainder +1 to lowest site_id."""
    d = sites.merge(supply, on=['hub_id', 'item_id']).sort_values(['hub_id', 'item_id', 'site_id'])
    n = d.groupby(['hub_id', 'item_id']).site_id.transform('size')
    k = d.groupby(['hub_id', 'item_id']).cumcount()
    d['units'] = (d.S // n + (k < d.S % n)).astype(int)
    return d[['site_id', 'hub_id', 'item_id', 'units']]


def proposed(sites, supply):
    """sites: site_id,hub_id,item_id,U,D,D1,F (carrying). supply: hub_id,item_id,S."""
    g = ['hub_id', 'item_id']
    d = sites.merge(supply, on=g).sort_values(g + ['site_id']).reset_index(drop=True)
    d['n1'] = (d.D1 - d.U).clip(lower=0)
    d['n2'] = (d.D - d.U).clip(lower=0) - d.n1
    N1 = d.groupby(g).n1.transform('sum'); N2 = d.groupby(g).n2.transform('sum')
    f1 = np.where(N1 > 0, np.minimum(1, d.S / N1.replace(0, 1)), 0)
    d['x1'] = d.n1 * f1
    rest1 = (d.S - np.minimum(d.S, N1)).clip(lower=0)
    f2 = np.where(N2 > 0, np.minimum(1, rest1 / N2.replace(0, 1)), 0)
    d['x2'] = d.n2 * f2
    R = (rest1 - np.minimum(rest1, N2)).clip(lower=0)  # units left for tier 3
    d['free'] = (d.U - d.D).clip(lower=0)
    d['R'] = R
    # water-fill per hub-item: find t with sum max(0, t*F - free) = R
    gid = d.groupby(g).ngroup().values; G = gid.max() + 1
    F = d.F.values.astype(float); fr = d.free.values.astype(float)
    Rg = np.zeros(G); Rg[gid] = d.R.values
    Fg = np.bincount(gid, F, G); ng = np.bincount(gid, None, G)
    pos = F > 0
    ratio = np.where(pos, fr / np.where(pos, F, 1), 0)
    hi = np.zeros(G); np.maximum.at(hi, gid, ratio); hi = hi + Rg / np.maximum(Fg, 1e-9) + 1
    lo = np.zeros(G)
    for _ in range(80):  # vectorised bisection on the common cover level t of each hub-item
        mid = (lo + hi) / 2
        need = np.bincount(gid, np.where(pos, np.maximum(0, mid[gid] * F - fr), 0), G)
        over = need > Rg
        hi = np.where(over, mid, hi); lo = np.where(over, lo, mid)
    x = np.where(pos, np.maximum(0, hi[gid] * F - fr), 0)
    xs = np.bincount(gid, x, G)
    x = np.where(xs[gid] > 0, x * Rg[gid] / np.where(xs[gid] > 0, xs[gid], 1), 0)  # exact total
    eq = (Fg[gid] <= 0)  # no forecast anywhere in the hub-item: equal split
    x = np.where(eq, Rg[gid] / ng[gid], x)
    x = np.where(Rg[gid] > 0, x, 0)
    d['x3'] = x; d['t'] = np.where((Rg[gid] > 0) & ~eq, hi[gid], np.nan)
    d['xf'] = d.x1 + d.x2 + d.x3
    tot = d.groupby(g).S.first()
    d['units'] = _lr_round(d, 'xf', g, tot)
    return d


def evaluate(base, alloc, label):
    """base: site_id,item_id,U,D,D1,F (all carrying site-items). alloc: site_id,item_id,units."""
    m = base.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    pos = m.U + m.units
    cov = np.minimum(m.D, pos)
    cov1 = np.minimum(m.D1, pos)  # P1-first fulfilment at site (same assumption for every policy)
    after = (pos - m.D).clip(lower=0)
    fc = np.minimum(m.F, after)
    ratio = np.where(m.F > 0, after / m.F.where(m.F > 0, 1), np.nan)
    return {'policy': label, 'units_allocated': int(m.units.sum()),
            'firm_due': int(m.D.sum()), 'firm_covered': int(cov.sum()), 'firm_fill': round(float(cov.sum() / m.D.sum()), 5),
            'firm_short_site_items': int((cov < m.D).sum()),
            'p1_due': int(m.D1.sum()), 'p1_covered': int(cov1.sum()), 'p1_fill': round(float(cov1.sum() / max(m.D1.sum(), 1)), 5),
            'p1_short_site_items': int((cov1 < m.D1).sum()),
            'fcst_wk1102': round(float(m.F.sum())), 'fcst_covered_after_firm': round(float(fc.sum())),
            'fcst_fill': round(float(fc.sum() / m.F.sum()), 5),
            'site_items_cover_lt_50pct_fcst': int((ratio < 0.5).sum()),
            **({'fcst_fill_kestrel_families': round(float(fc[m.kfam].sum() / m.F[m.kfam].sum()), 5)} if 'kfam' in m else {})}
