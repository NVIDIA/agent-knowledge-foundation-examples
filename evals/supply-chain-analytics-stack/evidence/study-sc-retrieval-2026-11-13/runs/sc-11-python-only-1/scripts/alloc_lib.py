# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiered, need-based allocation of hub-item arrivals to sites (proposed rule) and today's equal-split rule.
Pure pandas/numpy so it runs unchanged under cudf.pandas."""
import numpy as np
import pandas as pd

TIERS = ['t1_priority_firm', 't2_other_firm', 't3_forecast_wk1']
WEIGHTS = {'t1_priority_firm': 3.0, 't2_other_firm': 2.0, 't3_forecast_wk1': 1.0}


def needs(df, fcst_col='fcst_plan'):
    """Net needs per site-item. Usable stock serves priority firm first, then other firm, then forecast."""
    d = df.copy()
    stock = d.usable_stock.astype(float)
    d['t1_priority_firm'] = (d.firm_due_priority - stock).clip(lower=0)
    rem = (stock - d.firm_due_priority).clip(lower=0)
    other = d.firm_due - d.firm_due_priority
    d['t2_other_firm'] = (other - rem).clip(lower=0)
    rem = (rem - other).clip(lower=0)
    d['t3_forecast_wk1'] = np.ceil((d[fcst_col] - rem).clip(lower=0))
    return d


def _largest_remainder(frac, group, total):
    """Integerise fractional allocations so each group sums exactly to its integer total."""
    base = np.floor(frac + 1e-9)
    rem = frac - base
    df = pd.DataFrame({'g': group, 'base': base, 'rem': rem})
    short = (total - df.groupby('g').base.transform('sum')).round().astype(int)
    df['rank'] = df.sort_values(['g', 'rem'], ascending=[True, False]).groupby('g').cumcount()
    df.loc[df.index, 'rank'] = df['rank']
    return (base + (df['rank'] < short).astype(int)).values


def tiered_allocate(d, supply_col='supply'):
    """d: one row per eligible site-item with hub_id, item_id, tier needs and hub-item supply.
    Within a tier, every site gets the same fill fraction (water-filling); leftover goes pro rata to forecast."""
    d = d.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    g = d.hub_id.astype(np.int64) * 100000 + d.item_id.astype(np.int64)
    remaining = d.groupby(g)[supply_col].transform('first').astype(float).values
    total_int = remaining.copy()
    alloc_total = np.zeros(len(d))
    for t in TIERS:
        need = d[t].values.astype(float)
        tier_need = pd.Series(need).groupby(g.values).transform('sum').values
        frac_fill = np.where(tier_need > 0, np.minimum(1.0, remaining / np.where(tier_need > 0, tier_need, 1)), 0)
        tier_units = np.minimum(tier_need, remaining)
        x = _largest_remainder(need * frac_fill, g.values, tier_units)
        d['a_' + t] = x
        alloc_total += x
        remaining = remaining - pd.Series(x).groupby(g.values).transform('sum').values
    # leftover: equalise weeks of cover (stock + allocation - firm due) / forecast across sites of the hub-item
    # (water level L per hub-item found by vectorised bisection); hub-items without forecast split equally
    f = d.fcst_plan.clip(lower=0).values.astype(float)
    pos = (d.usable_stock.values + alloc_total - d.firm_due.values).astype(float)
    gv = g.values
    fsum = pd.Series(f).groupby(gv).transform('sum').values
    nofc = fsum <= 0
    f_eff = np.where(nofc, 1.0, f)
    pos_eff = np.where(nofc, 0.0, pos)
    lo = np.full(len(d), -1e3); hi = np.full(len(d), 1e4)
    for _ in range(80):
        mid = (lo + hi) / 2
        fill = pd.Series(np.clip(mid * f_eff - pos_eff, 0, None)).groupby(gv).transform('sum').values
        over = fill > remaining
        hi = np.where(over, mid, hi); lo = np.where(over, lo, mid)
    x = np.clip(lo * f_eff - pos_eff, 0, None)
    xs = pd.Series(x).groupby(gv).transform('sum').values
    x = np.where(xs > 0, x * remaining / np.where(xs > 0, xs, 1), 0)
    d['a_t4_leftover'] = _largest_remainder(x, gv, np.round(remaining))
    d['units'] = alloc_total + d.a_t4_leftover
    assert np.allclose(d.groupby(g.values).units.sum().values, d.groupby(g.values)[supply_col].first().values)
    return d


def equal_split(d, supply_col='supply'):
    d = d.sort_values(['hub_id', 'item_id', 'site_id']).copy()
    n = d.groupby(['hub_id', 'item_id']).site_id.transform('size')
    r = d.groupby(['hub_id', 'item_id']).cumcount()
    q = d[supply_col].astype(int)
    d['units'] = q // n + (r < q % n).astype(int)
    return d


def evaluate(d, units_col='units', fcst_col='fcst_plan'):
    """Coverage of firm due (all / priority / contract) and of week-1 forecast after firm, from stock + allocation."""
    avail = d.usable_stock + d[units_col]
    cov_p = np.minimum(d.firm_due_priority, avail)
    cov_all = np.minimum(d.firm_due, avail)
    cov_c = np.minimum(d.firm_due_contract, avail)  # contract customers are a subset of priority, served first
    left = (avail - d.firm_due).clip(lower=0)
    cov_f = np.minimum(d[fcst_col], left)
    return {'firm_due': float(d.firm_due.sum()), 'firm_covered': float(cov_all.sum()), 'firm_fill': float(cov_all.sum() / max(d.firm_due.sum(), 1)),
            'firm_short_units': float((d.firm_due - cov_all).sum()), 'firm_short_site_items': int(((d.firm_due - cov_all) > 0).sum()),
            'priority_due': float(d.firm_due_priority.sum()), 'priority_fill': float(cov_p.sum() / max(d.firm_due_priority.sum(), 1)),
            'contract_priority_due': float(d.firm_due_contract.sum()), 'contract_priority_fill': float(cov_c.sum() / max(d.firm_due_contract.sum(), 1)),
            'fcst_wk1': float(d[fcst_col].sum()), 'fcst_wk1_covered_after_firm': float(cov_f.sum()), 'fcst_fill': float(cov_f.sum() / max(d[fcst_col].sum(), 1)),
            'units_allocated': float(d[units_col].sum())}
