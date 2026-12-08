# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation helpers shared by Q2-Q5 (pandas/numpy; cudf.pandas-compatible)."""
import numpy as np
import pandas as pd

K = ['site_id', 'item_id']


def largest_remainder(df, group, weight, total, out='units'):
    """Split integer `total` (per group, constant within group) in proportion to `weight`. Groups with zero weight get 0."""
    df = df.copy()
    wsum = df.groupby(group)[weight].transform('sum')
    raw = np.where(wsum > 0, df[total] * df[weight] / wsum.where(wsum > 0, 1), 0.0)
    base = np.floor(raw + 1e-9).astype('int64')
    df[out] = base
    df['_rem'] = raw - base
    left = (df.groupby(group)[out].transform('sum'))
    df['_left'] = np.where(wsum > 0, df[total] - left, 0).astype('int64')
    df = df.sort_values(group + ['_rem'] + K, ascending=[True] * len(group) + [False] + [True] * len(K))
    df['_rank'] = df.groupby(group).cumcount()
    df[out] += (df['_rank'] < df['_left']).astype('int64')
    return df.drop(columns=['_rem', '_left', '_rank'])


def current_rule(plan_lines, supply_hub_item, site):
    """Current rule: REL plan site shares per hub-item applied pro-rata to the units that actually arrive.
    Hub-items with arrivals but no plan lines remain unallocated (held at hub) under the current rule."""
    p = plan_lines.merge(site[['site_id', 'hub_id']], on='site_id')
    p = p.merge(supply_hub_item[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'], how='left').fillna({'supply': 0})
    p['supply'] = p.supply.astype('int64')
    p = largest_remainder(p, ['hub_id', 'item_id'], 'qty_alloc', 'supply')
    return p[['site_id', 'item_id', 'hub_id', 'units']]


def coverage(alloc, stock, firm, label):
    """Due-order coverage: covered = min(firm_due, usable stock + allocated units) per site-item with firm due orders."""
    f = firm.merge(stock, on=K, how='left').merge(alloc[K + ['units']], on=K, how='left').fillna({'usable_ea': 0, 'units': 0})
    f['position'] = f.usable_ea + f.units
    f['covered'] = np.minimum(f.firm_due, f.position)
    f['short'] = f.firm_due - f.covered
    # priority demand is filled first from the same position
    f['covered_priority'] = np.minimum(f.firm_due_priority, f.position)
    f['short_priority'] = f.firm_due_priority - f.covered_priority
    f['covered_contract'] = np.minimum(f.firm_due_contract, f.position)
    tot = {'case': label, 'firm_due_units': int(f.firm_due.sum()), 'covered_units': int(f.covered.sum()),
           'short_units': int(f.short.sum()), 'coverage_pct': round(100 * f.covered.sum() / f.firm_due.sum(), 3),
           'site_items_with_firm_due': len(f), 'site_items_short': int((f.short > 0).sum()),
           'sites_short': int(f.loc[f.short > 0, 'site_id'].nunique()),
           'priority_due_units': int(f.firm_due_priority.sum()), 'priority_short_units': int(f.short_priority.sum()),
           'contract_due_units': int(f.firm_due_contract.sum()),
           'contract_short_units': int((f.firm_due_contract - f.covered_contract).sum())}
    return f, tot


TIERS = ['need_contract', 'need_p1', 'need_firm_other', 'need_fcst']
TIER_W = [1000.0, 100.0, 10.0, 1.0]   # lexicographic priority used by the LP check


def build_needs(stock, firm, fcst, site):
    """Per carried site-item: tiered net needs. Usable stock nets against contract-priority firm, then master-P1 firm,
    then other firm orders, then the week-of-2026-11-02 forecast (assumption: no other consumption before arrival)."""
    d = stock.merge(firm, on=K, how='outer').merge(fcst[K + ['fcst_used', 'history_supported']], on=K, how='left')
    d = d.fillna({'usable_ea': 0, 'firm_due': 0, 'firm_due_priority': 0, 'firm_due_contract': 0, 'firm_past_due': 0,
                  'fcst_used': 0}).infer_objects()
    d = d.merge(site[['site_id', 'hub_id']], on='site_id')
    s = d.usable_ea.astype('int64')
    contract = d.firm_due_contract.astype('int64')
    p1 = (d.firm_due_priority - d.firm_due_contract).astype('int64')
    other = (d.firm_due - d.firm_due_priority).astype('int64')
    d['need_contract'] = (contract - s).clip(lower=0)
    s1 = (s - contract).clip(lower=0)
    d['need_p1'] = (p1 - s1).clip(lower=0)
    s2 = (s1 - p1).clip(lower=0)
    d['need_firm_other'] = (other - s2).clip(lower=0)
    s3 = (s2 - other).clip(lower=0)
    d['fcst_units'] = np.round(d.fcst_used).astype('int64')
    d['need_fcst'] = (d.fcst_units - s3).clip(lower=0)
    return d


def waterfall(needs, supply):
    """Per hub-item, fill tiers in order; within a tier split pro-rata to need (largest remainder, integer).
    Supply left after all tiers goes pro-rata to the forecast (then firm due) as 'excess'; if no site carries it, it is held."""
    d = needs.merge(supply[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'], how='inner')
    d['remaining'] = d.supply.astype('int64')
    d['units'] = 0
    for t in TIERS:
        tot = d.groupby(['hub_id', 'item_id'])[t].transform('sum')
        d['_give'] = np.minimum(d.remaining, tot)
        d = largest_remainder(d, ['hub_id', 'item_id'], t, '_give', out=f'a_{t}')
        d['units'] += d[f'a_{t}']
        d['remaining'] -= d.groupby(['hub_id', 'item_id'])[f'a_{t}'].transform('sum')
    d['_w'] = np.where(d.groupby(['hub_id', 'item_id']).fcst_units.transform('sum') > 0, d.fcst_units, d.firm_due)
    d = largest_remainder(d, ['hub_id', 'item_id'], '_w', 'remaining', out='a_excess')
    d['units'] += d.a_excess
    alloc = d.drop(columns=['_give', '_w'])
    held = supply.merge(alloc.groupby(['hub_id', 'item_id'], as_index=False).units.sum(), on=['hub_id', 'item_id'], how='left') \
        .fillna({'units': 0})
    held['held_at_hub'] = held.supply - held.units
    assert (held.held_at_hub >= 0).all()
    return alloc, held


def lp_check(needs, supply, save=None):
    """Continuous LP of the same tiered problem (HiGHS via SciPy, CPU control for cuOpt): max sum_t w_t a_jt
    s.t. sum_{j in hub-item, t} a_jt <= supply, 0 <= a_jt <= need_jt. Returns per-tier optimal totals."""
    import scipy.sparse as sp
    from scipy.optimize import linprog
    d = needs.merge(supply[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'], how='inner').reset_index(drop=True)
    g = d.groupby(['hub_id', 'item_id']).ngroup().to_numpy()
    n, T = len(d), len(TIERS)
    ub = np.concatenate([d[t].to_numpy(dtype=float) for t in TIERS])
    c = -np.repeat(TIER_W, n)
    rows = np.tile(g, T)
    A = sp.csr_matrix((np.ones(n * T), (rows, np.arange(n * T))), shape=(g.max() + 1, n * T))
    b = supply.set_index(['hub_id', 'item_id']).supply.reindex(
        d.groupby(['hub_id', 'item_id']).size().index).to_numpy(dtype=float)
    res = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([np.zeros(n * T), ub]), method='highs')
    if save is not None:
        np.savez_compressed(save, c=c, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=A.shape, b_ub=b,
                            lb=np.zeros(n * T), ub=ub, integrality=np.zeros(n * T, dtype=np.int8),
                            var_site_id=np.tile(d.site_id.to_numpy(), T), var_item_id=np.tile(d.item_id.to_numpy(), T),
                            var_tier=np.repeat(np.array(TIERS), n), sense='maximize sum w*a (stored as minimize c)')
    out = {'status': int(res.status), 'message': res.message, 'objective_max': float(-res.fun) if res.x is not None else None,
           'variables': n * T, 'constraints': int(A.shape[0])}
    if res.x is not None:
        x = res.x.reshape(T, n)
        out['tier_totals'] = {t: float(x[i].sum()) for i, t in enumerate(TIERS)}
        out['max_supply_violation'] = float(max(0.0, (A @ res.x - b).max()))
    return out


def scorecard(alloc_units, needs, firm, stock, label):
    """Firm coverage (by tier) and forecast-week fill on the same basis for any allocation (site_id,item_id,units)."""
    d = needs.merge(alloc_units[K + ['units']], on=K, how='left').fillna({'units': 0})
    # re-run the netting with stock + allocated units as the position
    pos = d.usable_ea + d.units
    out = {'case': label}
    for name, col in [('contract', 'firm_due_contract'), ('priority_p1_or_contract', 'firm_due_priority'), ('all_firm', 'firm_due')]:
        cov = np.minimum(d[col], pos)
        out[f'{name}_due'] = int(d[col].sum())
        out[f'{name}_short'] = int((d[col] - cov).sum())
        out[f'{name}_coverage_pct'] = round(100 * float(cov.sum() / max(d[col].sum(), 1)), 3)
    rest = (pos - d.firm_due).clip(lower=0)
    out['fcst_week_units'] = int(d.fcst_units.sum())
    out['fcst_week_filled'] = int(np.minimum(d.fcst_units, rest).sum())
    out['fcst_week_fill_pct'] = round(100 * out['fcst_week_filled'] / max(out['fcst_week_units'], 1), 3)
    out['units_allocated'] = int(d.units.sum())
    out['site_items_firm_short'] = int(((d.firm_due - np.minimum(d.firm_due, pos)) > 0).sum())
    out['sites_firm_short'] = int(d.loc[(d.firm_due - np.minimum(d.firm_due, pos)) > 0, 'site_id'].nunique())
    return out
