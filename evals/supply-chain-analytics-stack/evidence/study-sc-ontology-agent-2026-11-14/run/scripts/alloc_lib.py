# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation rules shared by Q4 and Q5 (vectorised pandas, cuDF-compatible).

proposed rule, per hub-item, of the units that actually arrive by 2026-11-01:
  T1  priority-one firm orders (master tier P1 + contract amendments in effect) net of usable stock
  T2  other firm due orders net of stock left after T1
  T3  advisory forecast for week 2026-11-02 (backtested model, supported series only) net of stock left after firm
  T4  any remainder pro rata to the model forecast of all sites with history for the item in that hub
Within a tier every site gets the same fill ratio (fair share), integerised by largest remainder.
current rule (alloc_plan 2, REL v3): equal split of the hub-item quantity over the plan's sites (sites with a BASE
forecast), nothing for sites outside the plan."""
import numpy as np
import pandas as pd

KEY = ['hub_id', 'item_id']


def fair_share(df, need_col, avail):
    """df rows = site-items with KEY; avail = Series indexed by KEY. Returns integer allocation per row."""
    need = df[need_col].clip(lower=0).round().astype('int64')
    g = df[KEY].copy()
    g['need'] = need.values
    tot = g.groupby(KEY).need.transform('sum')
    a = pd.MultiIndex.from_frame(g[KEY]).map(avail.to_dict()) if len(g) else pd.Index([])
    a = pd.Series(np.asarray(a, dtype='float64'), index=g.index).fillna(0)
    a = np.minimum(a, tot)
    raw = np.where(tot > 0, g.need * a / tot.where(tot > 0, 1), 0.0)
    x = np.floor(raw + 1e-9)
    g['x'] = x
    g['frac'] = raw - x
    rem = (a - g.groupby(KEY).x.transform('sum')).round().astype('int64')
    g = g.assign(rem=rem.values)
    g = g.sort_values(KEY + ['frac'], ascending=[True, True, False], kind='mergesort')
    g['r'] = g.groupby(KEY).cumcount()
    g['x'] = g.x + ((g.r < g.rem) & (g.need > g.x)).astype('int64')
    return g.x.reindex(df.index).astype('int64')


def propose(arr, dem):
    """arr: DataFrame KEY + avail; dem: site-item rows with KEY, site_id, usable_ea, firm_due, firm_due_p1,
    fc_model, supported. Returns dem with tier allocations and total alloc, and the per-hub-item units held."""
    d = dem.copy()
    stock = d.usable_ea
    d['t1_need'] = (d.firm_due_p1 - stock).clip(lower=0)
    stock1 = (stock - d.firm_due_p1).clip(lower=0)
    d['t2_need'] = (d.firm_due - d.firm_due_p1 - stock1).clip(lower=0)
    stock2 = (stock - d.firm_due).clip(lower=0)
    d['t3_need'] = np.where(d.supported, (d.fc_model.round() - stock2).clip(lower=0), 0)
    d['t4_w'] = d.fc_model.fillna(0).clip(lower=0)
    avail = arr.set_index(KEY)['avail'].astype('float64')
    left = avail.copy()
    for t, col in [('t1', 't1_need'), ('t2', 't2_need'), ('t3', 't3_need'), ('t4', 't4_w')]:
        if t == 't4':
            # remainder pro rata to forecast weight; scale the weight up so need >= remainder
            tot = d.groupby(KEY).t4_w.transform('sum')
            rem_row = pd.Series(pd.MultiIndex.from_frame(d[KEY]).map(left.to_dict()), index=d.index).fillna(0)
            d['t4_need'] = np.where(tot > 0, np.ceil(d.t4_w / tot.where(tot > 0, 1) * rem_row) + 1, 0)
            col = 't4_need'
        d[t] = fair_share(d, col, left)
        used = d.groupby(KEY)[t].sum()
        left = left.sub(used, fill_value=0).clip(lower=0)
    d['alloc'] = d[['t1', 't2', 't3', 't4']].sum(1)
    held = left[left > 0].rename('held').reset_index()
    return d, held


def current_rule(arr, plan_sites):
    """Equal split of revised arrivals over plan sites (plan_sites: KEY + site_id). Units with no plan site are held."""
    p = plan_sites.merge(arr, on=KEY)
    p = p.sort_values(KEY + ['site_id'])
    n = p.groupby(KEY).site_id.transform('size')
    base = p.avail // n
    r = p.groupby(KEY).cumcount()
    p['alloc'] = (base + (r < (p.avail - base * n))).astype('int64')
    held = arr.merge(plan_sites[KEY].drop_duplicates(), on=KEY, how='left', indicator=True)
    held = held[held._merge == 'left_only'][KEY + ['avail']].rename(columns={'avail': 'held'})
    return p[['site_id'] + KEY + ['alloc']], held


def evaluate(dem, alloc):
    """dem: site-item demand frame; alloc: site_id,item_id,alloc. Firm/P1/forecast coverage on identical inputs."""
    d = dem.drop(columns=[c for c in dem.columns if c in ('alloc', 't1', 't2', 't3', 't4')]).merge(
        alloc[['site_id', 'item_id', 'alloc']], on=['site_id', 'item_id'], how='left')
    d['alloc'] = d.alloc.fillna(0)
    have = d.usable_ea + d.alloc
    p1 = np.minimum(d.firm_due_p1, have)
    firm = np.minimum(d.firm_due, have)
    after = (have - d.firm_due).clip(lower=0)
    fcn = np.where(d.supported, d.fc_model.round(), 0)
    fcc = np.minimum(fcn, after)
    amend = d.get('amend_due', pd.Series(0, index=d.index))
    amend_cov = np.minimum(amend, have)
    return {'firm_due': int(d.firm_due.sum()), 'firm_covered': int(firm.sum()),
            'firm_fill_pct': round(100 * firm.sum() / d.firm_due.sum(), 2),
            'p1_due': int(d.firm_due_p1.sum()), 'p1_covered': int(p1.sum()),
            'p1_fill_pct': round(100 * p1.sum() / max(d.firm_due_p1.sum(), 1), 2),
            'contract_amendment_due': int(amend.sum()), 'contract_amendment_covered': int(amend_cov.sum()),
            'site_items_firm_short': int((firm < d.firm_due).sum()),
            'forecast_wk1_need_supported': int(fcn.sum()), 'forecast_wk1_covered': int(fcc.sum()),
            'forecast_fill_pct': round(100 * fcc.sum() / max(fcn.sum(), 1), 2),
            'units_allocated': int(d.alloc.sum())}
