# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation rules shared by Q4 (proposal) and Q5 (scenarios). Each hub-item's arriving units can only go to sites
served by that hub, so the problem separates by hub-item. Proposed rule (lexicographic tiers, proportional within tier):
  T1 priority-customer firm due net of usable stock
  T2 other firm due net of remaining usable stock
  T3 advisory forecast for wk 2026-11-02 net of stock left after firm orders (only where history supports a forecast)
  T4 any remainder pro-rata to forecast (history-supported), else to the released plan quantity
"""
import numpy as np
import pandas as pd

from common import OUT, sql

TIERS = ['t1_prio_firm', 't2_firm', 't3_fcst', 't4_rest']


def build_needs(fcst_col='fcst_point'):
    firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
    stock = pd.read_parquet(OUT / 'q1_stock_usable.parquet')
    fc = pd.read_parquet(OUT / 'q4_forecast_wk20261102.parquet')
    plan = sql("select l.site_id, l.item_id, l.qty_alloc as plan_qty from alloc_line l join alloc_plan p using(plan_id) "
               "where p.plan_id = (select plan_id from alloc_plan where status_cd='REL' order by version desc limit 1)")
    sites = sql('select site_id, hub_id from dim_site')
    k = pd.concat([firm[['site_id', 'item_id']], fc[['site_id', 'item_id']], plan[['site_id', 'item_id']]]).drop_duplicates()
    d = (k.merge(sites, on='site_id').merge(firm, on=['site_id', 'item_id'], how='left')
         .merge(stock, on=['site_id', 'item_id'], how='left')
         .merge(fc[['site_id', 'item_id', fcst_col, 'history_supports']], on=['site_id', 'item_id'], how='left')
         .merge(plan, on=['site_id', 'item_id'], how='left'))
    d = d.fillna({'firm_units': 0, 'prio_units': 0, 'usable_units': 0, fcst_col: 0, 'history_supports': False,
                  'plan_qty': 0})
    S, F, P = d.usable_units, d.firm_units, d.prio_units
    d['t1_prio_firm'] = (P - S).clip(lower=0)
    d['t2_firm'] = ((F - P) - (S - P).clip(lower=0)).clip(lower=0)
    left = (S - F).clip(lower=0)
    d['t3_fcst'] = np.where(d.history_supports.astype(bool), np.ceil((d[fcst_col] - left).clip(lower=0)), 0)
    # remainder spread to equalise extra cover: forecast where supported, else released-plan quantity
    d['t4_weight'] = np.where(d.history_supports.astype(bool), d[fcst_col], d.plan_qty)
    return d


def waterfall(needs, supply, scol='supply'):
    """Allocate integer units per hub-item through the tiers; proportional (largest remainder) within a tier."""
    key = ['hub_id', 'item_id']
    d = needs.merge(supply[key + [scol]], on=key, how='inner').sort_values(key + ['site_id']).reset_index(drop=True)
    remaining = d.groupby(key)[scol].transform('first').to_numpy().astype('int64')
    grp = d.groupby(key).ngroup().to_numpy()
    total = np.zeros(len(d), dtype='int64')
    for t in TIERS:
        need = d['t4_weight'].to_numpy() if t == 't4_rest' else d[t].to_numpy()
        need = np.asarray(need, dtype='float64')
        gneed = np.bincount(grp, weights=need, minlength=grp.max() + 1)[grp]
        rem_g = remaining  # remaining supply per row's group (same for every row in a group)
        if t == 't4_rest':
            give_tot = rem_g.astype('float64')                      # distribute everything left
        else:
            give_tot = np.minimum(rem_g, gneed)
        raw = np.where(gneed > 0, need * give_tot / np.where(gneed > 0, gneed, 1), 0.0)
        if t != 't4_rest':
            raw = np.minimum(raw, need)
        base = np.floor(raw + 1e-9).astype('int64')
        target = np.floor(np.bincount(grp, weights=raw, minlength=grp.max() + 1) + 1e-6).astype('int64')
        short = target[grp] - np.bincount(grp, weights=base, minlength=grp.max() + 1).astype('int64')[grp]
        frac = raw - base
        order = np.lexsort((d.site_id.to_numpy(), -frac, grp))
        rank = np.empty(len(d), dtype='int64')
        gs = grp[order]
        starts = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
        cnt = np.diff(np.r_[starts, len(gs)])
        rank[order] = np.arange(len(gs)) - np.repeat(starts, cnt)
        extra = (rank < short).astype('int64')
        if t != 't4_rest':
            extra = np.minimum(extra, np.ceil(need - base).astype('int64'))
        give = base + extra
        d[t + '_alloc'] = give
        total += give
        used = np.bincount(grp, weights=give, minlength=grp.max() + 1).astype('int64')
        remaining = remaining - used[grp]
    d['units'] = total
    d['unallocated_at_hub'] = remaining  # per group (repeated), >0 only if no candidate site can take it
    return d


def evaluate(alloc, needs, ucol='units'):
    """Firm/priority/forecast coverage of an allocation (site-item units) against the needs table."""
    d = needs.merge(alloc[['site_id', 'item_id', ucol]], on=['site_id', 'item_id'], how='left').fillna({ucol: 0})
    avail = d.usable_units + d[ucol]
    prio_cov = np.minimum(d.prio_units, avail)
    firm_cov = np.minimum(d.firm_units, avail)
    after_firm = (avail - d.firm_units).clip(lower=0)
    fc_cov = np.where(d.history_supports.astype(bool), np.minimum(d.fcst_point, after_firm), 0)
    fc_need = np.where(d.history_supports.astype(bool), d.fcst_point, 0)
    short = d.firm_units - firm_cov
    return {'firm_units': int(d.firm_units.sum()), 'firm_short': int(short.sum()),
            'firm_fill': round(float(firm_cov.sum() / d.firm_units.sum()), 4),
            'priority_units': int(d.prio_units.sum()), 'priority_short': int((d.prio_units - prio_cov).sum()),
            'site_items_firm_short': int((short > 0).sum()),
            'sites_firm_short': int(d.loc[short > 0, 'site_id'].nunique()),
            'fcst_units_supported': int(fc_need.sum()), 'fcst_cover_after_firm': int(fc_cov.sum()),
            'fcst_cover_rate': round(float(fc_cov.sum() / max(fc_need.sum(), 1)), 4),
            'allocated_units': int(d[ucol].sum())}
