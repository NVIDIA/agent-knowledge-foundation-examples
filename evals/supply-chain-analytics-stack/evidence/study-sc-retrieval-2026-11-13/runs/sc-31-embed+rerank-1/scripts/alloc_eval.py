# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared allocation rules and coverage evaluation (pandas/numpy only, so cudf.pandas can run it unchanged)."""
import numpy as np
import pandas as pd

from common import OUT, read

KEY = ['site_id', 'item_id']


def load_position():
    pos = pd.read_csv(OUT / 'q1_site_item_position.csv')
    return pos


def plan_sites(plan_id=2):
    """Site list per hub-item used by an allocation plan (the current rule's eligible sites)."""
    al = read('alloc_line')
    al = al[al.plan_id == plan_id].merge(read('dim_site')[['site_id', 'hub_id']], how='left')
    return al


def _largest_remainder(df, share_col, total_col, group):
    """Integer split of total_col within group proportional to share_col (ties -> lower site_id first)."""
    df = df.copy()
    ssum = df.groupby(group)[share_col].transform('sum')
    raw = np.where(ssum > 0, df[total_col] * df[share_col] / ssum.where(ssum > 0, 1), 0.0)
    base = np.floor(raw + 1e-9)
    df['_base'] = base
    df['_frac'] = raw - base
    left = (df[total_col] - df.groupby(group)['_base'].transform('sum')).round().astype(int)
    df['_rank'] = df.sort_values(['_frac', 'site_id'], ascending=[False, True]).groupby(group).cumcount()
    df['units'] = (df._base + (df._rank < left)).astype(int)
    return df.drop(columns=['_base', '_frac', '_rank'])


def equal_split(supply, sites):
    """Current rule (plan v3 REL): each hub-item's arriving units split equally across the plan's sites."""
    d = sites[['site_id', 'hub_id', 'item_id']].merge(supply[['hub_id', 'item_id', 'units_in']], how='inner')
    d['w'] = 1.0
    d = d.sort_values(['hub_id', 'item_id', 'site_id'])
    d = _largest_remainder(d, 'w', 'units_in', ['hub_id', 'item_id'])
    return d[['site_id', 'item_id', 'hub_id', 'units']]


def waterfall(supply, req, levels):
    """Tiered allocation of each hub-item's units: fill level-1 gap, then level-2, ... ; within a tier units are
    rationed proportionally to each site's gap (largest remainder to integers). `levels` are cumulative
    requirement columns in req (e.g. priority firm, all firm, firm+forecast); stock is netted first.
    Any units left after the last tier go proportionally to the last level (else equally)."""
    d = req.merge(supply[['hub_id', 'item_id', 'units_in']], on=['hub_id', 'item_id'], how='inner')
    d = d.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    d['units'] = 0
    rem = d.groupby(['hub_id', 'item_id']).units_in.transform('first').astype(float)
    g = ['hub_id', 'item_id']
    for lv in levels:
        gap = (d[lv] - d.stock - d.units).clip(lower=0).astype(float)
        tot = gap.groupby([d.hub_id, d.item_id]).transform('sum')
        give_total = np.minimum(rem, tot)
        tmp = pd.DataFrame({'site_id': d.site_id, 'hub_id': d.hub_id, 'item_id': d.item_id, 'gap': gap,
                            'give': give_total})
        tmp = _largest_remainder(tmp, 'gap', 'give', g)
        d['units'] += tmp['units'].values
        rem = rem - tmp.groupby(g)['units'].transform('sum').values
    # leftover: proportional to last level (forecast-weighted); equal if no requirement at all
    w = d[levels[-1]].astype(float).where(d.groupby(g)[levels[-1]].transform('sum') > 0, 1.0)
    tmp = pd.DataFrame({'site_id': d.site_id, 'hub_id': d.hub_id, 'item_id': d.item_id, 'w': w, 'give': rem})
    tmp = _largest_remainder(tmp, 'w', 'give', g)
    d['units'] += tmp['units'].values
    return d[['site_id', 'item_id', 'hub_id', 'units']]


def coverage(alloc, pos, extra=None):
    """Projected coverage at need-by: stock + allocated receipts vs firm due (priority first), and optionally
    vs firm + an advisory forecast column. Returns per site-item frame."""
    d = pos.merge(alloc[KEY + ['units']], on=KEY, how='left').fillna({'units': 0})
    if extra is not None:
        d = d.merge(extra, on=KEY, how='left').fillna({c: 0 for c in extra.columns if c not in KEY})
    avail = d.stock + d.units
    d['cov_priority'] = np.minimum(d.firm_due_priority, avail)
    d['cov_firm'] = np.minimum(d.firm_due, avail)
    d['short_priority'] = d.firm_due_priority - d.cov_priority
    d['short_firm'] = d.firm_due - d.cov_firm
    if 'req_fcst' in d:
        d['cov_fcst_level'] = np.minimum(d.req_fcst, avail)
        d['short_fcst_level'] = d.req_fcst - d.cov_fcst_level
    return d


def summarize(c):
    out = {
        'firm_due': int(c.firm_due.sum()), 'firm_covered': int(c.cov_firm.sum()),
        'firm_coverage_pct': round(100 * c.cov_firm.sum() / max(c.firm_due.sum(), 1), 3),
        'firm_short_units': int(c.short_firm.sum()),
        'site_items_firm_short': int((c.short_firm > 0).sum()),
        'sites_firm_short': int(c.loc[c.short_firm > 0, 'site_id'].nunique()),
        'priority_due': int(c.firm_due_priority.sum()), 'priority_covered': int(c.cov_priority.sum()),
        'priority_coverage_pct': round(100 * c.cov_priority.sum() / max(c.firm_due_priority.sum(), 1), 3),
        'priority_short_units': int(c.short_priority.sum()),
        'allocated_units': int(c.units.sum()),
    }
    if 'req_fcst' in c:
        out['firm_plus_fcst_req'] = int(c.req_fcst.sum())
        out['firm_plus_fcst_covered'] = int(c.cov_fcst_level.sum())
        out['firm_plus_fcst_coverage_pct'] = round(100 * c.cov_fcst_level.sum() / max(c.req_fcst.sum(), 1), 3)
    return out
