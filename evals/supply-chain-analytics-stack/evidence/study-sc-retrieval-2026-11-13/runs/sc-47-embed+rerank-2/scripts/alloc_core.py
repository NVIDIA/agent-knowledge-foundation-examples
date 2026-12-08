# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation core shared by Q4/Q5. Integer waterfall per hub-item (separable):
tier1 priority-contract firm net need -> tier2 other firm net need -> tier3 forecast need (equal fill ratio, i.e. pro-rata)
-> tier4 remainder pro-rata to forecast. An LP of tiers 1-3 (HiGHS; arrays saved for cuOpt) is solved as a cross-check."""
import numpy as np
import pandas as pd
from common import OUT, sql

PRIORITY_CUSTOMERS = {137: 'DOC-01407', 2445: 'DOC-01685', 1640: 'DOC-04571'}  # effective 2026-10-24; 1313 effective 2026-12-02 -> excluded


def demand_table(firm_lines, stock, fc, sites):
    """One row per eligible site-item (sites with a forecast row, i.e. the planning population)."""
    fl = firm_lines.copy()
    fl['prio'] = fl.cust_id.isin(PRIORITY_CUSTOMERS)
    f = fl.pivot_table(index=['site_id', 'item_id'], columns='prio', values='qty_ord', aggfunc='sum', fill_value=0)
    f = f.rename(columns={True: 'firm_prio', False: 'firm_other'}).reset_index()
    for c in ['firm_prio', 'firm_other']:
        if c not in f:
            f[c] = 0
    d = fc[['site_id', 'item_id', 'demand_for_alloc']].merge(f, how='left').merge(stock, how='left').merge(sites)
    d = d.fillna({'firm_prio': 0, 'firm_other': 0, 'usable_ea': 0})
    st = d.usable_ea
    d['n1'] = (d.firm_prio - st).clip(lower=0)
    st1 = (st - d.firm_prio).clip(lower=0)
    d['n2'] = (d.firm_other - st1).clip(lower=0)
    st2 = (st1 - d.firm_other).clip(lower=0)
    d['n3'] = (d.demand_for_alloc - st2).clip(lower=0)  # assumption: firm orders not netted out of the week-11-02 forecast
    return d


def _prorata_int(need, cap, capped=True):
    """Integer pro-rata of cap over need, largest remainder, ties by position.
    capped=True: never exceed need (fills need when cap >= sum(need)); capped=False: split all of cap by weight."""
    need = np.asarray(need, float)
    tot = need.sum()
    if cap <= 0 or tot <= 0:
        return np.zeros(len(need), int)
    if capped and cap >= tot:
        return np.floor(need).astype(int)
    raw = need * cap / tot
    base = np.floor(raw).astype(int)
    rem = int(round(cap - base.sum()))
    order = np.argsort(-(raw - base), kind='stable')
    base[order[:rem]] += 1
    return base


def waterfall(d, supply, tiers=('n1', 'n2', 'n3'), spill='demand_for_alloc'):
    """d: demand table; supply: DataFrame hub_id,item_id,qty. Returns d with per-tier integer allocations and 'units'."""
    d = d.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    s = supply.set_index(['hub_id', 'item_id']).qty
    out = {t: np.zeros(len(d), int) for t in list(tiers) + ['spill']}
    for (h, i), idx in d.groupby(['hub_id', 'item_id']).indices.items():
        left = int(s.get((h, i), 0))
        for t in tiers:
            need = np.ceil(d[t].to_numpy()[idx] - 1e-9)
            a = _prorata_int(need, min(left, int(need.sum())))
            out[t][idx] = a; left -= int(a.sum())
        if left > 0:  # remainder: pro-rata to forecast (fallback equal split if no forecast)
            w = d[spill].to_numpy()[idx].astype(float)
            if w.sum() <= 0:
                w = np.ones(len(idx))
            out['spill'][idx] = _prorata_int(w, left, capped=False)
    for t in out:
        d['a_' + t] = out[t]
    d['units'] = sum(out[t] for t in out)
    return d


def equal_split_rule(d, supply):
    """Current rule (REL v3): equal split of the hub-item quantity over the plan's sites, largest remainder by site_id."""
    d = d.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    s = supply.set_index(['hub_id', 'item_id']).qty
    units = np.zeros(len(d), int)
    for (h, i), idx in d.groupby(['hub_id', 'item_id']).indices.items():
        q = int(s.get((h, i), 0)); n = len(idx)
        units[idx] = q // n + (np.arange(n) < q - (q // n) * n)
    d['units'] = units
    return d


def evaluate(d, label):
    """Firm coverage = min(firm, stock + units); forecast coverage of tier-3 need."""
    firm = d.firm_prio + d.firm_other
    have = d.usable_ea + d.units
    cov_prio = np.minimum(d.firm_prio, have)
    cov_firm = np.minimum(firm, have)
    st2 = (d.usable_ea - firm).clip(lower=0)
    after_firm = (d.units - (firm - np.minimum(firm, d.usable_ea))).clip(lower=0)
    cov_fc = np.minimum(d.n3, after_firm)
    return {'policy': label, 'units_allocated': int(d.units.sum()),
            'firm_units': int(firm.sum()), 'firm_covered': int(cov_firm.sum()), 'firm_fill': round(float(cov_firm.sum() / firm.sum()), 4),
            'firm_short_units': int((firm - cov_firm).sum()), 'firm_short_site_items': int((firm > cov_firm).sum()),
            'prio_units': int(d.firm_prio.sum()), 'prio_covered': int(cov_prio.sum()),
            'fcst_need_units': round(float(d.n3.sum())), 'fcst_need_covered': round(float(cov_fc.sum())),
            'fcst_fill': round(float(cov_fc.sum() / d.n3.sum()), 4)}
