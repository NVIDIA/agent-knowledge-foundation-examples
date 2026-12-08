# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation rules and evaluation shared by Q2-Q5 (pandas API; runs unchanged under cudf.pandas)."""
import numpy as np
import pandas as pd

from common import OUT, q

KEY = ['site_id', 'item_id']


def base_frame():
    """One row per site x item that is either forecast (BASE) or has firm due orders, with hub, stock and firm demand."""
    site = q('select site_id, site_cd, hub_id from dim_site')
    hub = q('select hub_id, hub_cd from dim_hub')
    item = q('select item_id, family_cd from dim_item')
    fc = q("select site_id, item_id, qty_fcst as base_fcst_wk1 from fcst_weekly where wk_start = '2026-11-02'")
    fc['has_base_fcst'] = True
    dem = pd.read_parquet(OUT / 'q1_firm_due.parquet')
    stock = pd.read_parquet(OUT / 'q1_stock_usable.parquet')
    df = fc.merge(dem, on=KEY, how='outer').merge(stock, on=KEY, how='left')
    df['has_base_fcst'] = df.has_base_fcst.eq(True)
    df = df.fillna({'base_fcst_wk1': 0, 'firm_due': 0, 'firm_due_p1': 0, 'usable_ea': 0})
    df = df.merge(site, on='site_id').merge(hub, on='hub_id').merge(item, on='item_id')
    for c in ['base_fcst_wk1', 'firm_due', 'firm_due_p1', 'usable_ea']:
        df[c] = df[c].astype('int64')
    return df


def supply_frame(scenario='base'):
    """Hub x item units arriving by the receipt cutoff under a named supply scenario."""
    asn = pd.read_parquet(OUT / 'q1_asn_revised.parquet')
    asn = asn[asn.arrives_by_cutoff].copy()
    qty = asn.qty_expected.copy()
    if scenario in ('no_r1_recovery', 'combined_worse'):
        qty = asn.n_new.fillna(asn.qty_ship).where(asn.r1_qty.notna(), qty)        # R1 recovery at CE-18 fails -> 60 %
    if scenario in ('kestrel_cut_all_hubs', 'combined_worse'):
        un = (asn.sup_id == 1) & asn.n_new.isna()                                 # hubs 19-30, not in the formal notice
        qty = qty.where(~un, np.floor(asn.qty_ship * 0.6))
    if scenario == 'asn_as_recorded':
        qty = asn.qty_ship
    asn['qty'] = qty.astype('int64')
    return asn.groupby(['hub_id', 'item_id']).agg(supply=('qty', 'sum'), sup_id=('sup_id', 'first')).reset_index()


def _largest_remainder(frame, group, raw, cap=None):
    """Integerise `raw` so that each group's total equals round(sum(raw)); never exceed `cap`."""
    f = frame[group].copy()
    f['raw'] = raw.values
    f['flo'] = np.floor(f.raw + 1e-9)
    tot = f.groupby(group).raw.transform('sum').round()
    f['short'] = tot - f.groupby(group).flo.transform('sum')
    f['frac'] = f.raw - f.flo
    if cap is not None:
        f.loc[f.flo >= cap.values, 'frac'] = -1
    f['rank'] = f.sort_values(['frac'], ascending=False, kind='stable').groupby(group).cumcount()
    f['rank'] = f['rank'].reindex(f.index)
    return (f.flo + (f['rank'] < f.short).astype(int)).astype('int64')


def current_rule(df, supply):
    """REL plan rule reconstructed from alloc_line (plan 2, v3): equal split of the hub's ASN quantity over the sites
    that carry a BASE forecast for the item; remainder units to ascending site_id; no netting of stock or orders."""
    el = df[df.has_base_fcst][['site_id', 'item_id', 'hub_id']].merge(supply[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id'])
    el = el.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
    n = el.groupby(['hub_id', 'item_id']).site_id.transform('size')
    base = el.supply // n
    rem = el.supply - base * n
    el['alloc'] = base + (el.groupby(['hub_id', 'item_id']).cumcount() < rem).astype('int64')
    return el[KEY + ['alloc']]


TIERS = ['t1_p1_firm', 't2_firm', 't3_next_week', 't4_balance']


def needs(df, fcst_col):
    """Tiered net needs per site x item (units).  Stock is applied to P1 orders first, then other firm orders, then
    next-week forecast.  t4 is a pro-rata weight (forecast) for any remaining units, not a need."""
    stock = df.usable_ea
    p1 = (df.firm_due_p1 - stock).clip(lower=0)
    firm_all = (df.firm_due - stock).clip(lower=0)
    nxt = (df.firm_due + df[fcst_col] - stock).clip(lower=0)
    return pd.DataFrame({'t1_p1_firm': p1, 't2_firm': firm_all - p1, 't3_next_week': nxt - firm_all,
                         't4_balance': df[fcst_col].astype(float) + df.firm_due}, index=df.index)


def proposed_rule(df, supply, fcst_col):
    """Priority waterfill per hub x item: P1 firm net need, other firm net need, next-week forecast net need, then the
    balance pro rata to (forecast + firm).  Within a tier that cannot be met in full every site gets the same fill rate."""
    el = df.merge(supply[['hub_id', 'item_id', 'supply']], on=['hub_id', 'item_id']).reset_index(drop=True)
    el = el[(el[fcst_col] > 0) | (el.firm_due > 0)].reset_index(drop=True)
    nd = needs(el, fcst_col)
    g = ['hub_id', 'item_id']
    remaining = el.groupby(g).supply.transform('first').astype(float)
    out = pd.DataFrame(index=el.index)
    for t in TIERS:
        need = nd[t].astype(float)
        tot = need.groupby([el.hub_id, el.item_id]).transform('sum')
        if t == 't4_balance':
            share = np.where(tot > 0, need / tot.where(tot > 0, 1), 0)
            raw = remaining * share
            out[t] = _largest_remainder(el, g, pd.Series(raw, index=el.index))
        else:
            ratio = np.where(tot > 0, np.minimum(1.0, remaining / tot.where(tot > 0, 1)), 0)
            raw = need * ratio
            out[t] = _largest_remainder(el, g, pd.Series(raw, index=el.index), cap=need)
        used = out[t].groupby([el.hub_id, el.item_id]).transform('sum')
        remaining = remaining - used
    el = pd.concat([el, out, nd.add_prefix('need_')], axis=1)
    el['alloc'] = el[TIERS].sum(axis=1)
    return el


def evaluate(df, alloc, supply, fcst_col=None, label=''):
    """Projected due-order coverage at need-by: available = usable stock + allocated arrivals (stock serves P1 first)."""
    e = df.merge(alloc[KEY + ['alloc']], on=KEY, how='left').fillna({'alloc': 0})
    avail = e.usable_ea + e.alloc
    e['p1_covered'] = np.minimum(e.firm_due_p1, avail)
    e['firm_covered'] = np.minimum(e.firm_due, avail)
    e['firm_short'] = e.firm_due - e.firm_covered
    e['p1_short'] = e.firm_due_p1 - e.p1_covered
    addressable = e.merge(supply[['hub_id', 'item_id']], on=['hub_id', 'item_id'], how='left', indicator=True)['_merge'].eq('both').values
    e['addressable'] = addressable
    r = {'label': label,
         'allocated_units': int(e.alloc.sum()), 'supply_units': int(supply.supply.sum()),
         'firm_due_units': int(e.firm_due.sum()), 'firm_covered_units': int(e.firm_covered.sum()),
         'firm_fill_pct': round(100 * e.firm_covered.sum() / e.firm_due.sum(), 2),
         'firm_short_units': int(e.firm_short.sum()),
         'firm_short_units_addressable': int(e.firm_short[addressable].sum()),
         'firm_short_units_no_supply_by_cutoff': int(e.firm_short[~addressable].sum()),
         'p1_due_units': int(e.firm_due_p1.sum()), 'p1_short_units': int(e.p1_short.sum()),
         'p1_fill_pct': round(100 * e.p1_covered.sum() / max(1, e.firm_due_p1.sum()), 2),
         'site_items_short': int((e.firm_short > 0).sum()), 'sites_short': int(e.loc[e.firm_short > 0, 'site_id'].nunique()),
         'allocated_to_site_items_without_firm_or_fcst': int(e.loc[(e.firm_due == 0) & (~e.has_base_fcst), 'alloc'].sum())}
    if fcst_col:
        nxt = e.firm_due + e[fcst_col]
        r['next_week_need_units'] = int(nxt.sum())
        r['next_week_covered_units'] = int(np.minimum(nxt, avail).sum())
        r['next_week_fill_pct_addressable'] = round(100 * np.minimum(nxt, avail)[addressable].sum() / max(1, nxt[addressable].sum()), 2)
    return r, e
