# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of the units that will actually arrive by 2026-11-02 (governing quantities, ETA <= 2026-11-01).
LP (HiGHS, CPU control for cuOpt) -> integer allocation; compared with the current equal-split rule on identical inputs.
Outputs: outputs/q4_allocation_proposed.csv (site_id,item_id,units), outputs/q4_allocation_detail.parquet,
         outputs/q4_lp_base_A_ub.npz + _vectors.npz (cuOpt-ready arrays), outputs/q4_summary.json"""
import numpy as np
import pandas as pd

from alloc_lib import equal_split, evaluate, solve
from common import OUT, backend, read, write_json


def build_universe():
    base = pd.read_parquet(OUT / 'q1_site_item.parquet')
    fc = pd.read_parquet(OUT / 'q4_forecast.parquet')[['site_id', 'item_id', 'fcst_model', 'fcst_p90', 'history_supported']]
    sup = pd.read_parquet(OUT / 'q1_hub_item_supply.parquet')
    u = base.merge(fc, on=['site_id', 'item_id'], how='left').fillna({'fcst_model': 0, 'fcst_p90': 0, 'history_supported': False})
    u['stocking'] = True   # site-items present in the site/item master data (stock, forecast or orders)
    u['P'] = u.net_priority_need
    u['F'] = u.net_firm_need - u.P
    u['D'] = (u.fcst_model - (u.usable_ea - u.firm_due).clip(lower=0)).clip(lower=0)
    u['share_w'] = u.fcst_model.astype(float)
    keep = u.set_index(['hub_id', 'item_id']).index.isin(sup.set_index(['hub_id', 'item_id']).index) | (u.net_firm_need > 0)
    return u[keep].reset_index(drop=True), sup


def full_frame(alloc):
    """All site-items (incl. those outside the LP universe, whose firm due is covered by stock) with allocated units."""
    base = pd.read_parquet(OUT / 'q1_site_item.parquet')
    fc = pd.read_parquet(OUT / 'q4_forecast.parquet')[['site_id', 'item_id', 'fcst_model']]
    f = base.merge(fc, on=['site_id', 'item_id'], how='left').fillna({'fcst_model': 0})
    f = f.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    return f


def supply_table(asn_df):
    w = asn_df[asn_df.in_window]
    return w.groupby(['hub_id', 'item_id'], as_index=False).qty_governing.sum().rename(columns={'qty_governing': 'S'})


if __name__ == '__main__':
    u, sup = build_universe()
    asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
    S = supply_table(asn)
    alloc, info = solve(u, S, save_arrays=str(OUT / 'q4_lp_base'))
    assert alloc is not None, info
    rule = equal_split(u, S)
    ev_lp, ev_rule = evaluate(full_frame(alloc), 'proposed LP'), evaluate(full_frame(rule), 'current equal-split rule')
    # units arriving at hub-items with no stocking or demanding site: not assignable to a site -> held at hub
    in_u = S.merge(u[['hub_id', 'item_id']].drop_duplicates(), on=['hub_id', 'item_id'], how='left', indicator=True)
    held = in_u[in_u._merge == 'left_only']
    out_csv = alloc.loc[alloc.units > 0, ['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
    out_csv.to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
    alloc.to_parquet(OUT / 'q4_allocation_detail.parquet', index=False)
    rule[['site_id', 'item_id', 'units']].to_parquet(OUT / 'q4_allocation_current_rule.parquet', index=False)
    # independent validation
    site = read('dim_site')
    v = out_csv.merge(site[['site_id', 'hub_id']], on='site_id').groupby(['hub_id', 'item_id'], as_index=False).units.sum().merge(S, on=['hub_id', 'item_id'], how='left')
    val = {'rows': len(out_csv), 'units': int(out_csv.units.sum()), 'arriving_units_in_window': int(S.S.sum()),
           'held_at_hub_no_site': int(held.S.sum()), 'held_hub_items': len(held),
           'hub_items_over_supply': int((v.units > v.S).sum()), 'rows_without_supply': int(v.S.isna().sum()),
           'negative_units': int((out_csv.units < 0).sum()), 'duplicate_keys': int(out_csv.duplicated(['site_id', 'item_id']).sum()),
           'allocated_plus_held_equals_arriving': int(out_csv.units.sum() + held.S.sum()) == int(S.S.sum())}
    # hub x family table
    hf = alloc.groupby(['hub_id', 'family_cd']).units.sum().reset_index().merge(read('dim_hub'), on='hub_id')
    by_hub_family = {h: {f: int(x) for f, x in g.set_index('family_cd').units.items()} for h, g in hf.groupby('hub_cd')}
    comp = alloc[['site_id', 'item_id', 'units', 'p', 'f', 'd']].merge(rule[['site_id', 'item_id', 'units']].rename(columns={'units': 'rule_units'}), on=['site_id', 'item_id'])
    moved = int((comp.units - comp.rule_units).clip(lower=0).sum())
    summary = {'backend': backend('cuDF'), 'lp': info,
               'inputs': {'supply': 'governing ASN qty (DOC-07593 + DOC-07361 over asn table), ETA <= 2026-11-01',
                          'firm': 'SOP-114 firm due (R/STD, req_dt <= 2026-11-02) net of usable stock; priority accounts per in-force amendments',
                          'forecast': 'q4_forecast Ridge point for week 2026-11-02 (history-supported series only); planner BASE not used',
                          'D_definition': 'forecast-week need = max(0, model forecast - stock left after firm due orders); assumption: firm due orders are incremental to the next-week forecast'},
               'needs': {'P_priority': int(u.P.sum()), 'F_firm': int(u.F.sum()), 'D_forecast': int(u.D.sum())},
               'filled_continuous': {'p': round(float(alloc.p.sum()), 1), 'f': round(float(alloc.f.sum()), 1), 'd': round(float(alloc.d.sum()), 1)},
               'surplus_units_shared_pro_rata_to_forecast': int(alloc.surplus_raw_int.sum()),
               'validation': val, 'evaluation': [ev_rule, ev_lp],
               'units_moved_vs_current_rule': moved,
               'by_hub_family': by_hub_family}
    write_json('q4_summary.json', summary)
    import json; print(json.dumps({k: v for k, v in summary.items() if k != 'by_hub_family'}, indent=1, default=str))
