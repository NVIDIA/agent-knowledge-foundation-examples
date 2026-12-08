# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive (Kestrel FRAME/SENSOR, binding revised quantities, ETA <= 2026-11-01).
LP via scipy/HiGHS (CPU control for cuOpt); LP arrays saved in outputs/ for a cuOpt replay."""
import json
import numpy as np, pandas as pd
from common import *
from alloc_lib import solve_lp, equal_split, metrics


def load_site_items():
    si = pd.read_csv(OUT / 'q3_site_item_exposure.csv')
    si['demand_wk2'] = si.fcst_wk_2026_11_02
    return si[['site_id', 'item_id', 'family_cd', 'hub_id', 'hub_cd', 'usable_ea', 'firm_due', 'firm_priority',
               'week_demand', 'demand_wk2', 'fcst_wk_2026_10_26', 'fcst_p80_wk_2026_10_26', 'history_supports_model']]


if __name__ == '__main__':
    si = load_site_items()
    asn = pd.read_csv(OUT / 'q1_expected_supply_asn.csv')
    win = asn[asn.arrives_in_window & (asn.sup_id == KESTREL)]
    supply = win.groupby(['hub_id', 'item_id']).qty_expected.sum()
    prop, info, _ = solve_lp(si, supply, save_arrays=str(OUT / 'q4_lp'))
    cur = equal_split(si, supply)
    # supply that no carrying site can use (hub-item with in-window ASN but no site carrying the item)
    carried_hi = set(map(tuple, si[['hub_id', 'item_id']].drop_duplicates().values))
    orphan = win[[(h, i) not in carried_hi for h, i in zip(win.hub_id, win.item_id)]]
    # validation
    chk = prop.groupby(['hub_id', 'item_id']).agg(a=('alloc', 'sum'), s=('supply', 'first'))
    assert (chk.a <= chk.s).all() and (prop.alloc >= 0).all()
    assert not prop.duplicated(['site_id', 'item_id']).any()
    alloc = prop[prop.alloc > 0][['site_id', 'item_id', 'alloc']].rename(columns={'alloc': 'units'}).sort_values(['site_id', 'item_id'])
    alloc.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
    detail = prop.merge(cur[['site_id', 'item_id', 'alloc']].rename(columns={'alloc': 'alloc_current_rule'}), on=['site_id', 'item_id'])
    save(detail.drop(columns=['h']), 'q4_allocation_detail.csv')
    by_hf = detail.groupby(['hub_cd', 'family_cd'])[['alloc', 'alloc_current_rule']].sum().reset_index()
    save(by_hf, 'q4_allocation_by_hub_family.csv')
    m_prop, m_cur = metrics(prop), metrics(cur)
    pri = detail[detail.firm_priority > 0][['site_id', 'item_id', 'family_cd', 'hub_cd', 'firm_priority', 'firm_due', 'usable_ea', 'alloc', 'alloc_current_rule']]
    out = {'backend': f'{backend()}; {info["solver"]}', 'lp': info,
           'lp_arrays': ['outputs/q4_lp_A_ub.npz', 'outputs/q4_lp_vectors.npz'],
           'supply_in_window_units': int(win.qty_expected.sum()), 'allocated_units': int(alloc.units.sum()),
           'unallocatable_units_no_carrying_site': int(orphan.qty_expected.sum()), 'unallocatable_hub_items': len(orphan),
           'allocation_rows': len(alloc), 'proposed': m_prop, 'current_rule_same_inputs': m_cur,
           'priority_site_items': pri.to_dict('records'),
           'by_hub_family': {h: {f: int(v) for f, v in g.set_index('family_cd').alloc.items()} for h, g in by_hf.groupby('hub_cd')},
           'evidence_class': 'recommended allocation (proposal for human review); forecasts are modeled, firm orders observed'}
    write_json(out, 'q4_allocation_summary.json')
    print(json.dumps({k: v for k, v in out.items() if k != 'by_hub_family'}, indent=1, default=str))
