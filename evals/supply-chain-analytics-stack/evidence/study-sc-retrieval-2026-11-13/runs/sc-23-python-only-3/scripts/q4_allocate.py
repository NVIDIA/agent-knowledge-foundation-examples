# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive (Q1 expected supply, ETA <= 2026-11-01)."""
import numpy as np
import pandas as pd
from common import *
import alloc_lib as L

BK = backend('df'); BKL = backend('lp')
c = L.candidates()
supply = rd('q1_supply_hub_item.csv')
d, held = L.proposed(c, supply)
cur, held_cur = L.current(supply)
lp = L.lp_verify(c, supply, 'q4_base')

alloc = d[d.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
assert not alloc.duplicated(['site_id', 'item_id']).any()
alloc.assign(backend=BK).to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
d.drop(columns=['w4']).assign(backend=BK).to_csv(OUT / 'q4_allocation_detail.csv', index=False)

tier_tot = {t: int(d[f'x_{t}'].sum()) for t in ['t1', 't2', 't3', 't4']}
need_tot = {t: int(d[f'need_{t}'].sum()) for t in ['t1', 't2', 't3']}
need_all = {t: int(c[f'need_{t}'].sum()) for t in ['t1', 't2', 't3']}
lp_match = {t: abs(lp['tier_units'][t] - tier_tot[t]) <= 0.5 * 1 + 1e-6 * tier_tot[t] for t in ['t1', 't2', 't3']} if lp['status'] == 0 else None
d['hub_cd'] = d.hub_id.map(read('dim_hub').set_index('hub_id').hub_cd)
by_hf = d.groupby(['hub_cd', 'family_cd']).units.sum().unstack(fill_value=0)
held_df = held[held > 0].rename('held_at_hub').reset_index().merge(L.ITEM, on='item_id')

res = dict(backend=BK, lp_backend=BKL,
           policy='T1 contract-priority firm net need -> T2 other firm net need -> T3 forecast (wk 2026-11-02) net need -> T4 remainder pro-rata to forecast; '
                  'pro-rata within tier; site may only receive from its own hub (dim_site.hub_id)',
           supply_units=int(supply.expected_qty.sum()), allocated_units=int(d.units.sum()), held_at_hub_units=int(held.sum()),
           held_at_hub_by_family=held_df.groupby('family_cd').held_at_hub.sum().to_dict(),
           tier_allocated=tier_tot, tier_need_where_supply_arrives=need_tot, tier_need_all_site_items=need_all,
           lp=lp, lp_tier_totals_match_waterfall=lp_match,
           evaluation=[L.evaluate(c, alloc, 'base: proposed'), L.evaluate(c, cur, 'base: current rule (REL v3 scaled)')],
           allocation_file='outputs/q4_allocation_proposed.csv', rows=len(alloc),
           by_hub_family={h: {f: int(v) for f, v in r.items()} for h, r in by_hf.iterrows()})
# moves vs current rule
m = alloc.merge(cur[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='outer', suffixes=('_prop', '_cur')).fillna(0)
res['diff_vs_current'] = dict(site_items_changed_gt5=int(((m.units_prop - m.units_cur).abs() > 5).sum()),
                              units_moved=int((m.units_prop - m.units_cur).clip(lower=0).sum()))
dump(res, 'q4_allocation.json')
print(json.dumps({k: v for k, v in res.items() if k != 'by_hub_family'}, indent=1, default=str))
