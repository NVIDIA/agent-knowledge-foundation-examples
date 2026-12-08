# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of revised arriving supply (base case) and comparison with today's rule."""
import json
import numpy as np
import pandas as pd
from common import q, OUT, save_json, backend
from alloc_lp import build_need, solve, evaluate

so = pd.read_csv(OUT / 'q1_so_lines_classified.csv'); sof = so[so.firm_due]
CONTRACT_P1 = [963, 809, 2323]   # DOC-00701, DOC-05165, DOC-06846 effective 2026-10-24; 5297 (DOC-02689) effective 2026-12-02 -> not priority now
sof = sof.assign(cls=np.select([sof.cust_id.isin(CONTRACT_P1), sof.tier_cd == 'P1'], ['contract', 'master_p1'], 'other'))
firm_cls = sof.groupby(['site_id', 'item_id', 'cls'], as_index=False).qty_ord.sum().rename(columns={'qty_ord': 'qty'})
usable = pd.read_csv(OUT / 'q1_usable_stock.csv'); fc = pd.read_csv(OUT / 'q4_forecast_wk1.csv')
sites = q("select site_id,hub_id from dim_site"); items = q("select item_id,family_cd from dim_item"); hubs = q("select hub_id,hub_cd from dim_hub")
need = build_need(firm_cls, usable, fc, sites)
need.to_csv(OUT / 'q4_need_table.csv', index=False)

asn = pd.read_csv(OUT / 'q1_supply_asn_revised.csv'); arr = asn[asn.arrives_by_cutoff]
supply = arr[['hub_id', 'item_id']].assign(qty=arr.qty_expected)
alloc, seg, exp, meta, arrays, hi = solve(need, supply)
np.savez_compressed(OUT / 'q4_lp_arrays_base.npz', **arrays)

# conservation: allocated + hub reserve == arriving, per hub-item
chk = supply.merge(alloc.groupby(['hub_id', 'item_id']).units.sum().reset_index(), on=['hub_id', 'item_id'], how='left').fillna(0)
chk['reserve'] = chk.qty - chk.units
assert (chk.reserve >= 0).all()
chk.merge(items, on='item_id').merge(hubs, on='hub_id').to_csv(OUT / 'q4_hub_item_balance.csv', index=False)
alloc[['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id']).to_csv(OUT / 'q4_proposed_allocation.csv', index=False)

cur = pd.read_csv(OUT / 'q2_current_rule_on_revised_supply.csv')
by_hf = alloc.merge(items, on='item_id').merge(hubs, on='hub_id').pivot_table(index='hub_cd', columns='family_cd', values='units', aggfunc='sum', fill_value=0)
out = {'backend': backend(), 'lp': meta, 'lp_arrays': 'outputs/q4_lp_arrays_base.npz',
       'need_definition': {'firm': 'firm_due (R/STD, req<=2026-11-02) net of usable stock; stock serves contract P1, then master P1, then other',
                           'advisory': 'ceil(model forecast wk 2026-11-02) net of stock left after firm; 0 where history insufficient'},
       'supply_arriving_revised': int(supply.qty.sum()), 'allocated': int(alloc.units.sum()), 'hub_reserve_unallocated': int(chk.reserve.sum()),
       'reserve_by_family': chk.merge(items, on='item_id').groupby('family_cd').reserve.sum().astype(int).to_dict(),
       'segments': seg.to_dict('index'),
       'proposed': evaluate(need, alloc), 'current_rule_same_supply': evaluate(need, cur),
       'by_hub_family': {h: {f: int(v) for f, v in r.items()} for h, r in by_hf.iterrows()},
       'rows': len(alloc)}
save_json('q4_allocation.json', out)
print(json.dumps({k: v for k, v in out.items() if k != 'by_hub_family'}, indent=1, default=str))
