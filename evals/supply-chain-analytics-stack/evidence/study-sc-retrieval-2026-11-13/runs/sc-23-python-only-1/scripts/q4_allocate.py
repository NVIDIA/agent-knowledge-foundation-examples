# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive by 2026-11-01 (formal notice + R1 quantities).
Tiers: (1) contract-priority firm orders, (2) other firm due orders, (3) forecast week 2026-10-26 net of stock,
then (4) remaining units pre-positioned pro-rata to forecast week 2026-11-02. LP via SciPy HiGHS (CPU control for cuOpt)."""
import json
import pandas as pd
from common import sql, OUT, backend, write_json
from alloc_lib import site_needs, build_allocation, evaluate, metrics

site = sql('select site_id, hub_id from dim_site'); item = sql('select item_id, family_cd from dim_item'); hub = sql('select hub_id, hub_cd from dim_hub')
asn = pd.read_parquet(OUT / 'q1_asn_expected.parquet'); arr = asn[asn.arrives_by_cutoff]
stock = pd.read_parquet(OUT / 'q1_usable_stock_site_item.parquet'); firm = pd.read_parquet(OUT / 'q1_firm_due_lines.parquet')
fc = pd.read_parquet(OUT / 'q4_forecast_site_item.parquet')
needs = site_needs(stock, firm, fc.rename(columns={'fcst_wk1': 'fcst'}))
supply = arr[['hub_id', 'item_id']].assign(qty=arr.qty_expected)
alloc, hi, info = build_allocation(supply, needs, site, prepos_weight=fc[['site_id', 'item_id']].assign(w=fc.fcst_wk2),
                                   lp_save=OUT / 'q4_lp_arrays_cuopt.npz')
alloc = alloc.astype({'units': int})
alloc[['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id']).to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
alloc.to_parquet(OUT / 'q4_proposed_allocation_tiers.parquet', index=False)
hi.to_parquet(OUT / 'q4_hub_item_tiers.parquet', index=False)
# validation
tot = dict(arriving_expected=int(supply.qty.sum()), allocated=int(alloc.units.sum()), held_at_hub=int(hi.held_at_hub.sum()))
assert tot['allocated'] + tot['held_at_hub'] == tot['arriving_expected']
assert not alloc.duplicated(['site_id', 'item_id']).any() and (alloc.units >= 0).all()
chk = alloc.merge(site, on='site_id').groupby(['hub_id', 'item_id']).units.sum().reset_index().merge(supply, on=['hub_id', 'item_id'], how='left')
assert chk.qty.notna().all() and (chk.units <= chk.qty).all(), 'site allocation exceeds hub arrival'
ev = evaluate(alloc[['site_id', 'item_id', 'units']], needs, site, item)
m = metrics(ev)
bhf = alloc.merge(site, on='site_id').merge(hub, on='hub_id').merge(item, on='item_id').pivot_table(index='hub_cd', columns='family_cd', values='units', aggfunc='sum', fill_value=0)
bhf.to_csv(OUT / 'q4_proposed_by_hub_family.csv')
tiers = {c: int(alloc[c].sum()) for c in alloc.columns if c.startswith(('need_', 'prepos'))}
held = hi[hi.held_at_hub > 0].merge(hub, on='hub_id').merge(item, on='item_id')
fam_need = hi.merge(item, on='item_id').groupby('family_cd')[['qty', 'need_prio', 'need_firm', 'need_fcst', 'A_need_prio', 'A_need_firm', 'A_need_fcst', 'leftover']].sum().reset_index()
out = dict(backend=backend('cuDF') + '; ' + backend('cuOpt'), lp=info, lp_arrays='outputs/q4_lp_arrays_cuopt.npz', totals=tot, units_by_tier=tiers,
           metrics=m, family_supply_vs_need=fam_need.to_dict('records'),
           held_at_hub=dict(hub_items=len(held), units=int(held.held_at_hub.sum()), reason='no site at the hub carries the item (no sales/forecast/firm order)'),
           forecast_identity=dict(model='random_forest (scikit-learn, CPU control for cuML)', origin='2026-10-19', wk1='2026-10-26', wk2='2026-11-02',
                                  evidence='outputs/q4_forecast_summary.json'),
           assumptions=['firm orders are additive to forecast store demand (they are B2B order lines; forecast is from sales history)',
                        'usable stock nets against priority firm, then other firm, then forecast week 2026-10-26',
                        'within a tier, a hub-item is shared by equal fill ratio; integer units by largest remainder',
                        'units beyond week-1 need are pre-positioned by week-2 forecast (advisory)',
                        'Kestrel ASNs not listed in KCL-2026-118 (hubs 19-30) kept at ASN quantity'])
write_json('q4_allocation_summary.json', out)
print(json.dumps(out, indent=1, default=str)[:5000])
