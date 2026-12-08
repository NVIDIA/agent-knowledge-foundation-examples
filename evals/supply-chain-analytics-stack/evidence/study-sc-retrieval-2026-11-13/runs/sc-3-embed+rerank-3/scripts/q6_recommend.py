# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the recommendation: hub x family totals, P1 customer line coverage, Kestrel-family stress view."""
import json
import numpy as np
import pandas as pd
from common import OUT, q, dump, backend
from alloc_lib import proposed
from q4_allocate import build_inputs, supply_from

item = q('select item_id,family_cd from dim_item'); hub = q('select hub_id,hub_cd from dim_hub')
site = q('select site_id,hub_id from dim_site')
alloc = pd.read_csv(OUT / 'q4_proposed_allocation.csv')
hf = alloc.merge(site, on='site_id').merge(hub, on='hub_id').merge(item, on='item_id').groupby(['hub_cd', 'family_cd']).units.sum()
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in hf.groupby(level=0)}
assert sum(sum(v.values()) for v in by_hub_family.values()) == alloc.units.sum()

# line-level fulfilment at each site-item: P1 lines first, then by requested date (site instruction, proposed)
lines = pd.read_parquet(OUT / 'q1_order_lines.parquet')
firm = lines[lines.firm].copy()
stock = pd.read_parquet(OUT / 'q1_stock_by_status.parquet')[['site_id', 'item_id', 'usable']]
cur = pd.read_parquet(OUT / 'q2_current_rule_on_revised_supply.parquet')[['site_id', 'item_id', 'units']].rename(columns={'units': 'cur'})
pos = stock.merge(alloc.rename(columns={'units': 'prop'}), how='outer', on=['site_id', 'item_id']).merge(cur, how='outer', on=['site_id', 'item_id']).fillna(0)
firm = firm.merge(pos, on=['site_id', 'item_id'], how='left').fillna({'usable': 0, 'prop': 0, 'cur': 0})
firm = firm.sort_values(['site_id', 'item_id', 'p1', 'req_dt', 'so_id', 'line_no'], ascending=[True, True, False, True, True, True])
firm['cum'] = firm.groupby(['site_id', 'item_id']).qty_ord.cumsum()
for col in ('prop', 'cur'):
    avail = firm.usable + firm[col]
    firm[f'filled_{col}'] = np.clip(avail - (firm.cum - firm.qty_ord), 0, firm.qty_ord)
firm.to_parquet(OUT / 'q6_firm_line_fulfilment.parquet')
amended = [4430, 5442, 2005, 5652]
cust = q('select cust_id,cust_nm,tier_cd from dim_customer')
p1c = firm[firm.p1 | firm.cust_id.isin(amended)].groupby('cust_id').agg(lines=('qty_ord', 'size'), due=('qty_ord', 'sum'),
                                                                        filled_proposed=('filled_prop', 'sum'), filled_current=('filled_cur', 'sum')).reset_index().merge(cust, on='cust_id')
p1c['short_proposed'] = p1c.due - p1c.filled_proposed
am = firm[firm.cust_id.isin(amended)][['cust_id', 'so_id', 'line_no', 'site_id', 'item_id', 'req_dt', 'qty_ord', 'p1', 'usable', 'prop', 'cur', 'filled_prop', 'filled_cur']]
am.to_csv(OUT / 'q6_amended_customer_lines.csv', index=False)
p1c.to_csv(OUT / 'q6_p1_customer_coverage.csv', index=False)
p1_short_lines = firm[firm.p1 & (firm.filled_prop < firm.qty_ord)].merge(site, on='site_id').merge(hub, on='hub_id')
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
arr = asn[asn.arrives].groupby(['hub_id', 'item_id']).size().rename('n_arr').reset_index()
anya = asn.groupby(['hub_id', 'item_id']).eta_dt.min().rename('first_eta').reset_index()
p1_short_lines = p1_short_lines.merge(arr, how='left').merge(anya, how='left')
p1_short_lines['reason'] = np.where(p1_short_lines.n_arr.notna(), 'arriving supply insufficient',
                                    np.where(p1_short_lines.first_eta.notna(), 'first ASN after 2026-11-01', 'no ASN for hub-item'))
p1_short_lines.to_csv(OUT / 'q6_p1_short_lines.csv', index=False)

# Kestrel families under stress (proposed policy): forecast cover in FRAME/SENSOR
sc = pd.read_csv(OUT / 'q5_scenarios.csv')
dump('q6_summary.json', {
    'backend': backend(), 'by_hub_family': by_hub_family, 'units_allocated': int(alloc.units.sum()),
    'p1_customers_with_due_lines': int(len(p1c)), 'p1_customers_fully_filled_proposed': int((p1c.short_proposed == 0).sum()),
    'p1_due_units': int(p1c[p1c.tier_cd.eq('P1') | p1c.cust_id.isin([4430, 5442, 2005])].due.sum()),
    'p1_line_short_reasons': p1_short_lines.groupby('reason').qty_ord.agg(['size', 'sum']).to_dict(),
    'p1_short_units_proposed': int((p1_short_lines.qty_ord - p1_short_lines.filled_prop).sum()),
    'amended_customers': p1c[p1c.cust_id.isin(amended)].to_dict('records'),
    'scenario_table': sc.to_dict('records')})
print(p1c[p1c.cust_id.isin(amended)].to_string()); print(am.to_string())
print(p1_short_lines.groupby('reason').apply(lambda d: (d.qty_ord - d.filled_prop).sum()))
print(len(p1c), (p1c.short_proposed == 0).sum(), p1c.due.sum(), p1c.filled_proposed.sum(), p1c.filled_current.sum())
