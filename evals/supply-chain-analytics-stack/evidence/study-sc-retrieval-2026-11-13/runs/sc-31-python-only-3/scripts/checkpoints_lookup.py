# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups for checkpoint questions, from the Q1/Q2 outputs (no outputs/ files written)."""
import json
import re
import sys

import pandas as pd

sys.path.insert(0, 'scripts')
from common import OUT, sql  # noqa: E402

qs = json.load(open('checkpoints.json'))['questions']
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
stock = pd.read_parquet(OUT / 'q1_stock_usable.parquet')
firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
amend = pd.read_csv(OUT / 'q1_contract_amendments.csv')
items = sql('select item_id, item_desc, item_cd from dim_item')
sites = sql('select site_id, site_nm from dim_site')
hubs = sql('select hub_id, hub_nm from dim_hub')
plan = sql("select site_id, item_id, qty_alloc from alloc_line where plan_id = (select plan_id from alloc_plan "
           "where status_cd='REL' order by version desc limit 1)")
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).qty_effective.sum()


def item_id(q):
    m = re.search(r'((?:Sensor|Frame|Hub|Cable|Ctrl|Drive|Panel|Mount) assembly \d+)', q)
    return int(items.loc[items.item_desc == m.group(1), 'item_id'].iloc[0])


def site_id(q):
    m = re.search(r'(\w+ DC \d+)', q)
    return int(sites.loc[sites.site_nm == m.group(1), 'site_id'].iloc[0])


ans = {}
for q in qs:
    t, i = q['question'], q['id']
    if 'expedite quotes' in t:
        ans[i] = sorted(quotes.loc[quotes.valid_until >= '2026-11-02', 'family_cd'].tolist())
    elif 'priority-one' in t:
        ans[i] = amend.loc[amend.effective <= '2026-11-02', 'cust_nm'].tolist()
    elif 'will arrive at' in t:
        hub = re.search(r'the (\w+ hub \d+)', t).group(1)
        h = int(hubs.loc[hubs.hub_nm == hub, 'hub_id'].iloc[0])
        ans[i] = int(arr.get((h, item_id(t)), 0))
    elif 'usable units' in t:
        s = stock[(stock.site_id == site_id(t)) & (stock.item_id == item_id(t))]
        ans[i] = int(s.usable_units.sum())
    elif 'firmly ordered' in t:
        f = firm[(firm.site_id == site_id(t)) & (firm.item_id == item_id(t))]
        ans[i] = int(f.firm_units.sum())
    elif 'current allocation plan' in t:
        p = plan[(plan.site_id == site_id(t)) & (plan.item_id == item_id(t))]
        ans[i] = int(p.qty_alloc.sum())
json.dump(ans, open('answers/checkpoints.json', 'w'), indent=1)
print(ans)
