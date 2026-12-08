# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the finished analysis outputs (q1 tables, REL v3 plan)."""
import json
import re

import pandas as pd

from common import OUT, RUN, q

cp = json.loads((RUN / 'checkpoints.json').read_text())['questions']
item = q('select item_id, item_cd, item_desc, family_cd from dim_item')
site = q('select site_id, site_nm from dim_site')
hub = q('select hub_id, hub_nm from dim_hub')
supply = pd.read_parquet(OUT / 'q1_supply_by_cutoff.parquet')
stock = pd.read_parquet(OUT / 'q1_stock_usable.parquet')
firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
plan = q('select site_id, item_id, qty_alloc from alloc_line where plan_id = 2')   # REL v3 = current plan (SOP-114)
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
inputs = json.loads((OUT / 'q1_inputs.json').read_text())

iid = lambda desc: int(item.loc[item.item_desc == desc, 'item_id'].iloc[0])
sid = lambda nm: int(site.loc[site.site_nm == nm, 'site_id'].iloc[0])
hid = lambda nm: int(hub.loc[hub.hub_nm == nm, 'hub_id'].iloc[0])


def lookup(df, col, **k):
    m = df
    for c, v in k.items():
        m = m[m[c] == v]
    return int(m[col].sum())   # absent row = 0 (no arrival / no stock / no order / no plan line)


ans = {}
for c in cp:
    t = c['question']
    if m := re.match(r'How many units of (.+?) will arrive at the (.+?) by', t):
        ans[c['id']] = lookup(supply, 'expected_qty', hub_id=hid(m.group(2)), item_id=iid(m.group(1)))
    elif m := re.match(r'How many usable units of (.+?) \(.*?\) are at (.+?) as of', t):
        ans[c['id']] = lookup(stock, 'usable_ea', site_id=sid(m.group(2)), item_id=iid(m.group(1)))
    elif m := re.match(r'How many units of (.+?) \(.*?\) are firmly ordered for (.+?) by', t):
        ans[c['id']] = lookup(firm, 'firm_due', site_id=sid(m.group(2)), item_id=iid(m.group(1)))
    elif m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t):
        ans[c['id']] = lookup(plan, 'qty_alloc', site_id=sid(m.group(1)), item_id=iid(m.group(2)))
    elif 'expedite quotes still valid' in t:
        ans[c['id']] = sorted(quotes.loc[quotes.valid_until >= '2026-11-02', 'family'].unique().tolist())
    elif 'priority-one accounts' in t:
        cust = q('select cust_id, cust_nm, tier_cd from dim_customer')
        amend = [a['cust_id'] for a in inputs['contract_amendments'] if a['effective'] <= '2026-11-02']
        ans[c['id']] = sorted(cust.loc[(cust.tier_cd == 'P1') | cust.cust_id.isin(amend), 'cust_nm'].tolist())
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print({k: (v if not isinstance(v, list) or len(v) < 5 else f'{len(v)} names') for k, v in ans.items()})
