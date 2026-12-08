# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups for checkpoints.json from existing outputs (no changes to outputs/ or answers q1-q6)."""
import json
import re
import pandas as pd
from common import OUT, RUN, sql

Q = json.load(open(RUN / 'checkpoints.json'))['questions']
item = sql("select item_id, item_desc, family_cd from dim_item")
site = sql("select site_id, site_nm from dim_site")
hub = sql("select hub_id, hub_nm from dim_hub")
sup = pd.read_csv(OUT / 'q1_supply_hub_item.csv')
firm = pd.read_csv(OUT / 'q1_firm_due.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
plan = pd.read_csv(OUT / 'q2_current_plan_lines.csv')
pc = pd.read_csv(OUT / 'q4_priority_contracts.csv')
quotes = pd.read_csv(OUT / 'q5_quotes.csv')


def iid(name):
    return int(item.loc[item['item_desc'] == name, 'item_id'].iloc[0])


def sid(name):
    return int(site.loc[site['site_nm'] == name, 'site_id'].iloc[0])


def look(df, col, **k):
    m = df
    for c, v in k.items():
        m = m[m[c] == v]
    return int(m[col].sum()) if len(m) else 0


ans = {}
for q in Q:
    t = q['question']
    if m := re.match(r'How many units of (.+?) will arrive at the (.+?) by', t):
        h = int(hub.loc[hub['hub_nm'] == m.group(2), 'hub_id'].iloc[0])
        ans[q['id']] = look(sup, 'arriving', hub_id=h, item_id=iid(m.group(1)))
    elif m := re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by', t):
        ans[q['id']] = look(firm, 'firm_due', site_id=sid(m.group(2)), item_id=iid(m.group(1)))
    elif m := re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t):
        ans[q['id']] = look(stock, 'usable_ea', site_id=sid(m.group(2)), item_id=iid(m.group(1)))
    elif m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t):
        ans[q['id']] = look(plan, 'qty_alloc', site_id=sid(m.group(1)), item_id=iid(m.group(2)))
    elif 'priority-one' in t:
        ans[q['id']] = pc.loc[pc['effective'] <= '2026-11-02', 'cust_nm'].tolist()
    elif 'expedite quotes' in t:
        ans[q['id']] = sorted(quotes.loc[quotes['valid_until'] >= '2026-11-02', 'family_cd'].unique().tolist())
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(ans)
