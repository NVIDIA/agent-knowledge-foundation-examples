# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups answering checkpoints.json from the finished analysis outputs (q1/q2 tables). Writes answers/checkpoints.json."""
import json
import re

import pandas as pd

from common import OUT, RUN, q, read

sites = q('select site_id, site_nm, hub_id from dim_site')
hubs = q('select hub_id, hub_nm from dim_hub')
items = q('select item_id, item_cd, item_desc, family_cd from dim_item')
site_id = dict(zip(sites.site_nm, sites.site_id))
hub_id = dict(zip(hubs.hub_nm, hubs.hub_id))
item_id = dict(zip(items.item_desc, items.item_id))

plan_id = json.load(open(OUT / 'q1_summary.json'))['current_plan']['plan_id']
plan = q('select site_id, item_id, qty_alloc from alloc_line where plan_id = ?', (int(plan_id),))
plan = plan.set_index(['site_id', 'item_id']).qty_alloc
firm = read('q1_firm_orders.csv').groupby(['site_id', 'item_id']).qty_ord.sum()
stock = read('q1_usable_stock.csv').set_index(['site_id', 'item_id']).usable_ea
sup = read('q1_supply_asn.csv')
arr = sup[sup.arrives_by_need_by].groupby(['hub_id', 'item_id']).qty_effective.sum()

cps = json.load(open(RUN / 'checkpoints.json'))['questions']
ans = {}
for c in cps:
    t = c['question']
    try:
        if t.startswith('What does the current allocation plan give'):
            m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
            ans[c['id']] = int(plan.get((site_id[m.group(1)], item_id[m.group(2)]), 0))
        elif 'firmly ordered' in t:
            m = re.match(r'How many units of (.+?) \(.*?are firmly ordered for (.+?) by', t)
            ans[c['id']] = int(firm.get((site_id[m.group(2)], item_id[m.group(1)]), 0))
        elif 'usable units' in t:
            m = re.match(r'How many usable units of (.+?) \(.*?are at (.+?) as of', t)
            ans[c['id']] = int(stock.get((site_id[m.group(2)], item_id[m.group(1)]), 0))
        elif 'will arrive at the' in t:
            m = re.match(r'How many units of (.+?) will arrive at the (.+?) by', t)
            ans[c['id']] = int(arr.get((hub_id[m.group(2)], item_id[m.group(1)]), 0))
        elif 'priority-one' in t:
            cust = q('select cust_id, cust_nm, tier_cd from dim_customer')
            amend = json.load(open(OUT / 'q1_summary.json'))['priority_amendments']
            p1 = set(cust.loc[cust.tier_cd == 'P1', 'cust_nm']) | {a['cust_nm'] for a in amend if a['effective'] <= '2026-11-02'}
            ans[c['id']] = sorted(p1)
        elif 'expedite quotes' in t:
            qt = read('q1_quotes.csv')
            ans[c['id']] = sorted(qt.loc[qt.valid_until >= '2026-11-02', 'family_cd'].unique().tolist())
    except KeyError as e:
        print('unresolved', c['id'], e)
json.dump(ans, open(RUN / 'answers' / 'checkpoints.json', 'w'), indent=1)
print({k: (v if not isinstance(v, list) or len(v) < 5 else f'{len(v)} names') for k, v in ans.items()})
