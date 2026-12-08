# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the finished analysis outputs (no changes to answers/q* or outputs/ content)."""
import json, re
import pandas as pd
from common import *

q = json.load(open(RUN / 'checkpoints.json'))['questions']
item = read('dim_item'); site = read('dim_site'); hub = read('dim_hub'); cust = read('dim_customer')
supply = rd('q1_supply_hub_item.csv')
pos = rd('q1_site_item_position.csv')
firm = rd('q1_firm_due_lines.csv')
plan = read('alloc_plan'); al = read('alloc_line')
rel = plan[plan.status_cd == 'REL'].sort_values('version').plan_id.iloc[-1]
cur = al[al.plan_id == rel]
prio = rd('q1_customer_priority.csv')
q1 = json.load(open(OUT / 'q1_inputs.json'))

iid = lambda desc: int(item.loc[item.item_desc == desc, 'item_id'].iloc[0])
sid = lambda nm: int(site.loc[site.site_nm == nm, 'site_id'].iloc[0])
hid = lambda nm: int(hub.loc[hub.hub_nm == nm, 'hub_id'].iloc[0])
ans, trace = {}, {}
for c in q:
    t = c['question']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by', t)
    if m:
        h, i = hid(m.group(2)), iid(m.group(1))
        r = supply[(supply.hub_id == h) & (supply.item_id == i)]
        ans[c['id']] = int(r.expected_qty.sum()); trace[c['id']] = dict(hub_id=h, item_id=i, asn_qty=int(r.asn_qty.sum()), rows=len(r)); continue
    m = re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by', t)
    if m:
        s, i = sid(m.group(2)), iid(m.group(1))
        ans[c['id']] = int(firm[(firm.site_id == s) & (firm.item_id == i)].qty_ord.sum()); continue
    m = re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t)
    if m:
        s, i = sid(m.group(2)), iid(m.group(1))
        ans[c['id']] = int(pos[(pos.site_id == s) & (pos.item_id == i)].usable_ea.sum()); continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m:
        s, i = sid(m.group(1)), iid(m.group(2))
        ans[c['id']] = int(cur[(cur.site_id == s) & (cur.item_id == i)].qty_alloc.sum()); continue
    if 'priority-one' in t:
        ans[c['id']] = sorted(prio[prio.priority].cust_nm.tolist()); continue
    if 'expedite quotes' in t:
        ans[c['id']] = sorted({x['family'] for x in q1['quotes'] if x['valid_until'] >= NEED_BY}); continue

(RUN / 'answers').mkdir(exist_ok=True)
json.dump(ans, open(RUN / 'answers' / 'checkpoints.json', 'w'), indent=1)
print({k: (v if not isinstance(v, list) or len(v) < 10 else f'{len(v)} names') for k, v in ans.items()})
print(trace)
