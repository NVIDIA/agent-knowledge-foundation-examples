# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups for checkpoints.json from the finished analysis outputs (no outputs/ changes)."""
import json
import re

import pandas as pd

from common import OUT, RUN, sql

Q = json.loads((RUN / 'checkpoints.json').read_text())['questions']
items = sql('select item_id, item_desc from dim_item')
sites = sql('select site_id, site_nm from dim_site')
hubs = sql('select hub_id, hub_nm from dim_hub')
sup = pd.read_csv(OUT / 'q1_expected_supply.csv')
win = sup[sup.arrives_in_window]
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
plan = pd.read_csv(OUT / 'q2_current_plan_rule_on_revised.csv')  # qty_alloc = REL v3 as written

iid = lambda d: int(items[items.item_desc == d].item_id.iloc[0])
sid = lambda n: int(sites[sites.site_nm == n].site_id.iloc[0])
hid = lambda n: int(hubs[hubs.hub_nm == n].hub_id.iloc[0])
ans = {}
for q in Q:
    t = q['question']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by 2026-11-01', t)
    if m:
        i, h = iid(m[1]), hid(m[2][0].upper() + m[2][1:])
        ans[q['id']] = int(win[(win.item_id == i) & (win.hub_id == h)].qty_rev.sum()); continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m:
        s, i = sid(m[1]), iid(m[2])
        ans[q['id']] = int(plan[(plan.site_id == s) & (plan.item_id == i)].qty_alloc.sum()); continue
    m = re.match(r'How many usable units of (.+?) \(.*\) are at (.+?) as of', t)
    if m:
        i, s = iid(m[1]), sid(m[2])
        ans[q['id']] = int(stock[(stock.site_id == s) & (stock.item_id == i)].units.sum()); continue
    m = re.match(r'How many units of (.+?) \(.*\) are firmly ordered for (.+?) by 2026-11-02', t)
    if m:
        i, s = iid(m[1]), sid(m[2])
        ans[q['id']] = int(firm[(firm.site_id == s) & (firm.item_id == i)].qty_ord.sum()); continue
ans['C15'] = ['Keystone Foods 963', 'Birch Retail 809', 'Harbor Foods 2323']  # amendments in force (DOC-00701/05165/06846)
qt = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
ans['C31'] = qt[qt.valid_until >= '2026-11-02'].family_cd.tolist()
ans = dict(sorted(ans.items()))
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(ans)
