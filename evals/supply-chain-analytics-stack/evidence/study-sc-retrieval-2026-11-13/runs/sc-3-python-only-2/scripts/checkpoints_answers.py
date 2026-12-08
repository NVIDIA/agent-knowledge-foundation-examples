# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only checkpoint lookups from the Q1/Q2 definitions (load_core)."""
import json, re
from common import *

d = load_core()
site, item, asn, stock, firm, alloc, cust = d['site'], d['item'], d['asn'], d['stock'], d['firm'], d['alloc'], d['cust']
hub = sql('select * from dim_hub')
sid = lambda nm: int(site.loc[site.site_nm == nm, 'site_id'].iloc[0])
iid = lambda desc: int(item.loc[item.item_desc == desc, 'item_id'].iloc[0])
hid = lambda nm: int(hub.loc[hub.hub_nm == nm, 'hub_id'].iloc[0])
Q = json.load(open(RUN / 'checkpoints.json'))['questions']
ans = {}
for q in Q:
    t = q['question']
    if m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t):
        s, i = sid(m[1]), iid(m[2])
        ans[q['id']] = int(alloc[(alloc.site_id == s) & (alloc.item_id == i)].qty_alloc.sum())
    elif m := re.match(r'How many units of (.+?) \(.*firmly ordered for (.+?) by', t):
        s, i = sid(m[2]), iid(m[1])
        ans[q['id']] = int(firm[(firm.site_id == s) & (firm.item_id == i)].qty_ord.sum())
    elif m := re.match(r'How many units of (.+?) will arrive at the (.+?) by', t):
        h, i = hid(m[2]), iid(m[1])
        ans[q['id']] = int(asn[(asn.hub_id == h) & (asn.item_id == i) & asn.arrives_by].qty_expected.sum())
    elif m := re.match(r'How many usable units of (.+?) \(.*are at (.+?) as of', t):
        s, i = sid(m[2]), iid(m[1])
        ans[q['id']] = int(stock[(stock.site_id == s) & (stock.item_id == i)].usable_ea.sum())
    elif 'priority-one' in t:
        ans[q['id']] = sorted(cust[cust.priority].cust_nm.tolist())
    elif 'expedite quotes' in t:
        qt = pd.read_csv(OUT / 'q1_quotes.csv')
        ans[q['id']] = sorted(qt[qt.valid_until >= NEED_BY].family.tolist())
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print({k: (v if not isinstance(v, list) or len(v) < 5 else f'{len(v)} names') for k, v in ans.items()})
