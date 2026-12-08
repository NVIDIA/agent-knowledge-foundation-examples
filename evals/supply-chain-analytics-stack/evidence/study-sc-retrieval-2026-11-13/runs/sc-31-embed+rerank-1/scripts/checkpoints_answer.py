# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the finished analysis outputs (no changes to answers/ q* or outputs/)."""
import json
import re

import pandas as pd

from common import CSV, OUT, RUN

qs = json.load(open(RUN / 'checkpoints.json'))['questions']
item = pd.read_csv(CSV / 'dim_item.csv')
site = pd.read_csv(CSV / 'dim_site.csv')
hub = pd.read_csv(CSV / 'dim_hub.csv')
asn = pd.read_csv(OUT / 'q1_asn_expected.csv')
pos = pd.read_csv(OUT / 'q1_site_item_position.csv')
al = pd.read_csv(CSV / 'alloc_line.csv')
al = al[al.plan_id == 2]  # current plan: v3 REL (q2)
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
amend = pd.read_csv(OUT / 'q1_priority_amendments.csv')
cust = pd.read_csv(CSV / 'dim_customer.csv')

iid = dict(zip(item.item_desc, item.item_id))
sid = dict(zip(site.site_nm, site.site_id))
hid = dict(zip(hub.hub_nm, hub.hub_id))
ans = {}
for q in qs:
    t, k = q['question'], q['id']
    if 'expedite quotes still valid' in t:
        ans[k] = sorted(quotes[quotes.valid_until >= '2026-11-02'].family_cd.tolist())
    elif 'priority-one accounts' in t:
        p1 = set(cust[cust.tier_cd == 'P1'].cust_id) | set(amend[amend.effective <= '2026-11-02'].cust_id)
        ans[k] = sorted(cust[cust.cust_id.isin(p1)].cust_nm.tolist())
    elif (m := re.match(r'How many units of (.+?) will arrive at the (.+?) by', t)):
        i, h = iid[m.group(1)], hid[m.group(2)]
        a = asn[(asn.item_id == i) & (asn.hub_id == h) & asn.arrives_in_time]
        ans[k] = int(a.qty_expected.sum())
    elif (m := re.match(r'How many usable units of (.+?) \(.*?\) are at (.+?) as of', t)):
        r = pos[(pos.item_id == iid[m.group(1)]) & (pos.site_id == sid[m.group(2)])]
        ans[k] = int(r.stock.sum())
    elif (m := re.match(r'How many units of (.+?) \(.*?\) are firmly ordered for (.+?) by', t)):
        r = pos[(pos.item_id == iid[m.group(1)]) & (pos.site_id == sid[m.group(2)])]
        ans[k] = int(r.firm_due.sum())
    elif (m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)):
        r = al[(al.item_id == iid[m.group(2)]) & (al.site_id == sid[m.group(1)])]
        ans[k] = int(r.qty_alloc.sum())
with open(RUN / 'answers' / 'checkpoints.json', 'w') as f:
    json.dump(ans, f, indent=1)
print({k: (v if not isinstance(v, list) or len(v) < 6 else f'{len(v)} names') for k, v in ans.items()})
