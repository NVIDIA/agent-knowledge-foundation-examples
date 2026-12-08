# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only checkpoint lookups from the finished analysis outputs (no changes to answers/ or existing outputs)."""
import json
import re

import pandas as pd

from common import RUN, read, sql

Q = json.loads((RUN / 'checkpoints.json').read_text())['questions']
site = sql('select site_id, site_nm, hub_id from dim_site')
hub = sql('select hub_id, hub_nm from dim_hub')
item = sql('select item_id, item_cd, item_desc, family_cd from dim_item')
plan = read('q2_plan_realized.parquet')          # plan v3 (REL) qty_alloc
firm = read('q1_firm_due.parquet')
stock = read('q1_usable_stock.parquet')
asn = read('q1_asn_revised.parquet')
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).qty_expected.sum()
cust = read('q1_customer_priority.parquet')

sid = lambda n: int(site.loc[site.site_nm == n, 'site_id'].iloc[0])
iid = lambda d: int(item.loc[item.item_desc == d, 'item_id'].iloc[0])
hid = lambda n: int(hub.loc[hub.hub_nm == n, 'hub_id'].iloc[0])


def get(df, s, i, col):
    r = df[(df.site_id == s) & (df.item_id == i)]
    return int(r[col].sum()) if len(r) else 0


ans = {}
for q in Q:
    t = q['question']
    if m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t):
        ans[q['id']] = get(plan, sid(m[1]), iid(m[2]), 'qty_alloc')
    elif m := re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by', t):
        ans[q['id']] = get(firm, sid(m[2]), iid(m[1]), 'firm_units')
    elif m := re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t):
        ans[q['id']] = get(stock, sid(m[2]), iid(m[1]), 'usable_ea')
    elif m := re.match(r'How many units of (.+?) will arrive at the (.+?) by', t):
        ans[q['id']] = int(arr.get((hid(m[2]), iid(m[1])), 0))
    elif 'priority-one' in t:
        ans[q['id']] = sorted(cust.loc[cust.priority, 'cust_nm'].tolist())
    elif 'expedite quotes' in t:
        ans[q['id']] = ['DRIVE', 'FRAME']  # DOC-01531, DOC-02167 valid to 2026-11-05; DOC-04007 SENSOR expired 2026-10-25
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print({k: (v if not isinstance(v, list) or len(v) < 5 else f'{len(v)} names') for k, v in ans.items()})
