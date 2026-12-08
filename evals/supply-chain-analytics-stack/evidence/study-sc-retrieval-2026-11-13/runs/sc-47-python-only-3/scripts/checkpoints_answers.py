# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the finished analysis outputs (q1 tables, REL plan v3)."""
import json
import re

import pandas as pd

from common import RUN, OUT, con, q

c = con()
item = q('select item_id, item_desc, family_cd from dim_item', c)
site = q('select site_id, site_nm from dim_site', c)
hub = q('select hub_id, hub_nm from dim_hub', c)
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
stock = pd.read_parquet(OUT / 'q1_usable_stock.parquet')
plan = q('select site_id, item_id, qty_alloc from alloc_line where plan_id=2', c)  # REL v3
prio = pd.read_csv(OUT / 'q1_priority_customers.csv')

iid = lambda n: int(item.loc[item.item_desc == n, 'item_id'].iloc[0])
sid = lambda n: int(site.loc[site.site_nm == n, 'site_id'].iloc[0])
hid = lambda n: int(hub.loc[hub.hub_nm == n, 'hub_id'].iloc[0])

ans = {}
for qq in json.loads((RUN / 'checkpoints.json').read_text())['questions']:
    t, k = qq['question'], qq['id']
    if m := re.match(r'How many units of (.+?) will arrive at the (.+?) by', t):
        a = asn[(asn.item_id == iid(m[1])) & (asn.hub_id == hid(m[2])) & asn.by_cutoff]
        ans[k] = int(a.qty_rev.sum())
    elif m := re.match(r'How many units of (.+?) \(.*\) are firmly ordered for (.+?) by', t):
        f = firm[(firm.item_id == iid(m[1])) & (firm.site_id == sid(m[2]))]
        ans[k] = int(f.firm_ea.sum())
    elif m := re.match(r'How many usable units of (.+?) \(.*\) are at (.+?) as of', t):
        s = stock[(stock.item_id == iid(m[1])) & (stock.site_id == sid(m[2]))]
        ans[k] = int(s.usable_ea.sum())
    elif m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t):
        p = plan[(plan.item_id == iid(m[2])) & (plan.site_id == sid(m[1]))]
        ans[k] = int(p.qty_alloc.sum())
    elif 'priority-one' in t:
        ans[k] = prio.loc[prio.effective <= '2026-11-02', 'cust_nm'].tolist()
    elif 'expedite quotes' in t:
        ans[k] = ['FRAME', 'DRIVE']   # DOC-07509, DOC-05942 valid to 2026-11-05; sensor DOC-01889 expired 2026-10-25
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(ans)
