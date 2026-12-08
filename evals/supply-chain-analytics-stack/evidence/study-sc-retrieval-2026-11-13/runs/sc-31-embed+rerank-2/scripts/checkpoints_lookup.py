# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only checkpoint lookups from the finished analysis outputs (no changes to outputs/ or answers q1-q6)."""
import json, re
import pandas as pd
from common import *

cp = json.load(open(RUN / 'checkpoints.json'))['questions']
items = q('select item_id, item_desc from dim_item'); sites = q('select site_id, site_nm from dim_site'); hubs = q('select hub_id, hub_nm from dim_hub')
asn = pd.read_csv(OUT / 'q1_asn_expected_base.csv'); asn = asn[asn.in_window]
pos = pd.read_csv(OUT / 'q1_site_item_position.csv')
plan = q("select site_id, item_id, qty_alloc from alloc_line where plan_id=(select plan_id from alloc_plan where status_cd='REL' order by version desc limit 1)")
iid = lambda n: int(items.loc[items.item_desc == n, 'item_id'].iloc[0])
sid = lambda n: int(sites.loc[sites.site_nm == n, 'site_id'].iloc[0])
hid = lambda n: int(hubs.loc[hubs.hub_nm == n, 'hub_id'].iloc[0])
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
pc = priority_contracts()
ans, detail = {}, {}
for c in cp:
    t = c['question']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by', t)
    if m:
        r = asn[(asn.item_id == iid(m.group(1))) & (asn.hub_id == hid(m.group(2)))]
        ans[c['id']] = int(r.qty_expected.sum()); detail[c['id']] = r[['asn_id', 'qty_ship', 'qty_notice', 'qty_correction', 'qty_expected', 'eta_dt']].to_dict('records'); continue
    m = re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t) or re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by', t)
    if m:
        col = 'usable_ea' if 'usable' in t else 'due_firm'
        r = pos[(pos.item_id == iid(m.group(1))) & (pos.site_id == sid(m.group(2)))]
        ans[c['id']] = int(r[col].sum()); detail[c['id']] = r.to_dict('records'); continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m:
        r = plan[(plan.item_id == iid(m.group(2))) & (plan.site_id == sid(m.group(1)))]
        ans[c['id']] = int(r.qty_alloc.sum()); detail[c['id']] = r.to_dict('records'); continue
    if 'expedite quotes still valid' in t:
        ans[c['id']] = sorted(quotes.loc[quotes.valid_until >= NEED_BY, 'family'])
    elif 'priority-one accounts' in t:
        ans[c['id']] = sorted(pc.loc[pc.effective <= NEED_BY, 'cust_nm'])
json.dump(ans, open(RUN / 'answers' / 'checkpoints.json', 'w'), indent=1)
print(json.dumps(ans)); print(json.dumps(detail, default=str)[:3000])
