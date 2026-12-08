# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the finished analysis outputs (q1/q2) and the warehouse."""
import json, re
import pandas as pd
from common import sql, OUT, RUN

qs = json.load(open(RUN / 'checkpoints.json'))['questions']
sup = pd.read_csv(OUT / 'q1_asn_supply.csv')
pos = pd.read_csv(OUT / 'q1_site_item_position.csv')
hub = sql('select hub_id, hub_nm from dim_hub')
item = sql('select item_id, item_cd, item_desc from dim_item')
site = sql('select site_id, site_nm from dim_site')
plan = sql("select site_id, item_id, qty_alloc from alloc_line where plan_id=(select plan_id from alloc_plan where status_cd='REL' order by version desc limit 1)")
fl = pd.read_csv(OUT / 'q2_firm_line_fill_current.csv')  # firm due lines (R/STD, req<=need-by)
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
am = pd.read_csv(OUT / 'q1_contract_amendments.csv')
cust = sql('select cust_id, cust_nm, tier_cd from dim_customer')

arr = sup[sup.arrives_by_cutoff].merge(hub, on='hub_id').merge(item[['item_id', 'item_desc']], on='item_id')
iid = lambda desc: int(item.loc[item.item_desc == desc, 'item_id'].iloc[0])
sid = lambda nm: int(site.loc[site.site_nm == nm, 'site_id'].iloc[0])
ans = {}
for q in qs:
    t = q['question']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by', t)
    if m:
        d = arr[(arr.item_desc == m[1]) & (arr.hub_nm.str.lower() == m[2].lower())]
        ans[q['id']] = int(d.revised_qty.sum()); continue
    m = re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t)
    if m:
        d = pos[(pos.site_id == sid(m[2])) & (pos.item_id == iid(m[1]))]
        ans[q['id']] = int(d.usable_ea.sum()); continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m:
        d = plan[(plan.site_id == sid(m[1])) & (plan.item_id == iid(m[2]))]
        ans[q['id']] = int(d.qty_alloc.sum()); continue
    m = re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by', t)
    if m:
        d = fl[(fl.site_id == sid(m[2])) & (fl.item_id == iid(m[1]))]
        ans[q['id']] = int(d.qty_ord.sum()); continue
    if 'expedite quotes still valid' in t:
        ans[q['id']] = sorted(quotes.loc[quotes.valid_until >= '2026-11-02', 'family_cd'].tolist()); continue
    if 'priority-one accounts' in t:
        ids = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(am.loc[am.effective <= '2026-11-02', 'cust_id'])
        ans[q['id']] = sorted(cust.loc[cust.cust_id.isin(ids), 'cust_nm'].tolist()); continue
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print({k: (v if not isinstance(v, list) or len(v) < 10 else f'{len(v)} names') for k, v in ans.items()})
