# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from existing outputs (q1 supply/stock/firm, REL plan, q1 quotes/contracts)."""
import json, re
from common import *

Q = json.load(open(RUN / 'checkpoints.json'))['questions']
site, item, hub = table('dim_site'), table('dim_item'), table('dim_hub')
sup = pd.read_csv(OUT / 'q1_supply.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_lines.csv')
plan = table('alloc_line'); plan = plan[plan.plan_id == 2]
quotes = pd.read_csv(OUT / 'q1_quotes.csv')
pc = pd.read_csv(OUT / 'q1_priority_customers.csv')
iid = dict(zip(item.item_desc, item.item_id))
sid = dict(zip(site.site_nm, site.site_id))
hid = dict(zip(hub.hub_nm, hub.hub_id))
ans, log = {}, {}
for q in Q:
    t = q['question']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by', t)
    if m:
        it, hb = iid[m.group(1)], hid[m.group(2)]
        r = sup[(sup.item_id == it) & (sup.hub_id == hb) & sup.arrives_by_cutoff]
        ans[q['id']] = int(r.revised_qty.sum()); log[q['id']] = r[['asn_id', 'qty_ship', 'revised_qty', 'revision_source', 'eta_dt']].to_dict('records')
        continue
    m = re.match(r'How many units of (.+?) \((.+?)\) are firmly ordered for (.+?) by', t)
    if m:
        it, st = iid[m.group(1)], sid[m.group(3)]
        ans[q['id']] = int(firm[(firm.item_id == it) & (firm.site_id == st)].qty_ord.sum()); continue
    m = re.match(r'How many usable units of (.+?) \((.+?)\) are at (.+?) as of', t)
    if m:
        it, st = iid[m.group(1)], sid[m.group(3)]
        ans[q['id']] = int(stock[(stock.item_id == it) & (stock.site_id == st)].usable_ea.sum()); continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m:
        st, it = sid[m.group(1)], iid[m.group(2)]
        ans[q['id']] = int(plan[(plan.item_id == it) & (plan.site_id == st)].qty_alloc.sum()); continue
    if 'priority-one' in t:
        ans[q['id']] = sorted(pc.loc[pc.effective <= '2026-11-02', 'cust_nm'].tolist()); continue
    if 'expedite quotes still valid' in t:
        ans[q['id']] = sorted(quotes.loc[quotes.valid_until >= '2026-11-02', 'family_cd'].tolist()); continue
json.dump(ans, open(RUN / 'answers' / 'checkpoints.json', 'w'), indent=1)
write_json('checkpoints_log.json', {'backend': backend(), 'answers': ans, 'arrival_detail': log})
print(json.dumps(ans, indent=1))
