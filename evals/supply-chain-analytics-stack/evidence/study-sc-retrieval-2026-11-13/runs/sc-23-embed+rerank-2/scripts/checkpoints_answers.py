# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the finished analysis outputs (no outputs/ files are written)."""
import json, re
import pandas as pd
from common import RUN, OUT, read

item = read('dim_item'); site = read('dim_site'); hub = read('dim_hub')
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
panel = pd.read_csv(OUT / 'q1_site_item_panel.csv')
firm = pd.read_csv(OUT / 'q1_firm_lines.csv')
al = read('alloc_line'); al = al[al.plan_id == 2]  # current plan: highest-version REL (SOP-114)
prio = pd.read_csv(OUT / 'priority_accounts.csv')
quotes = pd.read_csv(OUT / 'expedite_quotes.csv')

iid = lambda desc: int(item.loc[item.item_desc == desc, 'item_id'].iloc[0])
sid = lambda nm: int(site.loc[site.site_nm == nm, 'site_id'].iloc[0])
hid = lambda nm: int(hub.loc[hub.hub_nm == nm, 'hub_id'].iloc[0])

Q = json.load(open(RUN / 'checkpoints.json'))['questions']
ans = {}
for q in Q:
    t = q['question']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by 2026-11-01', t)
    if m:
        a = asn[(asn.hub_id == hid(m[2])) & (asn.item_id == iid(m[1])) & asn.arrives_by_cutoff]
        ans[q['id']] = int(a.qty_rev.sum()); continue
    m = re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by', t)
    if m:
        ans[q['id']] = int(firm[(firm.site_id == sid(m[2])) & (firm.item_id == iid(m[1]))].qty_ord.sum()); continue
    m = re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t)
    if m:
        p = panel[(panel.site_id == sid(m[2])) & (panel.item_id == iid(m[1]))]
        ans[q['id']] = int(p.usable_ea.sum()); continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m:
        ans[q['id']] = int(al[(al.site_id == sid(m[1])) & (al.item_id == iid(m[2]))].qty_alloc.sum()); continue
    if 'priority-one' in t:
        ans[q['id']] = sorted(prio[prio.effective <= '2026-11-02'].cust_nm.tolist()); continue
    if 'expedite quotes still valid' in t:
        ans[q['id']] = sorted(quotes[quotes.valid_until >= '2026-11-02'].family.tolist()); continue
json.dump(ans, open(RUN / 'answers' / 'checkpoints.json', 'w'), indent=1)
print(json.dumps(ans, indent=1))
