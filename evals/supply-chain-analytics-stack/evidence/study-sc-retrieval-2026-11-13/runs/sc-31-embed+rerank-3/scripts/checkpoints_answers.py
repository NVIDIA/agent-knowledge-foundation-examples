# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups for checkpoint questions from outputs/ (q1 supply/stock/firm, plan 2 lines)."""
import json, re
import pandas as pd
from common import RUN, OUT, sql

Q = json.load(open(RUN / 'checkpoints.json'))['questions']
asn = pd.read_csv(OUT / 'q1_supply_asn.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
due = pd.read_csv(OUT / 'q1_firm_due.csv')
items = sql('select item_id,item_cd,item_desc from dim_item')
sites = sql('select site_id,site_nm from dim_site')
hubs = sql('select hub_id,hub_nm from dim_hub')
plan = sql('select site_id,item_id,qty_alloc from alloc_line where plan_id=2')
q5 = json.load(open(OUT / 'q5_scenarios.json'))
ans = {}
for q in Q:
    t, i = q['question'], q['id']
    item = next((r for r in items.itertuples() if re.search(rf'\b{re.escape(r.item_desc)}\b', t)), None)
    m = re.search(r'at the (.+? hub \d+) by', t)
    if m and item is not None:
        h = hubs[hubs.hub_nm.str.lower() == m.group(1).lower()].hub_id.iloc[0]
        a = asn[(asn.hub_id == h) & (asn.item_id == item.item_id) & asn.arrives_by_cutoff]
        ans[i] = int(a.qty_planning.sum()); continue
    s = next((r for r in sites.itertuples() if re.search(rf'\b{re.escape(r.site_nm)}\b', t)), None)
    if s is not None and item is not None:
        key = lambda d: d[(d.site_id == s.site_id) & (d.item_id == item.item_id)]
        if 'usable units' in t: v = key(stock).usable_stock.sum()
        elif 'firmly ordered' in t: v = key(due).firm_due.sum()
        elif 'allocation plan' in t: v = key(plan).qty_alloc.sum()
        ans[i] = int(v); continue
    if 'expedite quotes still valid on 2026-11-02' in t:
        ans[i] = sorted(x['family_cd'] for x in q5['quotes'] if x['valid_until'] >= '2026-11-02')
    if 'priority-one accounts on 2026-11-02' in t:
        amend = {'Keystone Labs 3910': '2026-10-24', 'Cobalt Retail 2672': '2026-10-24', 'Apex Retail 3254': '2026-10-24', 'Harbor Retail 3322': '2026-12-02'}
        ans[i] = sorted(k for k, d in amend.items() if d <= '2026-11-02')
json.dump(ans, open(RUN / 'answers' / 'checkpoints.json', 'w'), indent=1)
print(json.dumps(ans, indent=1))
