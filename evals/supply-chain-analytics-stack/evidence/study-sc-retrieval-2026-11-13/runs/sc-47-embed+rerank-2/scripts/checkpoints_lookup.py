# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups for checkpoint questions from existing outputs + warehouse names."""
import json, re
import pandas as pd
from common import OUT, RUN, sql

items = sql('select item_id, item_desc, family_cd from dim_item')
sites = sql('select site_id, site_nm, hub_id from dim_site')
hubs = sql('select hub_id, hub_nm from dim_hub')
sup = pd.read_csv(OUT / 'q1_supply_asn_revised.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
plan = sql('select site_id, item_id, qty_alloc from alloc_line where plan_id = 2')  # REL v3
iid = lambda n: int(items.loc[items.item_desc == n, 'item_id'].iloc[0])
sid = lambda n: int(sites.loc[sites.site_nm == n, 'site_id'].iloc[0])
hid = lambda n: int(hubs.loc[hubs.hub_nm == n, 'hub_id'].iloc[0])
Q = json.load(open(RUN / 'checkpoints.json'))['questions']
ans, log = {}, {}
for q in Q:
    t = q['question']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by', t)
    if m:
        h, i = hid(m.group(2)), iid(m.group(1))
        r = sup[(sup.hub_id == h) & (sup.item_id == i)]
        ans[q['id']] = int(r[r.arrives_by].qty_expected.sum()); log[q['id']] = r[['asn_id', 'eta_dt', 'qty_ship', 'qty_expected', 'qty_source']].to_dict('records'); continue
    m = re.match(r'How many units of (.+?) \(.+\) are firmly ordered for (.+?) by', t)
    if m:
        r = firm[(firm.site_id == sid(m.group(2))) & (firm.item_id == iid(m.group(1)))]
        ans[q['id']] = int(r.qty_ord.sum()); log[q['id']] = r.to_dict('records'); continue
    m = re.match(r'How many usable units of (.+?) \(.+\) are at (.+?) as of', t)
    if m:
        r = stock[(stock.site_id == sid(m.group(2))) & (stock.item_id == iid(m.group(1)))]
        ans[q['id']] = int(r.usable_ea.sum()); log[q['id']] = r.to_dict('records'); continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m:
        r = plan[(plan.site_id == sid(m.group(1))) & (plan.item_id == iid(m.group(2)))]
        ans[q['id']] = int(r.qty_alloc.sum()); log[q['id']] = r.to_dict('records'); continue
ans['C05'] = ['Harbor Retail 137', 'Ember Retail 2445', 'Ember Labs 1640']  # DOC-01407/01685/04571; 1313 only from 2026-12-02
q5 = json.load(open(OUT / 'q5_scenarios_summary.json'))['quotes']
ans['C11'] = sorted(x['family_cd'] for x in q5 if x['valid_until'] >= '2026-11-02')
ans = dict(sorted(ans.items()))
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
for k in ans: print(k, ans[k], log.get(k, ''))
