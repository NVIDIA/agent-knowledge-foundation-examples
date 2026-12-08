# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the finished analysis outputs (no outputs/ or answers/q* changes)."""
import json, re
import pandas as pd
from common import sql, OUT, RUN

Q = json.load(open(RUN / 'checkpoints.json'))['questions']
asn = pd.read_parquet(OUT / 'q1_asn_expected.parquet')
stock = pd.read_parquet(OUT / 'q1_usable_stock_site_item.parquet')
firm = pd.read_parquet(OUT / 'q1_firm_due_lines.parquet')
site = sql('select site_id, site_nm from dim_site'); item = sql('select item_id, item_desc from dim_item'); hub = sql('select hub_id, hub_nm from dim_hub')
pid = json.load(open(OUT / 'q2_summary.json'))['current_plan_id']
plan = sql('select site_id, item_id, qty_alloc from alloc_line where plan_id=?', (pid,))
sid = lambda n: int(site.loc[site.site_nm == n, 'site_id'].iloc[0])
iid = lambda n: int(item.loc[item.item_desc == n, 'item_id'].iloc[0])
hid = lambda n: int(hub.loc[hub.hub_nm == n, 'hub_id'].iloc[0])
ans, log = {}, {}
for q in Q:
    t = q['question']
    if m := re.match(r'How many units of (.+?) will arrive at the (.+?) by', t):
        i, h = iid(m.group(1)), hid(m.group(2))
        a = asn[(asn.item_id == i) & (asn.hub_id == h)]
        ans[q['id']] = int(a.loc[a.arrives_by_cutoff, 'qty_expected'].sum())
        log[q['id']] = a[['asn_id', 'eta_dt', 'qty_ship', 'qty_expected', 'qty_source']].to_dict('records')
    elif m := re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by', t):
        f = firm[(firm.item_id == iid(m.group(1))) & (firm.site_id == sid(m.group(2)))]
        ans[q['id']] = int(f.qty_ord.sum()); log[q['id']] = f[['so_id', 'line_no', 'qty_ord', 'req_dt']].to_dict('records')
    elif m := re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t):
        s = stock[(stock.item_id == iid(m.group(1))) & (stock.site_id == sid(m.group(2)))]
        ans[q['id']] = int(s.usable_ea.sum())
    elif m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t):
        p = plan[(plan.site_id == sid(m.group(1))) & (plan.item_id == iid(m.group(2)))]
        ans[q['id']] = int(p.qty_alloc.sum()); log[q['id']] = dict(plan_id=pid, lines=len(p))
    elif 'priority-one' in t:
        am = pd.read_csv(OUT / 'q1_priority_amendments.csv')
        ans[q['id']] = sorted(am.loc[am.effective <= '2026-11-02', 'cust_nm'].tolist())
    elif 'expedite quotes still valid' in t:
        qu = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
        ans[q['id']] = sorted(qu.loc[qu.valid_until >= '2026-11-02', 'family'].tolist())
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(json.dumps(ans)); print(json.dumps(log, default=str)[:3000])
