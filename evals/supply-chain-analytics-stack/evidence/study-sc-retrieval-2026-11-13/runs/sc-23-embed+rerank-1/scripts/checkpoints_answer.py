# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from existing outputs (no changes to outputs/)."""
import json, re
import pandas as pd
from common import q, RUN, OUT

cp = json.load(open(RUN / 'checkpoints.json'))['questions']
site = q('select site_id, site_nm, hub_id from dim_site')
hub = q('select hub_id, hub_nm from dim_hub')
item = q('select item_id, item_cd, item_desc, family_cd from dim_item')
asn = pd.read_csv(OUT / 'asn_expected.csv')
base = pd.read_csv(OUT / 'site_item_base.csv')
firm = pd.read_csv(OUT / 'firm_due_lines.csv')
plan = q('select site_id, item_id, qty_alloc from alloc_line where plan_id=2')  # REL v3 = current (q2_summary.json)
facts = json.load(open(OUT / 'doc_facts.json'))
iid = lambda desc: int(item.loc[item.item_desc == desc, 'item_id'].iloc[0])
sid = lambda nm: int(site.loc[site.site_nm == nm, 'site_id'].iloc[0])
hid = lambda nm: int(hub.loc[hub.hub_nm == nm, 'hub_id'].iloc[0])
ans, trace = {}, {}
for c in cp:
    t = c['question']
    if m := re.match(r'How many units of (.+?) will arrive at the (.+?) by 2026-11-01', t):
        i, h = iid(m[1]), hid(m[2][0].upper() + m[2][1:])
        r = asn[(asn.hub_id == h) & (asn.item_id == i) & asn.arrives_in_window]
        ans[c['id']] = int(r.qty_expected.sum()); trace[c['id']] = r[['asn_id', 'sup_id', 'qty_ship', 'qty_expected', 'source_of_qty', 'eta_dt']].to_dict('records')
    elif m := re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t):
        r = base[(base.site_id == sid(m[2])) & (base.item_id == iid(m[1]))]
        ans[c['id']] = int(r.usable.sum()); trace[c['id']] = r.to_dict('records')
    elif m := re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by', t):
        r = firm[(firm.site_id == sid(m[2])) & (firm.item_id == iid(m[1]))]
        ans[c['id']] = int(r.qty_ord.sum()); trace[c['id']] = r.to_dict('records')
    elif m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t):
        r = plan[(plan.site_id == sid(m[1])) & (plan.item_id == iid(m[2]))]
        ans[c['id']] = int(r.qty_alloc.sum()); trace[c['id']] = r.to_dict('records')
    elif 'priority-one' in t:
        ans[c['id']] = [p['customer'] for p in facts['priority'] if p['effective'] <= '2026-11-02']
    elif 'expedite quotes still valid' in t:
        ans[c['id']] = sorted(qt['family'] for qt in facts['quotes'] if qt['valid_until'] >= '2026-11-02')
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(json.dumps(ans, indent=1)); print(json.dumps(trace, default=str)[:3000])
