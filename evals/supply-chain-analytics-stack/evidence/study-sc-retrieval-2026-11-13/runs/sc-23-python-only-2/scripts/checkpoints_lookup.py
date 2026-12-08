# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups for checkpoint questions from the Q1/Q2 outputs (no outputs/ changes)."""
import json, re
from common import *
cp = json.load(open(RUN / 'checkpoints.json'))['questions']
item = q('select item_id, item_desc, family_cd from dim_item'); site = q('select site_id, site_nm from dim_site'); hub = q('select hub_id, hub_nm from dim_hub')
asn = pd.read_csv(OUT / 'q1_asn_expected.csv'); stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_site_item.csv'); plan = q('select site_id, item_id, qty_alloc from alloc_line where plan_id = 2')
iid = lambda n: int(item.loc[item.item_desc == n, 'item_id'].iloc[0])
sid = lambda n: int(site.loc[site.site_nm == n, 'site_id'].iloc[0])
hid = lambda n: int(hub.loc[hub.hub_nm == n, 'hub_id'].iloc[0])
def look(df, col, **k):
    m = df
    for c, v in k.items(): m = m[m[c] == v]
    return int(m[col].sum())
ans = {}
for c in cp:
    t = c['question']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by', t)
    if m:
        a = asn[asn.arrives_by_cutoff]; ans[c['id']] = look(a, 'qty_expected', item_id=iid(m[1]), hub_id=hid(m[2])); continue
    m = re.match(r'How many units of (.+?) \(.*\) are firmly ordered for (.+?) by', t)
    if m: ans[c['id']] = look(firm, 'firm_due', item_id=iid(m[1]), site_id=sid(m[2])); continue
    m = re.match(r'How many usable units of (.+?) \(.*\) are at (.+?) as of', t)
    if m: ans[c['id']] = look(stock, 'usable_ea', item_id=iid(m[1]), site_id=sid(m[2])); continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m: ans[c['id']] = look(plan, 'qty_alloc', item_id=iid(m[2]), site_id=sid(m[1])); continue
s1 = json.load(open(OUT / 'q1_summary.json'))
ans['C20'] = [p['customer'] for p in s1['priority_contracts'] if p['effective'] <= '2026-11-02']
ans['C32'] = sorted(qq['family'] for qq in s1['quotes'] if qq['valid_until'] >= '2026-11-02')
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(dict(sorted(ans.items())), indent=1))
print(json.dumps(dict(sorted(ans.items())), indent=1))
