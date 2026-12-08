# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from existing outputs (no changes to outputs/ or answers q1-q6)."""
import json, re
import pandas as pd
from common import q, OUT, RUN

cp = json.load(open(RUN / 'checkpoints.json'))['questions']
items = q("select item_id,item_desc,item_cd,family_cd from dim_item"); sites = q("select site_id,site_nm from dim_site"); hubs = q("select hub_id,hub_nm from dim_hub")
asn = pd.read_csv(OUT / 'q1_supply_asn_revised.csv'); arr = asn[asn.arrives_by_cutoff]
plan = pd.read_csv(OUT / 'q2_current_plan_lines.csv')
usable = pd.read_csv(OUT / 'q1_usable_stock.csv'); firm = pd.read_csv(OUT / 'q1_firm_due.csv')
iid = lambda n: int(items[items.item_desc == n].item_id.iloc[0])
sid = lambda n: int(sites[sites.site_nm == n].site_id.iloc[0])
hid = lambda n: int(hubs[hubs.hub_nm == n].hub_id.iloc[0])
def look(df, col, **k):
    m = df
    for c, v in k.items(): m = m[m[c] == v]
    return int(m[col].sum())
ans = {}
for c in cp:
    t = c['question']
    if m := re.match(r'How many units of (.+?) will arrive at the (.+?) by', t):
        ans[c['id']] = look(arr, 'qty_expected', item_id=iid(m[1]), hub_id=hid(m[2]))
    elif m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t):
        ans[c['id']] = look(plan, 'units', item_id=iid(m[2]), site_id=sid(m[1]))
    elif m := re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t):
        ans[c['id']] = look(usable, 'usable_ea', item_id=iid(m[1]), site_id=sid(m[2]))
    elif m := re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by', t):
        ans[c['id']] = look(firm, 'firm_due', item_id=iid(m[1]), site_id=sid(m[2]))
# Contract amendments active on 2026-11-02 (DOC-00701, DOC-05165, DOC-06846); DOC-02689 effective 2026-12-02 excluded
ans['C15'] = ['Keystone Foods 963', 'Birch Retail 809', 'Harbor Foods 2323']
# Quotes valid through 2026-11-05 (DOC-03113 frame, DOC-04612 drive); sensor quote expired 2026-10-25
sc = json.load(open(OUT / 'q5_scenarios.json'))['quotes']
ans['C31'] = sorted(x['family_cd'] for x in sc if x['valid_until'] >= '2026-11-02')
ans = dict(sorted(ans.items()))
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(ans)
