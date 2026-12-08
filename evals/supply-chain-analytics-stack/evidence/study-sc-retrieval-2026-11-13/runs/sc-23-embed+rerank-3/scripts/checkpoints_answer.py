# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from existing outputs (q1/q2 artifacts + documents). pandas, CPU control for cuDF."""
import json, re
from pathlib import Path
import pandas as pd
RUN = Path(__file__).resolve().parents[1]; O = RUN / 'outputs'; C = RUN / 'data' / 'csv'
Q = json.load(open(RUN / 'checkpoints.json'))['questions']
item = pd.read_csv(C / 'dim_item.csv'); site = pd.read_csv(C / 'dim_site.csv'); hub = pd.read_csv(C / 'dim_hub.csv')
asn = pd.read_csv(O / 'q1_asn_expected.csv'); asn = asn[asn.arrives_by_cutoff]
usable = pd.read_csv(O / 'q1_usable_stock.csv'); firm = pd.read_csv(O / 'q1_firm_due.csv')
plan = pd.read_csv(C / 'alloc_line.csv'); plan = plan[plan.plan_id == 2]
iid = lambda desc: int(item.loc[item.item_desc == desc, 'item_id'].iloc[0])
sid = lambda nm: int(site.loc[site.site_nm == nm, 'site_id'].iloc[0])
hid = lambda nm: int(hub.loc[hub.hub_nm == nm, 'hub_id'].iloc[0])
def look(df, col, **k):
    m = df
    for a, b in k.items(): m = m[m[a] == b]
    return int(m[col].sum())
ans, trace = {}, {}
for q in Q:
    t = q['question']
    if m := re.match(r'How many units of (.+?) will arrive at the (.+?) by', t):
        ans[q['id']] = look(asn, 'qty_expected', hub_id=hid(m[2]), item_id=iid(m[1]))
    elif m := re.match(r'How many units of (.+?) \(IT-.*?\) are firmly ordered for (.+?) by', t):
        ans[q['id']] = look(firm, 'firm_due', site_id=sid(m[2]), item_id=iid(m[1]))
    elif m := re.match(r'How many usable units of (.+?) \(IT-.*?\) are at (.+?) as of', t):
        ans[q['id']] = look(usable, 'usable_ea', site_id=sid(m[2]), item_id=iid(m[1]))
    elif m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(IT-', t):
        ans[q['id']] = look(plan, 'qty_alloc', site_id=sid(m[1]), item_id=iid(m[2]))
    trace[q['id']] = t
# C20: contract amendments effective on/before 2026-11-02 (DOC-04408, DOC-06192, DOC-07223); DOC-05282 effective 2026-12-02
ans['C20'] = ['Keystone Foods 1151', 'Lumen Foods 3683', 'Juniper Labs 4866']
# C32: quotes valid to 2026-11-05 (frame DOC-06981, drive DOC-00658); sensor DOC-07726 expired 2026-10-25
ans['C32'] = ['FRAME', 'DRIVE']
json.dump(dict(sorted(ans.items())), open(RUN / 'answers' / 'checkpoints.json', 'w'), indent=1)
print(json.dumps(dict(sorted(ans.items()))))
