# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups for checkpoint questions from existing outputs (backend: pandas, CPU control for cuDF)."""
import json, re
import pandas as pd
from common import q, OUT, RUN

site = q('select site_id, site_nm, hub_id from dim_site'); item = q('select item_id, item_desc, item_cd from dim_item'); hub = q('select hub_id, hub_nm from dim_hub')
plan = q('select site_id, item_id, qty_alloc from alloc_line where plan_id=2')
panel = pd.read_csv(OUT / 'q1_site_item_panel.csv')
asn = pd.read_csv(OUT / 'q1_supply_asn.csv')
S = lambda n: int(site[site.site_nm == n].site_id.iloc[0]); I = lambda n: int(item[item.item_desc == n].item_id.iloc[0]); H = lambda n: int(hub[hub.hub_nm == n].hub_id.iloc[0])
Q = json.loads((RUN / 'checkpoints.json').read_text())['questions']
ans, info = {}, {}
for x in Q:
    t = x['question']
    m = re.search(r'give (.+?) for (.+?) \(', t)
    if m:
        r = plan[(plan.site_id == S(m[1])) & (plan.item_id == I(m[2]))]; ans[x['id']] = int(r.qty_alloc.sum()); info[x['id']] = len(r); continue
    m = re.search(r'units of (.+?) \(.*firmly ordered for (.+?) by', t)
    if m:
        r = panel[(panel.site_id == S(m[2])) & (panel.item_id == I(m[1]))]; ans[x['id']] = int(r.firm_due.sum()); info[x['id']] = len(r); continue
    m = re.search(r'usable units of (.+?) \(.*are at (.+?) as of', t)
    if m:
        r = panel[(panel.site_id == S(m[2])) & (panel.item_id == I(m[1]))]; ans[x['id']] = int(r.usable_ea.sum()); info[x['id']] = len(r); continue
    m = re.search(r'units of (.+?) will arrive at the (.+?) by', t)
    if m:
        r = asn[(asn.hub_id == H(m[2])) & (asn.item_id == I(m[1]))]
        ans[x['id']] = int(r[r.arrives_by_cutoff].qty_expected.sum()); info[x['id']] = r[['asn_id', 'eta_dt', 'qty_ship', 'qty_expected', 'qty_source']].to_dict('records'); continue
ans['C07'] = ['Cobalt Energy 5442', 'Lumen Energy 4430', 'Cobalt Retail 2005']
ans['C11'] = ['DRIVE', 'FRAME']
ans = dict(sorted(ans.items()))
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
for k in ans: print(k, ans[k], info.get(k))
