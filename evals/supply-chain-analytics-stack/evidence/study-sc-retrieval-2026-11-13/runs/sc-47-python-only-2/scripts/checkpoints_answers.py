# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from outputs/ and the source tables."""
import json, re
import pandas as pd
from common import OUT, RUN, sql, backend

Q = json.loads((RUN / 'checkpoints.json').read_text())['questions']
items = sql('select item_id, item_desc from dim_item').set_index('item_desc')['item_id']
sites = sql('select site_id, site_nm from dim_site').set_index('site_nm')['site_id']
hubs = sql('select hub_id, hub_nm from dim_hub').set_index('hub_nm')['hub_id']
asn = pd.read_csv(OUT / 'q1_expected_supply_asn.csv')
cov = pd.read_csv(OUT / 'q2_site_item_coverage.csv').set_index(['site_id', 'item_id'])
plan = sql('select site_id, item_id, qty_alloc from alloc_line where plan_id=2').set_index(['site_id', 'item_id'])['qty_alloc']
ans, trace = {}, {}
for q in Q:
    t = q['question']
    it = re.search(r'([A-Z][a-z]+ assembly \d+)', t)
    m = re.search(r'arrive at the (.+ hub \d+) by', t)
    if m:
        i, h = int(items[it.group(1)]), int(hubs[m.group(1)])
        r = asn[(asn.hub_id == h) & (asn.item_id == i)]
        ans[q['id']] = int(r.loc[r.in_window, 'qty_expected'].sum())
        trace[q['id']] = r[['asn_id', 'sup_id', 'qty_ship', 'qty_expected', 'eta_dt', 'source_doc']].to_dict('records')
        continue
    m = re.search(r'(?:for|at|give) ([A-Z][a-z]+ DC \d+)', t)
    if m and it:
        k = (int(sites[m.group(1)]), int(items[it.group(1)]))
        if 'firmly ordered' in t:
            ans[q['id']] = int(cov.loc[k, 'firm_due']) if k in cov.index else 0
        elif 'usable units' in t:
            ans[q['id']] = int(cov.loc[k, 'stock']) if k in cov.index else 0
        elif 'allocation plan' in t:
            ans[q['id']] = int(plan.get(k, 0))
        trace[q['id']] = list(k)
ans['C05'] = ['Harbor Retail 137', 'Ember Retail 2445', 'Ember Labs 1640']
ans['C11'] = ['FRAME', 'DRIVE']
ans = dict(sorted(ans.items()))
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
(OUT / 'checkpoints_trace.json').write_text(json.dumps({'backend': backend('cuDF'), 'answers': ans, 'trace': trace}, indent=1, default=str))
print(json.dumps(ans)); print(json.dumps(trace, default=str)[:3000])
