# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoint questions from existing outputs (no changes to outputs/ or q-answers)."""
import json, re
import pandas as pd
from common import RUN, OUT, sql

qs = json.loads((RUN / 'checkpoints.json').read_text())['questions']
site = sql('select site_id, site_nm, hub_id from dim_site'); hub = sql('select hub_id, hub_nm from dim_hub'); item = sql('select item_id, item_desc from dim_item')
sup = pd.read_csv(OUT / 'q1_supply_hub_item.csv').groupby(['hub_id', 'item_id']).qty_revised.sum()
base = pd.read_csv(OUT / 'q1_site_item_base.csv').set_index(['site_id', 'item_id'])
plan = pd.read_csv(OUT / 'q2_current_plan_site_item.csv').set_index(['site_id', 'item_id']).alloc_rel_plan
q1 = json.loads((OUT / 'q1_summary.json').read_text())
sid = dict(zip(site.site_nm, site.site_id)); hid = dict(zip(hub.hub_nm, hub.hub_id)); iid = dict(zip(item.item_desc, item.item_id))
ans = {}
for q in qs:
    t = q['question']
    m_it = re.search(r'((?:Sensor|Frame|Hub|Drive|Mount|Ctrl|Cable|Panel) assembly \d+)', t)
    it = iid.get(m_it.group(1)) if m_it else None
    if 'will arrive at the' in t:
        h = hid[re.search(r'at the (.+? hub \d+) by', t).group(1)]
        ans[q['id']] = int(sup.get((h, it), 0))
    elif 'current allocation plan give' in t:
        s = sid[re.search(r'give (.+? DC \d+) for', t).group(1)]
        ans[q['id']] = int(plan.get((s, it), 0))
    elif 'usable units' in t:
        s = sid[re.search(r'at (.+? DC \d+) as of', t).group(1)]
        ans[q['id']] = int(base.usable_stock.get((s, it), 0))
    elif 'firmly ordered' in t:
        s = sid[re.search(r'for (.+? DC \d+) by', t).group(1)]
        ans[q['id']] = int(base.firm_due.get((s, it), 0))
    elif 'priority-one' in t:
        ans[q['id']] = sorted(a['customer'] for a in q1['priority_amendments'] if a['effective'] <= '2026-11-02')
    elif 'expedite quotes still valid' in t:
        ans[q['id']] = sorted(x['family'].upper() for x in q1['expedite_quotes'] if x['valid_until'] >= '2026-11-02')
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(json.dumps(ans))
