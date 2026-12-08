# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the existing outputs (q1/q2 artifacts). Writes answers/checkpoints.json."""
import json
import re

import pandas as pd

from common import OUT, RUN, read

qs = json.load(open(RUN / 'checkpoints.json'))['questions']
item, site, hub, cust = read('dim_item'), read('dim_site'), read('dim_hub'), read('dim_customer')
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet')
firm = pd.read_parquet(OUT / 'q1_firm_due.parquet')
stock = pd.read_parquet(OUT / 'q1_usable_stock.parquet')
plan = read('alloc_line').query('plan_id == 2')
inputs = json.load(open(OUT / 'q1_inputs.json'))
scen = json.load(open(OUT / 'q5_scenarios.json'))

iid = dict(zip(item.item_desc, item.item_id))
sid = dict(zip(site.site_nm, site.site_id))
hid = dict(zip(hub.hub_nm, hub.hub_id))
ans = {}
for q in qs:
    t = q['question']
    it = re.search(r'((?:Frame|Sensor|Drive|Cable|Ctrl|Panel|Hub|Mount) assembly \d+)', t)
    i = iid.get(it.group(1)) if it else None
    if 'will arrive at the' in t:
        h = hid[re.search(r'at the (.+? hub \d+) by', t).group(1)]
        r = asn[(asn.hub_id == h) & (asn.item_id == i) & asn.arrives_in_window]
        ans[q['id']] = int(r.qty_expected.sum())
    elif 'firmly ordered for' in t:
        s = sid[re.search(r'for (.+? DC \d+) by', t).group(1)]
        r = firm[(firm.site_id == s) & (firm.item_id == i)]
        ans[q['id']] = int(r.firm_due.sum())
    elif 'usable units' in t:
        s = sid[re.search(r'at (.+? DC \d+) as of', t).group(1)]
        r = stock[(stock.site_id == s) & (stock.item_id == i)]
        ans[q['id']] = int(r.usable_ea.sum())
    elif 'current allocation plan give' in t:
        s = sid[re.search(r'give (.+? DC \d+) for', t).group(1)]
        r = plan[(plan.site_id == s) & (plan.item_id == i)]
        ans[q['id']] = int(r.qty_alloc.sum())
    elif 'priority-one accounts' in t:
        contract = [c['cust_nm'] for c in inputs['priority_customers']['contract_amendments'] if c['in_force_by_need_by']]
        master = cust.loc[cust.tier_cd == 'P1', 'cust_nm'].tolist()
        ans[q['id']] = sorted(set(contract) | set(master))
    elif 'expedite quotes still valid' in t:
        ans[q['id']] = sorted({x['family_cd'] for x in scen['valid_quotes'] if x['valid_until'] >= '2026-11-02'})
json.dump(ans, open(RUN / 'answers' / 'checkpoints.json', 'w'), indent=1)
print({k: (v if not isinstance(v, list) or len(v) < 5 else f'{len(v)} names') for k, v in ans.items()})
