# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the finished analysis outputs (no changes to outputs/ or answers q1-q6)."""
import json
import re

import pandas as pd

from common import OUT, RUN, load

site = load('dim_site'); item = load('dim_item'); hub = load('dim_hub'); cust = load('dim_customer')
plan = pd.read_csv(OUT / 'q2_current_plan_lines.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_site_item.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock_site_item.csv')
sup = pd.read_csv(OUT / 'q1_supply_asn.csv')
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')
amend = pd.read_csv(OUT / 'q1_priority_amendments.csv')

sid = dict(zip(site.site_nm, site.site_id))
iid = dict(zip(item.item_desc, item.item_id))
hid = dict(zip(hub.hub_nm, hub.hub_id))


def lookup(df, keys, col):
    m = df
    for k, v in keys.items():
        m = m[m[k] == v]
    return int(m[col].sum())  # absent row = 0 (no plan line / no firm order / no usable stock / no arrival)


qs = json.load(open(RUN / 'checkpoints.json'))['questions']
ans = {}
for q in qs:
    t = q['question']
    m_item = re.search(r'((?:Sensor|Frame|Cable|Mount|Ctrl|Hub|Drive|Panel) assembly \d+)', t)
    if 'current allocation plan give' in t:
        s = re.search(r'give (.+?) for', t).group(1)
        ans[q['id']] = lookup(plan, {'site_id': sid[s], 'item_id': iid[m_item.group(1)]}, 'qty_alloc')
    elif 'firmly ordered' in t:
        s = re.search(r'ordered for (.+?) by', t).group(1)
        ans[q['id']] = lookup(firm, {'site_id': sid[s], 'item_id': iid[m_item.group(1)]}, 'firm_due')
    elif 'usable units' in t:
        s = re.search(r'are at (.+?) as of', t).group(1)
        ans[q['id']] = lookup(stock, {'site_id': sid[s], 'item_id': iid[m_item.group(1)]}, 'usable_ea')
    elif 'will arrive at the' in t:
        h = re.search(r'arrive at the (.+?) by', t).group(1)
        a = sup[sup.arrives_by_cutoff]
        ans[q['id']] = lookup(a, {'hub_id': hid[h], 'item_id': iid[m_item.group(1)]}, 'qty_expected')
    elif 'priority-one accounts' in t:
        amended = set(amend.loc[amend.in_effect_by_need_by, 'cust_id'])
        p1 = cust[(cust.tier_cd == 'P1') | cust.cust_id.isin(amended)]
        ans[q['id']] = sorted(p1.cust_nm.tolist())
    elif 'expedite quotes still valid' in t:
        ans[q['id']] = sorted(quotes.loc[quotes.valid_until >= '2026-11-02', 'family_cd'].unique().tolist())
with open(RUN / 'answers' / 'checkpoints.json', 'w') as f:
    json.dump(ans, f, indent=1)
print({k: (v if not isinstance(v, list) or len(v) < 10 else f'{len(v)} names') for k, v in ans.items()})
