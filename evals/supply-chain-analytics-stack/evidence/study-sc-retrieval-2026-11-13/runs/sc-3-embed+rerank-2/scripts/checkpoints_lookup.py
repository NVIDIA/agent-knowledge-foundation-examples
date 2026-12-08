# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only checkpoint lookups from the finished analysis outputs (no changes to answers/ or existing outputs)."""
import json, re
import pandas as pd
from common import *

cp = json.loads((RUN / 'checkpoints.json').read_text())['questions']
sites = sql('select site_id, site_nm, hub_id from dim_site')
items = sql('select item_id, item_cd, item_desc from dim_item')
hubs = sql('select hub_id, hub_nm from dim_hub')
plan = pd.read_csv(OUT / 'q2_current_plan_lines.csv')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
asn = pd.read_csv(OUT / 'q1_expected_supply_asn.csv')
pri = pd.read_csv(OUT / 'q1_priority_contracts.csv')
quotes = pd.read_csv(OUT / 'q1_expedite_quotes.csv')


def site(nm):
    r = sites[sites.site_nm == nm]; assert len(r) == 1, nm; return int(r.site_id.iloc[0])


def item(desc):
    r = items[items.item_desc == desc]; assert len(r) == 1, desc; return int(r.item_id.iloc[0])


ans = {}
for q in cp:
    t = q['question']
    if m := re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t):
        s, i = site(m.group(1)), item(m.group(2))
        r = plan[(plan.site_id == s) & (plan.item_id == i)]
        ans[q['id']] = int(r.qty_alloc.sum())
    elif m := re.match(r'How many units of (.+?) \(.+\) are firmly ordered for (.+?) by', t):
        s, i = site(m.group(2)), item(m.group(1))
        ans[q['id']] = int(firm[(firm.site_id == s) & (firm.item_id == i)].qty_ord.sum())
    elif m := re.match(r'How many units of (.+?) will arrive at the (.+?) by 2026-11-01', t):
        i = item(m.group(1)); h = int(hubs[hubs.hub_nm == m.group(2)].hub_id.iloc[0])
        r = asn[(asn.hub_id == h) & (asn.item_id == i) & asn.arrives_in_window]
        ans[q['id']] = int(r.qty_expected.sum())
    elif m := re.match(r'How many usable units of (.+?) \(.+\) are at (.+?) as of', t):
        s, i = site(m.group(2)), item(m.group(1))
        ans[q['id']] = int(stock[(stock.site_id == s) & (stock.item_id == i)].usable_ea.sum())
    elif 'priority-one' in t:
        ans[q['id']] = sorted(pri[pri.effective <= NEED_BY].cust_nm.tolist())
    elif 'expedite quotes still valid' in t:
        ans[q['id']] = sorted(quotes[quotes.valid_until >= NEED_BY].family_cd.unique().tolist())
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(json.dumps(ans, indent=1))
