# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only checkpoint lookups from the finished analysis outputs (no changes to answers/ q1-q6 or outputs/)."""
import json
import re

import pandas as pd

from common import OUT, RUN, q

cp = json.loads((RUN / 'checkpoints.json').read_text())['questions']
sites = q('select site_id, site_nm, hub_id from dim_site')
items = q('select item_id, item_cd, item_desc, family_cd from dim_item')
hubs = q('select hub_id, hub_nm from dim_hub')
asn = pd.read_csv(OUT / 'q1_asn_effective.csv')
usable = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due.csv')
plan = q('select site_id, item_id, qty_alloc from alloc_line where plan_id=2')  # current = highest REL (q2)
amend = pd.read_csv(OUT / 'q1_priority_amendments.csv')
quotes = pd.read_csv(OUT / 'q1_quotes.csv')


def item_id(desc):
    r = items[items.item_desc == desc]
    assert len(r) == 1, desc
    return int(r.item_id.iloc[0])


def site_id(nm):
    r = sites[sites.site_nm == nm]
    assert len(r) == 1, nm
    return int(r.site_id.iloc[0])


ans, log = {}, {}
for c in cp:
    t = c['question']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by 2026-11-01', t)
    if m:
        it, hub = item_id(m[1]), int(hubs.loc[hubs.hub_nm == m[2].strip(), 'hub_id'].iloc[0])
        r = asn[(asn.hub_id == hub) & (asn.item_id == it) & asn.arrives_by_need_by]
        ans[c['id']] = int(r.qty_effective.sum())
        log[c['id']] = r[['asn_id', 'qty_ship', 'qty_effective', 'qty_source', 'eta_dt']].to_dict(orient='records')
        continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m:
        s, it = site_id(m[1]), item_id(m[2])
        r = plan[(plan.site_id == s) & (plan.item_id == it)]
        ans[c['id']] = int(r.qty_alloc.sum())
        log[c['id']] = {'plan_lines': len(r)}
        continue
    m = re.match(r'How many usable units of (.+?) \(.*\) are at (.+?) as of', t)
    if m:
        s, it = site_id(m[2]), item_id(m[1])
        r = usable[(usable.site_id == s) & (usable.item_id == it)]
        ans[c['id']] = int(r.usable_ea.sum())
        log[c['id']] = {'rows': len(r)}
        continue
    m = re.match(r'How many units of (.+?) \(.*\) are firmly ordered for (.+?) by 2026-11-02', t)
    if m:
        s, it = site_id(m[2]), item_id(m[1])
        r = firm[(firm.site_id == s) & (firm.item_id == it)]
        ans[c['id']] = int(r.firm_due.sum())
        log[c['id']] = {'rows': len(r)}
        continue
    if 'priority-one' in t:
        ans[c['id']] = sorted(amend.loc[amend.effective <= '2026-11-02', 'cust_nm'].tolist())
        continue
    if 'expedite quotes still valid on 2026-11-02' in t:
        ans[c['id']] = sorted(quotes.loc[quotes.valid_until >= '2026-11-02', 'family_cd'].tolist())
        continue
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
(OUT.parent / 'answers' / 'checkpoints_evidence.json').write_text(json.dumps(log, indent=1, default=str))
print(json.dumps(ans))
