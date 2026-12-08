# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only checkpoint lookups from existing outputs (no changes to outputs/ or answers q1-q6).
Writes answers/checkpoints.json."""
import json
import re

import pandas as pd

from common import OUT, RUN, read

cp = json.load(open(RUN / 'checkpoints.json'))['questions']
item = read('dim_item'); site = read('dim_site'); hub = read('dim_hub')
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
base = pd.read_parquet(OUT / 'q1_site_item.parquet')
plan = pd.read_parquet(OUT / 'q2_plan_site_item.parquet')
q1 = json.load(open(OUT / 'q1_summary.json'))
q5 = json.load(open(OUT / 'q5_scenarios.json'))


def item_id(desc):
    r = item[item.item_desc == desc]
    return int(r.item_id.iloc[0]) if len(r) == 1 else None


def site_id(nm):
    r = site[site.site_nm == nm]
    return int(r.site_id.iloc[0]) if len(r) == 1 else None


def hub_id(nm):
    r = hub[hub.hub_nm == nm]
    return int(r.hub_id.iloc[0]) if len(r) == 1 else None


ans, log = {}, {}
for q in cp:
    t = q['question']; qid = q['id']
    m = re.match(r'How many units of (.+?) will arrive at the (.+?) by 2026-11-01\?', t)
    if m:
        i, h = item_id(m.group(1)), hub_id(m.group(2))
        a = asn[(asn.item_id == i) & (asn.hub_id == h)]
        if len(a) == 1:
            r = a.iloc[0]
            ans[qid] = int(r.qty_governing) if r.in_window else 0
            log[qid] = {'asn_id': int(r.asn_id), 'eta': r.eta_dt, 'asn_qty': int(r.qty_ship), 'governing': int(r.qty_governing), 'by': r.governed_by}
        elif len(a) == 0 and i and h:
            ans[qid] = 0; log[qid] = 'no ASN for hub-item'
        continue
    m = re.match(r'What does the current allocation plan give (.+?) for (.+?) \(', t)
    if m:
        s, i = site_id(m.group(1)), item_id(m.group(2))
        r = plan[(plan.site_id == s) & (plan.item_id == i)]
        if s and i:
            ans[qid] = int(r.qty_alloc.iloc[0]) if len(r) else 0
            log[qid] = {'site_id': s, 'item_id': i, 'plan_rows': len(r)}
        continue
    m = re.match(r'How many usable units of (.+?) \(.+?\) are at (.+?) as of', t)
    if m:
        s, i = site_id(m.group(2)), item_id(m.group(1))
        r = base[(base.site_id == s) & (base.item_id == i)]
        if s and i:
            ans[qid] = int(r.usable_ea.iloc[0]) if len(r) else 0
            log[qid] = {'site_id': s, 'item_id': i, 'rows': len(r)}
        continue
    m = re.match(r'How many units of (.+?) \(.+?\) are firmly ordered for (.+?) by 2026-11-02\?', t)
    if m:
        s, i = site_id(m.group(2)), item_id(m.group(1))
        r = base[(base.site_id == s) & (base.item_id == i)]
        if s and i:
            ans[qid] = int(r.firm_due.iloc[0]) if len(r) else 0
            log[qid] = {'site_id': s, 'item_id': i, 'rows': len(r)}
        continue
    if 'priority-one' in t:
        ans[qid] = [c['cust_nm'] for c in q1['contracts'] if c['effective'] <= '2026-11-02']
    elif 'expedite quotes still valid' in t:
        ans[qid] = sorted({x['family_cd'] for x in q5['quotes'] if x['valid_until'] >= '2026-11-02'})

json.dump(ans, open(RUN / 'answers' / 'checkpoints.json', 'w'), indent=1)
print(json.dumps(ans, indent=1)); print(json.dumps(log, indent=1, default=str))
missing = [q['id'] for q in cp if q['id'] not in ans]
print('missing', missing)
