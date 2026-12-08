# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only lookups answering checkpoints.json from the finished analysis outputs (no changes to outputs/)."""
import re
from common import *

cp = json.loads((RUN / 'checkpoints.json').read_text())['questions']
site = q('select site_id, site_nm, hub_id from dim_site')
hub = q('select hub_id, hub_nm from dim_hub')
item = q('select item_id, item_cd, item_desc, family_cd from dim_item')
asn = load('q1_asn_revised.parquet')
usable = load('q1_usable_stock.parquet')
firm = load('q1_firm_due_lines.parquet')
rel = q("select site_id, item_id, qty_alloc from alloc_line where plan_id = (select plan_id from alloc_plan "
        "where status_cd='REL' order by version desc limit 1)")
cust = q('select * from dim_customer')
amend = load('q1_priority_amendments.csv')
quotes = load('q1_expedite_quotes.csv')

one = lambda df, col, val: df.loc[df[col] == val].iloc[0]
ans, log = {}, {}
for c in cp:
    t = c['question']; cid = c['id']
    m_item = re.search(r'of (\w+ assembly \d+)', t) or re.search(r'for (\w+ assembly \d+)', t)
    m_site = re.search(r'((?:\w+) DC \d+)', t)
    m_hub = re.search(r'at the (\w+ hub \d+)', t)
    if 'will arrive' in t:
        it = one(item, 'item_desc', m_item.group(1)); h = one(hub, 'hub_nm', m_hub.group(1))
        a = asn[(asn.item_id == it.item_id) & (asn.hub_id == h.hub_id) & asn.arrives_by_cutoff]
        ans[cid] = int(a.qty_expected.sum()); log[cid] = a[['asn_id', 'qty_ship', 'qty_expected', 'qty_source', 'eta_dt']].to_dict('records')
    elif 'current allocation plan' in t:
        it = one(item, 'item_desc', m_item.group(1)); s = one(site, 'site_nm', m_site.group(1))
        r = rel[(rel.site_id == s.site_id) & (rel.item_id == it.item_id)]
        ans[cid] = int(r.qty_alloc.sum()); log[cid] = len(r)
    elif 'usable units' in t:
        it = one(item, 'item_desc', m_item.group(1)); s = one(site, 'site_nm', m_site.group(1))
        r = usable[(usable.site_id == s.site_id) & (usable.item_id == it.item_id)]
        ans[cid] = int(r.usable_ea.sum()); log[cid] = len(r)
    elif 'firmly ordered' in t:
        it = one(item, 'item_desc', m_item.group(1)); s = one(site, 'site_nm', m_site.group(1))
        r = firm[(firm.site_id == s.site_id) & (firm.item_id == it.item_id)]
        ans[cid] = int(r.qty_ord.sum()); log[cid] = r[['so_id', 'line_no', 'qty_ord', 'req_dt']].to_dict('records')
    elif 'priority-one' in t:
        p1 = set(amend.loc[amend.effective <= NEED_BY, 'cust_id'])
        names = cust.loc[(cust.tier_cd == 'P1') | cust.cust_id.isin(p1), 'cust_nm'].sort_values().tolist()
        ans[cid] = names; log[cid] = len(names)
    elif 'expedite' in t:
        ans[cid] = sorted(quotes.loc[quotes.valid_until >= NEED_BY, 'family'].tolist())
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print(json.dumps({k: v for k, v in ans.items() if k != 'C15'}, indent=0), log.get('C15'))
print(json.dumps(log, default=str)[:3000])
