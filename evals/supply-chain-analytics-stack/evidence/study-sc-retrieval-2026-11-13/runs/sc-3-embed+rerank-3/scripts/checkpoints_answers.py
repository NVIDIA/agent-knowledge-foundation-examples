# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only: answer checkpoints.json from the analysis outputs (q1/q2) and dimension tables."""
import json, re
import pandas as pd
from common import RUN, OUT, q

cp = json.load(open(RUN / 'checkpoints.json'))['questions']
site = q('select site_id,site_nm,hub_id from dim_site'); hub = q('select hub_id,hub_nm from dim_hub')
item = q('select item_id,item_cd,item_desc,family_cd from dim_item'); cust = q('select cust_id,cust_nm,tier_cd from dim_customer')
plan = q('select site_id,item_id,qty_alloc from alloc_line where plan_id=2')
stock = pd.read_parquet(OUT / 'q1_stock_by_status.parquet'); dem = pd.read_parquet(OUT / 'q1_firm_demand.parquet')
asn = pd.read_parquet(OUT / 'q1_supply_asn.parquet'); summ = json.load(open(OUT / 'q1_summary.json'))
sid = lambda n: int(site.loc[site.site_nm == n, 'site_id'].iloc[0])
iid = lambda d: int(item.loc[item.item_desc == d, 'item_id'].iloc[0])
hid = lambda n: int(hub.loc[hub.hub_nm == n, 'hub_id'].iloc[0])
def look(df, s, i, col):
    r = df[(df.site_id == s) & (df.item_id == i)]
    return int(r[col].sum()) if len(r) else 0
ans, log = {}, {}
for c in cp:
    t = c['question']
    m = re.search(r'allocation plan give (.+?) for (.+?) \(', t)
    if m: ans[c['id']] = look(plan, sid(m[1]), iid(m[2]), 'qty_alloc'); continue
    m = re.search(r'units of (.+?) \(.*firmly ordered for (.+?) by', t)
    if m: ans[c['id']] = look(dem, sid(m[2]), iid(m[1]), 'firm_due'); continue
    m = re.search(r'usable units of (.+?) \(.*are at (.+?) as of', t)
    if m: ans[c['id']] = look(stock, sid(m[2]), iid(m[1]), 'usable'); continue
    m = re.search(r'units of (.+?) will arrive at the (.+?) by', t)
    if m:
        a = asn[(asn.hub_id == hid(m[2])) & (asn.item_id == iid(m[1])) & asn.arrives]
        ans[c['id']] = int(a.qty_expected.sum()); log[c['id']] = a[['asn_id', 'qty_ship', 'qty_expected', 'eta_dt', 'revision_src']].to_dict('records'); continue
    if 'priority-one' in t:
        am = [x['cust_nm'] for x in summ['p1_customers']['amendments'] if x['effective'] <= '2026-11-02']
        ans[c['id']] = sorted(set(cust.loc[cust.tier_cd == 'P1', 'cust_nm']) | set(am)); continue
    if 'expedite' in t:
        ans[c['id']] = sorted({x['family'] for x in summ['quotes'] if x['valid_until'] >= '2026-11-02'}); continue
(RUN / 'answers' / 'checkpoints.json').write_text(json.dumps(ans, indent=1))
print({k: (v if not isinstance(v, list) or len(v) < 5 else f'{len(v)} names') for k, v in ans.items()})
for k, v in log.items(): print(k, v)
