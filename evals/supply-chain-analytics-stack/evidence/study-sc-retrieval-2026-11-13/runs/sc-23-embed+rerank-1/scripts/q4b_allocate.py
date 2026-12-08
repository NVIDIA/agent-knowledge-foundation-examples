# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive (revised ASN quantities, eta <= 2026-11-01)."""
import json
import numpy as np
import pandas as pd
from alloc_lib import needs, allocate, outcome, summarize, verify_lp, TIERS
from common import q, dump, backend, OUT

si = pd.read_csv(OUT / 'site_item_base.csv')
firm = pd.read_csv(OUT / 'firm_due_lines.csv')
fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')
facts = json.load(open(OUT / 'doc_facts.json'))
pri = [p['cust_id'] for p in facts['priority'] if p['effective'] <= '2026-11-02']   # Birch 5694 effective 2026-12-02 -> excluded
arr = pd.read_csv(OUT / 'arrivals_hub_item.csv').rename(columns={'arr_expected': 'supply'})
hub = q('select hub_id, hub_cd from dim_hub')

d = needs(si, pri, firm, fc)
a = allocate(d, arr)
# reconciliation: allocation per hub-item == expected arrival
chk = a.groupby(['hub_id', 'item_id']).agg(x=('x', 'sum'), supply=('supply', 'first'))
assert (chk.x == chk.supply).all(), 'allocation does not reconcile to arrivals'
assert (a.x >= 0).all()
missing_hub_items = len(arr) - len(chk)

alloc = a.loc[a.x > 0, ['site_id', 'item_id', 'x']].rename(columns={'x': 'units'}).sort_values(['site_id', 'item_id'])
alloc.to_csv(OUT / 'q4_proposed_allocation.csv', index=False)
a.to_csv(OUT / 'q4_allocation_detail.csv', index=False)

# outcomes on all site-items (site-items with no arrival keep x=0)
full = d.merge(a[['site_id', 'item_id', 'x']], on=['site_id', 'item_id'], how='left').fillna({'x': 0})
cur = pd.read_csv(OUT / 'q2_current_plan_lines.csv')[['site_id', 'item_id', 'qty_exec']]
full = full.merge(cur, on=['site_id', 'item_id'], how='left').fillna({'qty_exec': 0})
o_new, o_cur = outcome(full, 'x'), outcome(full, 'qty_exec')
fam = pd.concat({'proposed': o_new.groupby('family_cd').apply(lambda g: pd.Series(summarize(g)), include_groups=False),
                 'current_rule': o_cur.groupby('family_cd').apply(lambda g: pd.Series(summarize(g)), include_groups=False)}, axis=1)
fam.to_csv(OUT / 'q4_family_compare.csv')

byhf = a.merge(hub, on='hub_id').groupby(['hub_cd', 'family_cd']).x.sum()
by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in byhf.groupby(level=0)}

# LP verification on HUB-CE-18 (all items) and HUB-NE-01 Kestrel families; save arrays for cuOpt
samp = a[(a.hub_id == 18) | ((a.hub_id == 1) & a.family_cd.isin(['FRAME', 'SENSOR']))]
arrays, ver = verify_lp(samp)
np.savez_compressed(OUT / 'q4_lp_arrays_hub18_hub1KS.npz', **arrays)
tier_fill = {k: {'need': float(a[k].sum()) if k != 't5_build' else None, 'filled': float(a['y_' + k].sum())} for k in TIERS}
pl = firm[firm.cust_id.isin(pri)].merge(full[['site_id', 'item_id', 'usable', 'x', 'qty_exec', 'prio_due']], on=['site_id', 'item_id'])
pl['priority_cov_proposed'] = np.minimum(pl.prio_due, pl.usable + pl.x)
pl['priority_cov_current'] = np.minimum(pl.prio_due, pl.usable + pl.qty_exec)
out = {'backend': backend() + '; SciPy ' + __import__('scipy').__version__ + ' HiGHS LP verification, CPU control for cuOpt',
       'supply_basis': 'ASN eta<=2026-11-01 with DOC-04067 notice quantities, HUB-CE-18 per DOC-05188 correction',
       'priority_customers_applied': pri, 'excluded_priority': 'Birch Foods 5694 (DOC-05282) effective 2026-12-02, after need-by',
       'units_allocated': int(a.x.sum()), 'units_arriving': int(arr.supply.sum()), 'hub_items': int(len(chk)), 'hub_items_without_site_rows': missing_hub_items,
       'allocation_rows': len(alloc), 'tier_fill': tier_fill, 'lp_verification': ver,
       'proposed': summarize(o_new), 'current_rule_same_supply': summarize(o_cur),
       'priority_lines': pl[['so_id', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'usable', 'x', 'qty_exec', 'priority_cov_proposed', 'priority_cov_current']].to_dict('records'),
       'by_hub_family': by_hub_family}
dump('q4_allocation_summary.json', out)
print(json.dumps({k: v for k, v in out.items() if k != 'by_hub_family'}, indent=1, default=str))
print(fam.T)
