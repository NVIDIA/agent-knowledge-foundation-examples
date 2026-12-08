# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current released allocation plan and its projected firm due-order coverage (as written, and after the cut)."""
import json
import numpy as np
import pandas as pd
from common import q, dump, backend, OUT

plans = q('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
pid = int(cur.plan_id)
al = q(f'select site_id, item_id, qty_alloc from alloc_line where plan_id={pid}')
site = q('select site_id, hub_id from dim_site')
base = pd.read_csv(OUT / 'site_item_base.csv')
arr = pd.read_csv(OUT / 'arrivals_hub_item.csv')
asn = pd.read_csv(OUT / 'asn_expected.csv')

al = al.merge(site, on='site_id')
hi = al.groupby(['hub_id', 'item_id'], as_index=False).qty_alloc.sum().merge(arr, on=['hub_id', 'item_id'], how='outer')
hi_check = {'hub_items_in_plan': int(hi.qty_alloc.notna().sum()), 'hub_items_arriving': int(hi.arr_asn.notna().sum()),
            'plan_equals_original_asn': int((hi.qty_alloc == hi.arr_asn).sum()),
            'arriving_not_in_plan': int((hi.qty_alloc.isna() & hi.arr_asn.notna()).sum()),
            'arriving_not_in_plan_units_expected': int(hi.loc[hi.qty_alloc.isna(), 'arr_expected'].sum())}
# which ASNs are not covered by the plan
nip = hi[hi.qty_alloc.isna() & hi.arr_asn.notna()][['hub_id', 'item_id']].merge(asn, on=['hub_id', 'item_id'])
hi_check['not_in_plan_by_eta'] = nip.eta_dt.value_counts().sort_index().to_dict()
plan_in = hi[hi.qty_alloc.notna() & hi.arr_asn.notna()]
hi_check['plan_hub_items_by_eta'] = (plan_in.merge(asn, on=['hub_id', 'item_id']).eta_dt.value_counts().sort_index().to_dict())

# executed view: scale plan pro rata to expected (revised) arrivals per hub-item; integerize by largest remainder
hi['scale'] = (hi.arr_expected / hi.qty_alloc).clip(upper=1)
al = al.merge(hi[['hub_id', 'item_id', 'scale']], on=['hub_id', 'item_id'], how='left')
raw = al.qty_alloc * al.scale.fillna(0)
al['qty_exec'] = np.floor(raw)
al['rem'] = raw - al.qty_exec
short = (al.groupby(['hub_id', 'item_id']).qty_exec.transform('sum'))
target = al.hub_id.map(lambda h: 0) # placeholder replaced below
tgt = (al.groupby(['hub_id', 'item_id']).apply(lambda g: (g.qty_alloc * g.scale.fillna(0)).sum(), include_groups=False).round().rename('tgt'))
al = al.merge(tgt.reset_index(), on=['hub_id', 'item_id'])
al['rank'] = al.sort_values('rem', ascending=False).groupby(['hub_id', 'item_id']).cumcount()
al['qty_exec'] = al.qty_exec + (al['rank'] < (al.tgt - short)).astype(int)
al[['site_id', 'item_id', 'qty_alloc', 'qty_exec']].to_csv(OUT / 'q2_current_plan_lines.csv', index=False)

m = base.merge(al[['site_id', 'item_id', 'qty_alloc', 'qty_exec']], on=['site_id', 'item_id'], how='left').fillna({'qty_alloc': 0, 'qty_exec': 0})
for v, col in (('written', 'qty_alloc'), ('executed', 'qty_exec')):
    m[f'covered_{v}'] = np.minimum(m.firm_due, m.usable + m[col])
m['covered_stock_only'] = np.minimum(m.firm_due, m.usable)
m.to_csv(OUT / 'q2_coverage_site_item.csv', index=False)
d = m[m.firm_due > 0]
def cov(g):
    return pd.Series({'firm_due': g.firm_due.sum(), 'stock_only': g.covered_stock_only.sum() / g.firm_due.sum(),
                      'plan_written': g.covered_written.sum() / g.firm_due.sum(), 'plan_executed': g.covered_executed.sum() / g.firm_due.sum(),
                      'short_units_executed': (g.firm_due - g.covered_executed).sum(),
                      'site_items_short_executed': int((g.covered_executed < g.firm_due).sum())})
fam = d.groupby('family_cd').apply(cov, include_groups=False)
tot = cov(d)
out = {'backend': backend(), 'current_plan': cur.to_dict(), 'plans': plans.to_dict('records'),
       'rule': 'current = highest version with status REL (SOP-114, DOC-03166); WIP v4 is a draft, ARC v2 archived',
       'plan_lines': len(al), 'plan_units': int(al.qty_alloc.sum()), 'plan_units_executable_after_cut': int(al.qty_exec.sum()),
       'hub_item_reconciliation': hi_check,
       'executed_assumption': 'plan lines scaled pro rata to the revised expected arrival of each hub-item (largest-remainder integer rounding); assumption, not a documented rule',
       'coverage_total': tot.to_dict(), 'coverage_by_family': fam.reset_index().to_dict('records'),
       'plan_alloc_to_sites_without_firm_due_units': int(m.loc[m.firm_due == 0, 'qty_alloc'].sum())}
dump('q2_summary.json', out)
print(json.dumps(out, indent=1, default=str))
