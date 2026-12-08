# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive by 2026-11-01 (revised quantities)."""
import json
import numpy as np
import pandas as pd
from common import *
from alloc_core import *

d = load_core()
fc = pd.read_csv(OUT / 'q4_forecast_wk20261102.csv')
needs = build_needs(d, fc)
asn = d['asn']
supply = asn[asn.arrives_by].groupby(['hub_id', 'item_id'], as_index=False).agg(S=('qty_expected', 'sum'), sup_id=('sup_id', 'first'))
long, hi, diag = solve_lp(needs, supply, save_prefix='q4')
# independent oracle
wf = waterfill(needs, supply)
lp_t = long.pivot_table(index=['site_id', 'item_id'], columns='tier', values='y', aggfunc='sum', fill_value=0)
wf_t = wf.set_index(['site_id', 'item_id'])[['f1', 'f2', 'f3']]
cmpx = wf_t.join(lp_t, how='left').fillna(0)
diag['max_abs_diff_vs_waterfill_by_tier'] = {t: float((cmpx[f'f{t}'] - cmpx[t]).abs().max()) if t in cmpx else None for t in (1, 2, 3)}
alloc, held = integerize(long, hi, needs, d['alloc'], supply)
held = held.merge(d['item'][['item_id', 'item_cd', 'family_cd']]).merge(d['site'][['hub_id', 'hub_cd']].drop_duplicates())
write_csv('q4_held_at_hub.csv', held)
alloc = alloc.merge(d['site'][['site_id', 'hub_cd']]).merge(d['item'][['item_id', 'item_cd', 'family_cd']])
alloc = alloc[alloc.units > 0].sort_values(['site_id', 'item_id'])
alloc[['site_id', 'item_id', 'units']].to_csv(OUT / 'q4_proposed_allocation.csv', index=False)  # deliverable: exact 3 columns
write_csv('q4_proposed_allocation_detail.csv', alloc)
write_json('q4_proposed_allocation.meta.json', {'file': 'outputs/q4_proposed_allocation.csv', 'columns': ['site_id', 'item_id', 'units'],
           'note': 'deliverable kept to the 3 required columns; backend recorded here and in q4_allocation_summary.json',
           'status': 'PROPOSED_FOR_REVIEW'})

# check: no firm need left unmet at a hub-item that still had residual units
ev = evaluate(needs, alloc)
res_hi = alloc[alloc.resid_units > 0][['hub_id', 'item_id']].drop_duplicates()
bad = ev.merge(res_hi, on=['hub_id', 'item_id'])
diag['firm_short_where_residual_existed'] = float((bad.short_priority + bad.short_other).sum())
ev = ev.merge(supply[['hub_id', 'item_id']].assign(hub_supply=True), on=['hub_id', 'item_id'], how='left')
diag['priority_short_at_hub_items_with_supply'] = float(ev[ev.hub_supply.notna()].short_priority.sum())
diag['firm_short_at_hub_items_without_supply'] = float(ev[ev.hub_supply.isna()][['short_priority', 'short_other']].sum().sum())
write_csv('q4_site_item_eval.csv', ev[(ev.short_priority + ev.short_other) > 0])
# compare with current rule on identical assumptions (REL shares scaled to the same expected supply)
q2 = pd.read_csv(OUT / 'q2_plan_lines.csv')
cur = q2[['site_id', 'item_id', 'alloc_rel_scaled']].rename(columns={'alloc_rel_scaled': 'units'})
# arriving hub-items with no REL line (ETA 2026-11-01 Kestrel ASNs): current rule has no instruction -> unallocated
k_prop = kpis(evaluate(needs, alloc)); k_cur = kpis(evaluate(needs, cur))
k_asw = kpis(evaluate(needs, q2[['site_id', 'item_id', 'qty_alloc']].rename(columns={'qty_alloc': 'units'})))
hf = alloc.groupby(['hub_cd', 'family_cd']).units.sum().unstack(fill_value=0)
diff = alloc[['site_id', 'item_id', 'units']].merge(cur, on=['site_id', 'item_id'], how='outer', suffixes=('_prop', '_cur')).fillna(0)
write_json('q4_allocation_summary.json', {
    'lp': diag, 'forecast_used': 'outputs/q4_forecast_wk20261102.csv (qty_fcst, advisory)',
    'supply_hub_items': int(len(supply)), 'supply_units': int(supply.S.sum()), 'allocated_units': int(alloc.units.sum()), 'held_at_hub_units_no_site_carries_item': int(held.held_at_hub.sum()),
    'held_hub_items': int(len(held)), 'held_by_family': held.groupby('family_cd').held_at_hub.sum().astype(int).to_dict(),
    'need_units_by_tier': {f'N{t}': float(needs.merge(supply[['hub_id', 'item_id']])[f'N{t}'].sum()) for t in (1, 2, 3)},
    'filled_units_by_tier': {f'tier{t}': int(alloc[f'tier{t}_units'].sum()) for t in (1, 2, 3)},
    'residual_units_rel_share': int(alloc.resid_units.sum()),
    'kpi_proposed': k_prop, 'kpi_current_rule_after_cut': k_cur, 'kpi_rel_as_written_not_achievable': k_asw,
    'lines_changed_vs_current_rule_gt5units': int(((diff.units_prop - diff.units_cur).abs() > 5).sum()),
    'units_moved_vs_current_rule': float((diff.units_prop - diff.units_cur).clip(lower=0).sum()),
    'by_hub_family': {h: {f: int(v) for f, v in r.items()} for h, r in hf.iterrows()},
})
print(json.dumps({'lp': diag, 'prop': k_prop, 'cur': k_cur}, indent=1, default=str))
