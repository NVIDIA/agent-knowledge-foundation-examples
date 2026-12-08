# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive (base supply = ASN + KCL-2026-118 + R1), firm orders first
(P1 incl. in-force contract amendments), then the backtested need-by-week forecast, then weeks 2-4."""
import hashlib

import pandas as pd

from alloc_model import SOLVER, current_rule, evaluate, load_static, solve, supply
from common import OUT, backend, write_json

static = load_static()
hs, _ = supply({})
res, receipt = solve(static, hs, save_arrays='q4_lp_arrays_base.npz')
assert res is not None, receipt
alloc = res['alloc']
alloc[alloc.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id']).to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
alloc.to_csv(OUT / 'q4_allocation_proposed_detail.csv', index=False)
cur = current_rule(static, hs)
ev = [evaluate(static, cur, hs, 'current_rule_base'), evaluate(static, alloc, hs, 'proposed_lp_base')]
by_hf = alloc.groupby(['hub_id', 'family_cd']).units.sum().unstack(fill_value=0)
seg_tot = alloc[[c for c in alloc.columns if c.startswith(('p1_', 'other_', 'wk', 'surplus'))]].sum().round(1).to_dict()
diff = alloc[['site_id', 'item_id', 'units']].merge(cur.rename(columns={'units': 'cur'}), on=['site_id', 'item_id'], how='outer').fillna(0)
write_json('q4_allocation_summary.json', {
    'backend': backend(), 'solver': SOLVER, 'lp_receipt': receipt, 'evidence_class': 'optimization recommendation (proposed, not approved)',
    'inputs': {'supply_units': float(hs.S.sum()), 'supply_hub_items': len(hs), 'forecast': 'outputs/q4_forecast.csv (used_* columns)',
               'needs_units': static['needs'][['need_p1', 'need_other', 'need_wk1', 'need_wk24']].sum().round(1).to_dict()},
    'segments_filled_units': seg_tot,
    'scorecard': ev,
    'site_items_changed_vs_current_rule_gt_1_unit': int(((diff.units - diff.cur).abs() > 1).sum()),
    'allocation_file': 'outputs/q4_allocation_proposed.csv',
    'allocation_sha256': hashlib.sha256(open(OUT / 'q4_allocation_proposed.csv', 'rb').read()).hexdigest(),
    'by_hub_family': {int(h): {f: int(v) for f, v in r.items()} for h, r in by_hf.iterrows()},
})
print(receipt, pd.DataFrame(ev).T, seg_tot, sep='\n')
