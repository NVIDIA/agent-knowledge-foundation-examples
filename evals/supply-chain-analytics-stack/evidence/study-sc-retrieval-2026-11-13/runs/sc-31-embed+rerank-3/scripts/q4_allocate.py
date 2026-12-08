# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of the units that will actually arrive by 2026-11-01 (base supply = ASN with KCL-2026-118 + R1)."""
import json
import pandas as pd
from common import OUT, write_json, write_csv, backend
from alloc_core import load_needs, supply_from_asn, allocate, evaluate, current_rule

needs = load_needs()
sup = supply_from_asn(1.0)
n, diag = allocate(needs, sup, tag='base', save_arrays=True)
diag.pop('expedite_df')
alloc = n[n.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
alloc.to_csv(OUT / 'q4_allocation_proposed.csv', index=False)  # exact schema requested; backend in sidecar below
cur = current_rule(needs, sup)
m_new, m_cur = evaluate(n, 'units'), evaluate(cur, 'cur_units')
hf = n.groupby(['hub_id', 'family_cd']).units.sum().reset_index()
from common import sql
hf = hf.merge(sql('select hub_id,hub_cd from dim_hub'), on='hub_id')
write_csv('q4_allocation_by_hub_family.csv', hf)
held = sup.merge(n.groupby(['hub_id', 'item_id']).agg(sites=('site_id', 'size'), alloc=('units', 'sum'), fc=('fcst_wk_2026_11_02', 'sum')).reset_index(), how='left')
held['held'] = held.arriving - held.alloc.fillna(0)
held_break = {'no_site_in_hub_carries_item': float(held[held.sites.isna()].held.sum()), 'sites_carry_item_but_zero_forecast_and_need': float(held[held.sites.notna()].held.sum()),
              'hub_items_no_site': int(held.sites.isna().sum())}
tiers = n[['x_prio', 'x_firm', 'x_fcst', 'x_buffer']].sum().astype(int).to_dict()
# BASE-forecast sensitivity: same model with advisory BASE forecast in tier 3
nb = needs.copy(); nb['fcst_wk_2026_11_02'] = nb.base_fcst
import numpy as np
nb['need_fcst'] = np.round(np.maximum(0, nb.firm_due + nb.fcst_wk_2026_11_02 - nb.usable_stock) - nb.need_prio - nb.need_firm, 0)
nbb, _ = allocate(nb, sup, tag='base_fcstBASE')
diff = n[['site_id', 'item_id', 'units']].merge(nbb[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], suffixes=('', '_b'))
out = {'allocation_file': 'outputs/q4_allocation_proposed.csv', 'allocation_rows': len(alloc), 'diagnostics': diag, 'units_by_tier': tiers, 'held_at_hub_breakdown': held_break,
       'proposed_metrics': m_new, 'current_rule_metrics_same_assumptions': m_cur,
       'forecast_used': 'q4_forecast_site_item.csv (MA13, backtested) for tier 3; BASE advisory used only as sensitivity',
       'sensitivity_BASE_forecast': {'firm_metrics_identical': evaluate(nbb)['firm_short_units'] == m_new['firm_short_units'],
                                     'site_items_changed_gt_5_units': int(((diff.units - diff.units_b).abs() > 5).sum()),
                                     'units_moved': int((diff.units - diff.units_b).abs().sum() / 2)},
       'lp_arrays': ['outputs/lp_base_A_ub.npz', 'outputs/lp_base_vectors.npz'], 'status': 'PROPOSED_FOR_REVIEW'}
write_json('q4_allocation.json', out)
json.dump({'backend': backend(), 'solver': diag['solver'], 'file': 'q4_allocation_proposed.csv'}, open(OUT / 'q4_allocation_proposed.meta.json', 'w'), indent=1)
print(json.dumps(out, indent=1, default=str))
