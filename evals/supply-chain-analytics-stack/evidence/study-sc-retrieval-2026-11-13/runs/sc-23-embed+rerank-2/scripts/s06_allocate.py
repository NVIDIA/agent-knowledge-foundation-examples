# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive by 2026-11-01 (formal revisions applied),
priority-contract firm orders first, then firm orders, then our history-based forecast. Compared with the
current equal-split rule on identical inputs."""
import json
import numpy as np
import pandas as pd
from common import read, OUT, backend, write_json
from alloc_lib import needs, solve, equal_split, evaluate, TIERS

panel = pd.read_csv(OUT / 'q1_site_item_panel.csv')
fc = pd.read_csv(OUT / 'q4_forecast_site_item.csv')
fc_cols = ['site_id', 'item_id', 'fc_2026-11-02', 'fc_2026-11-09', 'fc_2026-11-16', 'fc_2026-11-23', 'method']
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
supply = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id'], as_index=False).qty_rev.sum().rename(columns={'qty_rev': 'S'})

full = needs(panel, fc[fc_cols])
sol, info = solve(full, supply, tag='q4_base', out_dir=OUT)
assert sol is not None, info
full = full.merge(sol[['site_id', 'item_id', 'units', 'u_lp'] + ['fill_' + t for t in TIERS]], on=['site_id', 'item_id'], how='left')
full['units'] = full.units.fillna(0).astype(int)
cur = equal_split(full, supply).rename(columns={'units': 'units_current_rule'})
full = full.merge(cur, on=['site_id', 'item_id'], how='left')
full['units_current_rule'] = full.units_current_rule.fillna(0).astype(int)

# allocation file: one row per site and item receiving units
hubs = read('dim_hub')[['hub_id', 'hub_cd']]
alloc = full[full.units > 0][['site_id', 'item_id', 'units']].sort_values(['site_id', 'item_id'])
alloc.to_csv(OUT / 'q4_allocation_proposed.csv', index=False)
full.to_csv(OUT / 'q4_allocation_detail.csv', index=False)

# independent re-check of the file against supply
chk = alloc.merge(panel[['site_id', 'item_id', 'hub_id']], on=['site_id', 'item_id']).groupby(['hub_id', 'item_id']).units.sum() \
    .reset_index().merge(supply, on=['hub_id', 'item_id'], how='left')
by_hf = alloc.merge(panel[['site_id', 'item_id', 'hub_id', 'family_cd']], on=['site_id', 'item_id']).merge(hubs, on='hub_id') \
    .groupby(['hub_cd', 'family_cd']).units.sum().unstack(fill_value=0)
sup_hf = supply.merge(panel[['item_id', 'family_cd']].drop_duplicates(), on='item_id').merge(hubs, on='hub_id') \
    .groupby(['hub_cd', 'family_cd']).S.sum().unstack(fill_value=0)
ev_prop = evaluate(full, 'units'); ev_cur = evaluate(full, 'units_current_rule')
moved = (full.units - full.units_current_rule).abs()
summary = dict(
    backend=f"{info['solver']}; {backend()}",
    lp=info, lp_arrays=['outputs/lp_q4_base_A_ub.npz', 'outputs/lp_q4_base_A_eq.npz', 'outputs/lp_q4_base_vectors.npz'],
    inputs=dict(supply='q1_asn_revised.csv (ASN eta<=2026-11-01, KCL-2026-118 + R1 applied)', stock='usable status 10, CS->EA',
                firm='R/STD req<=2026-11-02', priority='contract amendments in force by 2026-11-02 (1151, 3683, 4866)',
                forecast='q4_forecast_site_item.csv (ols_trend; fallback 4-wk mean)', base_fcst_used=False),
    tier_totals={t: int(full[t].sum()) for t in TIERS},
    tier_filled={t: round(float(full['fill_' + t].sum()), 1) for t in TIERS},
    file_check=dict(rows=len(alloc), units=int(alloc.units.sum()), supply_units=int(supply.S.sum()),
                    hub_items_over_supply=int((chk.units > chk.S).sum()), hub_items_without_supply=int(chk.S.isna().sum()),
                    duplicate_keys=int(alloc.duplicated(['site_id', 'item_id']).sum()), negative=int((alloc.units < 0).sum())),
    proposed=ev_prop, current_rule_same_inputs=ev_cur,
    units_moved_vs_current_rule=int(moved.sum() / 2),
    by_hub_family=by_hf.astype(int).to_dict(orient='index'),
    supply_by_hub_family=sup_hf.astype(int).to_dict(orient='index'),
)
write_json('q4_allocation_summary.json', summary)
print(json.dumps({k: v for k, v in summary.items() if k not in ('by_hub_family', 'supply_by_hub_family')}, indent=1, default=str))
