# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current plan = highest version with status REL (SOP-114).
Projects due-order coverage (usable stock + allocation vs firm due) per site and item, as written and on revised supply."""
import numpy as np
import pandas as pd

from common import OUT, backend, q, write_json

BACKEND = backend('pandas')
plans = q('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
plan_id = int(cur.plan_id)

sites = q('select site_id, hub_id from dim_site')
items = q('select item_id, family_cd from dim_item')
alloc = q('select site_id, item_id, qty_alloc from alloc_line where plan_id=?', (plan_id,)).merge(sites, on='site_id')
asn = pd.read_csv(OUT / 'q1_asn_effective.csv')
arr = asn[asn.arrives_by_need_by].groupby(['hub_id', 'item_id'], as_index=False)[['qty_ship', 'qty_effective']].sum()
fc = q("select site_id, item_id, qty_fcst from fcst_weekly where wk_start='2026-11-02'")
usable = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due.csv')

# ---- reverse-engineer the rule behind the REL plan ----
g = alloc.groupby(['hub_id', 'item_id']).agg(plan_total=('qty_alloc', 'sum'), n_sites=('qty_alloc', 'size'),
                                             mn=('qty_alloc', 'min'), mx=('qty_alloc', 'max')).reset_index()
nfc = fc.merge(sites, on='site_id').groupby(['hub_id', 'item_id']).size().rename('n_fc_sites').reset_index()
chk = arr.merge(g, on=['hub_id', 'item_id'], how='left').merge(nfc, on=['hub_id', 'item_id'], how='left')
planned = chk.plan_total.notna()
rule = {
    'hub_items_arriving': len(chk), 'hub_items_in_plan': int(planned.sum()),
    'plan_total_equals_original_asn_share': float((chk.plan_total[planned] == chk.qty_ship[planned]).mean()),
    'plan_total_equals_revised_supply_share': float((chk.plan_total[planned] == chk.qty_effective[planned]).mean()),
    'sites_equal_sites_with_forecast_row_share': float((chk.n_sites[planned] == chk.n_fc_sites[planned]).mean()),
    'equal_split_within_1_unit_share': float(((chk.mx - chk.mn)[planned] <= 1).mean()),
    'arriving_hub_items_not_in_plan': int((~planned).sum()),
    'arriving_units_not_in_plan_original': int(chk.loc[~planned, 'qty_ship'].sum()),
    'arriving_units_not_in_plan_revised': int(chk.loc[~planned, 'qty_effective'].sum()),
    'not_in_plan_have_forecast_sites': int(chk.loc[~planned, 'n_fc_sites'].notna().sum()),
    'inferred_rule': 'Each arriving ASN (original quantity) is split equally (largest-remainder, +/-1 unit) across the '
                     'hub\'s sites that carry a BASE forecast row for week 2026-11-02; hub-items with no such site are left unallocated. '
                     'Firm orders, stock and customer priority are not inputs.',
}


def equal_split(supply, recips):
    """Current rule applied to any supply: equal split with largest remainder, deterministic by site_id."""
    r = recips.merge(supply, on=['hub_id', 'item_id']).sort_values(['hub_id', 'item_id', 'site_id'])
    n = r.groupby(['hub_id', 'item_id']).site_id.transform('size')
    base = r.qty // n
    rank = r.groupby(['hub_id', 'item_id']).cumcount()
    r['units'] = (base + (rank < (r.qty - base * n)).astype(int)).astype(int)
    return r[['site_id', 'item_id', 'units']]


recips = fc[['site_id', 'item_id']].merge(sites, on='site_id')
rerun = equal_split(arr.rename(columns={'qty_ship': 'qty'})[['hub_id', 'item_id', 'qty']], recips)
cmp_ = alloc.merge(rerun, on=['site_id', 'item_id'], how='outer').fillna(0)
rule['rule_replay_exact_match_share'] = float((cmp_.qty_alloc == cmp_.units).mean())
cur_on_revised = equal_split(arr.rename(columns={'qty_effective': 'qty'})[['hub_id', 'item_id', 'qty']], recips)
cur_on_revised.to_csv(OUT / 'q2_current_rule_on_revised_supply.csv', index=False)


def coverage(alloc_df, col, label):
    b = (firm.merge(usable, on=['site_id', 'item_id'], how='left')
         .merge(alloc_df.rename(columns={col: 'alloc'})[['site_id', 'item_id', 'alloc']], on=['site_id', 'item_id'], how='left')
         .fillna({'usable_ea': 0, 'alloc': 0}))
    b['stock_cover'] = np.minimum(b.firm_due, b.usable_ea)
    b['covered'] = np.minimum(b.firm_due, b.usable_ea + b.alloc)
    b['short'] = b.firm_due - b.covered
    b['scenario'] = label
    return b


a_written = coverage(alloc, 'qty_alloc', 'REL plan as written (original ASN qty)')
a_revised = coverage(cur_on_revised, 'units', 'current rule on revised supply')
a_stock = coverage(alloc.assign(qty_alloc=0), 'qty_alloc', 'stock only')
res = []
for b in (a_stock, a_written, a_revised):
    res.append({'scenario': b.scenario.iloc[0], 'firm_due_units': int(b.firm_due.sum()), 'covered_units': int(b.covered.sum()),
                'short_units': int(b.short.sum()), 'coverage_pct': round(100 * b.covered.sum() / b.firm_due.sum(), 2),
                'site_items_short': int((b.short > 0).sum()), 'site_items_with_firm_due': len(b),
                'sites_with_any_short': int(b.loc[b.short > 0, 'site_id'].nunique()),
                'priority_firm_due_units': int(b.firm_due_priority.sum())})
pd.concat([a_written, a_revised]).to_csv(OUT / 'q2_coverage_site_item.csv', index=False)

# plan totals by family and the share of plan units going to site-items with firm due
p = alloc.merge(items, on='item_id').merge(firm, on=['site_id', 'item_id'], how='left').fillna({'firm_due': 0})
by_family = p.groupby('family_cd').agg(plan_units=('qty_alloc', 'sum'), lines=('qty_alloc', 'size'),
                                       units_to_site_items_with_firm_due=('qty_alloc', lambda s: int(s[p.loc[s.index, 'firm_due'] > 0].sum()))).reset_index()
fd = firm.merge(alloc[['site_id', 'item_id']].assign(in_plan=1), on=['site_id', 'item_id'], how='left')
rule['firm_due_site_items_without_any_plan_line'] = int(fd.in_plan.isna().sum())
rule['firm_due_units_at_site_items_without_plan_line'] = int(fd.loc[fd.in_plan.isna(), 'firm_due'].sum())
fam_cov = a_written.merge(items, on='item_id').groupby('family_cd')[['firm_due', 'covered', 'short']].sum()
fam_cov_rev = a_revised.merge(items, on='item_id').groupby('family_cd')[['firm_due', 'covered', 'short']].sum()
fam_cov = fam_cov.join(fam_cov_rev, rsuffix='_revised').reset_index()
fam_cov.to_csv(OUT / 'q2_coverage_by_family.csv', index=False)

out = {'backend': BACKEND, 'current_plan': cur.to_dict(), 'other_plans': plans.to_dict(orient='records'),
       'plan_lines': len(alloc), 'plan_units': int(alloc.qty_alloc.sum()), 'plan_sites': int(alloc.site_id.nunique()),
       'rule_check': rule, 'coverage': res, 'plan_by_family': by_family.to_dict(orient='records'),
       'coverage_by_family': fam_cov.to_dict(orient='records')}
write_json('q2_current_plan.json', out)
print(pd.DataFrame(res).to_string())
print(rule)
print(fam_cov.to_string())
