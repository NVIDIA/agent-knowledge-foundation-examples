# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current REL plan by site/item and projected firm due-order coverage."""
from common import *

plans = q('select * from alloc_plan')
rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
PLAN_ID = int(rel.plan_id)
site = q('select site_id, hub_id from dim_site')
item = q('select item_id, family_cd from dim_item')
al = q('select site_id, item_id, qty_alloc from alloc_line where plan_id = ?', params=(PLAN_ID,)).merge(site, on='site_id')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm = pd.read_csv(OUT / 'q1_firm_due_site_item.csv').merge(site, on='site_id')
asn = pd.read_csv(OUT / 'q1_asn_expected.csv')
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id', 'sup_id']).agg(asn_qty=('qty_ship', 'sum'), expected_qty=('qty_expected', 'sum')).reset_index()

# --- infer the rule the plan follows
g = al.groupby(['hub_id', 'item_id']).qty_alloc.agg(['sum', 'max', 'min', 'size']).reset_index()
g = g.merge(arr, on=['hub_id', 'item_id'], how='outer')
rule = {
    'plan_hub_items': int(g['sum'].notna().sum()),
    'plan_total_equals_original_asn_arrivals_share': float((g['sum'] == g.asn_qty).mean()),
    'plan_equal_split_share(max-min<=1)': float(((g['max'] - g['min']) <= 1)[g['sum'].notna()].mean()),
    'arriving_hub_items_without_plan_lines': int(g['sum'].isna().sum()),
    'arriving_units_without_plan_lines_original': int(g.loc[g['sum'].isna(), 'asn_qty'].sum()),
    'arriving_units_without_plan_lines_expected': int(g.loc[g['sum'].isna(), 'expected_qty'].sum()),
}
carriers = q("select distinct site_id, item_id from fcst_weekly where wk_start='2026-11-02'").merge(site, on='site_id')
cnt = carriers.groupby(['hub_id', 'item_id']).size().rename('carrying_sites').reset_index()
chk = g.merge(cnt, on=['hub_id', 'item_id'], how='left')
rule['plan_sites_equal_all_carrying_sites_share'] = float((chk['size'] == chk.carrying_sites)[chk['sum'].notna()].mean())
rule['hub_items_without_plan_have_no_carrying_site'] = bool(chk.loc[chk['sum'].isna(), 'carrying_sites'].isna().all())
rule['inferred_rule'] = ('Equal split of each hub-item ASN quantity (original, unrevised) due by 2026-11-01 across every site in the hub '
                         'that carries the item (has a forecast row); hub-items with no carrying site get no lines.')

# --- plan as written vs supply that will actually arrive
gp = g[g['sum'].notna()]
phantom = gp.assign(phantom=gp['sum'] - gp.expected_qty)
ph_sup = phantom.groupby('sup_id').agg(planned=('sum', 'sum'), expected=('expected_qty', 'sum'), phantom=('phantom', 'sum')).reset_index()

# --- current rule re-applied to actual arrivals (equal split, largest remainder), = 'current rules' control
def equal_split(lines, supply, key=['hub_id', 'item_id'], col='expected_qty'):
    d = lines[key + ['site_id']].merge(supply[key + [col]], on=key, how='inner')
    d = d.sort_values(key + ['site_id'])
    n = d.groupby(key).site_id.transform('size')
    base = d[col] // n
    rem = d[col] - base * n
    rank = d.groupby(key).cumcount()
    d['units'] = (base + (rank < rem)).astype(int)
    return d[key + ['site_id', 'units']]

cur = equal_split(al, arr.groupby(['hub_id', 'item_id']).expected_qty.sum().reset_index())

def coverage(alloc, label):
    d = firm.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').merge(stock, on=['site_id', 'item_id'], how='left').fillna({'units': 0, 'usable_ea': 0})
    d['available'] = d.usable_ea + d.units
    d['covered'] = d[['firm_due', 'available']].min(axis=1)
    d['short'] = d.firm_due - d.covered
    d['covered_by_stock'] = d[['firm_due', 'usable_ea']].min(axis=1)
    d = d.merge(item, on='item_id')
    out = {'label': label, 'firm_due_units': int(d.firm_due.sum()), 'covered_units': int(d.covered.sum()), 'short_units': int(d.short.sum()),
           'coverage_pct': round(100 * d.covered.sum() / d.firm_due.sum(), 2), 'site_items_with_firm_due': int(len(d)),
           'site_items_short': int((d.short > 0).sum()), 'covered_by_stock_alone_units': int(d.covered_by_stock.sum()),
           'priority_due_units': int(d.priority_due.sum()),
           'priority_short_units': int(d.loc[d.priority_due > 0, ['priority_due', 'available']].assign(s=lambda x: (x.priority_due - x.available).clip(lower=0)).s.sum())}
    fam = d.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), covered=('covered', 'sum'), short=('short', 'sum')).reset_index()
    fam['coverage_pct'] = (100 * fam.covered / fam.firm_due).round(2)
    return out, fam, d

al_units = al.rename(columns={'qty_alloc': 'units'})
cov_written, fam_written, det_written = coverage(al_units, 'REL plan as written (assumes unrevised ASN quantities)')
cov_actual, fam_actual, det_actual = coverage(cur, 'current rule applied to supply that will arrive (revised Kestrel quantities)')
cov_stock, fam_stock, _ = coverage(al_units.assign(units=0), 'usable stock only, no receipts')
firm_not_carried = firm.merge(carriers, on=['site_id', 'item_id'], how='left', indicator=True)
fam_written.assign(view='plan_as_written').to_csv(OUT / 'q2_coverage_by_family.csv', index=False)
fam_actual.assign(view='current_rule_actual_supply').to_csv(OUT / 'q2_coverage_by_family.csv', mode='a', header=False, index=False)
cur.to_csv(OUT / 'q2_current_rule_actual_supply_alloc.csv', index=False)
det_actual.to_csv(OUT / 'q2_firm_coverage_detail_current_rule.csv', index=False)
by_fam_plan = al.merge(item, on='item_id').groupby('family_cd').qty_alloc.sum().to_dict()
res = {
    'backend': backend(), 'plan_used': rel.to_dict(), 'plans_seen': plans.to_dict('records'),
    'rule_inference': rule,
    'plan_lines': int(len(al)), 'plan_units': int(al.qty_alloc.sum()), 'plan_units_by_family': by_fam_plan,
    'phantom_units_by_supplier': ph_sup.to_dict('records'),
    'coverage': [cov_stock, cov_written, cov_actual],
    'firm_due_site_items_at_non_carrying_sites': int((firm_not_carried._merge == 'left_only').sum()),
    'firm_due_units_at_non_carrying_sites': int(firm_not_carried.loc[firm_not_carried._merge == 'left_only', 'firm_due'].sum()),
}
write_json('q2_summary.json', res)
print(json.dumps(res, indent=1, default=str)); print(fam_written); print(fam_actual)
