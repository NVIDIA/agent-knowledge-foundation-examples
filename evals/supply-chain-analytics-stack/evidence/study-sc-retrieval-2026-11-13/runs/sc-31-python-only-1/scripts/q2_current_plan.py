# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current plan = highest-version REL plan (SOP-114)."""
import pandas as pd
from common import sql, write_csv, write_json, OUT, firm_lines, fill_lines, coverage_summary

plans = sql('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
plan_id = int(cur.plan_id)
site = sql('select site_id, hub_id from dim_site')
item = sql('select item_id, family_cd from dim_item')
al = sql(f'select site_id, item_id, qty_alloc from alloc_line where plan_id={plan_id}').merge(site, on='site_id').merge(item, on='item_id')

sup = pd.read_csv(OUT / 'q1_asn_supply.csv')
arr = sup[sup.arrives_by_cutoff].groupby(['hub_id', 'item_id']).agg(
    sup_id=('sup_id', 'first'), asn_orig=('qty_ship', 'sum'), revised=('revised_qty', 'sum')).reset_index()
hub_plan = al.groupby(['hub_id', 'item_id'])['qty_alloc'].sum().rename('plan_total').reset_index()
recon = arr.merge(hub_plan, on=['hub_id', 'item_id'], how='outer', indicator=True)
recon_counts = recon.assign(kestrel=recon.sup_id == 1).groupby(['_merge', 'kestrel'], observed=True).agg(n=('hub_id', 'size'), asn_orig=('asn_orig', 'sum'),
                                                                revised=('revised', 'sum'), plan=('plan_total', 'sum')).reset_index()
both = recon[recon._merge == 'both']
plan_eq_asn = int((both.plan_total == both.asn_orig).sum())
unplanned = recon[recon._merge == 'left_only'].merge(
    sup[sup.arrives_by_cutoff].groupby(['hub_id', 'item_id']).eta_dt.max().reset_index(), on=['hub_id', 'item_id'])

# plan executed on what actually arrives: plan shares scaled pro rata per hub-item (floor + largest remainder)
def prorata_scale(al, recon):
    s = al.merge(recon[['hub_id', 'item_id', 'revised', 'plan_total']], on=['hub_id', 'item_id'], how='left')
    s['ratio'] = (s.revised / s.plan_total).clip(upper=1).fillna(0)
    s['raw'] = s.qty_alloc * s.ratio
    s['units'] = s.raw.astype(int)
    s['rem'] = s.raw - s.units
    tgt = s.groupby(['hub_id', 'item_id']).agg(t=('raw', 'sum'), u=('units', 'sum')).reset_index()
    tgt['extra'] = (tgt.t.round() - tgt.u).astype(int)
    s = s.merge(tgt[['hub_id', 'item_id', 'extra']], on=['hub_id', 'item_id'])
    s = s.sort_values(['hub_id', 'item_id', 'rem', 'site_id'], ascending=[True, True, False, True])
    s['rk'] = s.groupby(['hub_id', 'item_id']).cumcount()
    s['units'] += (s.rk < s.extra).astype(int)
    return s[['site_id', 'item_id', 'hub_id', 'family_cd', 'qty_alloc', 'units']]

scaled = prorata_scale(al, recon)
write_csv('q2_current_plan_scaled_to_arrivals.csv', scaled)

pos = pd.read_csv(OUT / 'q1_site_item_position.csv')[['site_id', 'item_id', 'usable_ea']]
fl = firm_lines()
stock = pos.set_index(['site_id', 'item_id'])['usable_ea']

def avail(alloc_series):
    return stock.add(alloc_series, fill_value=0)

cov = {}
for name, a in [('stock_only', stock * 0),
                ('plan_as_written_original_asn', al.set_index(['site_id', 'item_id'])['qty_alloc']),
                ('plan_scaled_to_revised_arrivals', scaled.set_index(['site_id', 'item_id'])['units'])]:
    f = fill_lines(fl, avail(a))
    cov[name] = coverage_summary(f)
    if name == 'plan_scaled_to_revised_arrivals':
        write_csv('q2_firm_line_fill_current.csv', f)

# site-item view of firm demand vs plan
fsi = fl.groupby(['site_id', 'item_id']).qty_ord.sum().rename('firm_due')
si = pd.concat([stock, fsi, al.set_index(['site_id', 'item_id']).qty_alloc, scaled.set_index(['site_id', 'item_id']).units.rename('alloc_scaled')], axis=1).fillna(0).reset_index()
si = si[si.firm_due > 0]
si['short_vs_stock'] = (si.firm_due - si.usable_ea).clip(lower=0)
si['short_after_plan'] = (si.firm_due - si.usable_ea - si.alloc_scaled).clip(lower=0)
plan_to_firm_short_sites = {
    'site_items_with_firm_due': int(len(si)),
    'site_items_short_on_stock_alone': int((si.short_vs_stock > 0).sum()),
    'units_short_on_stock_alone': int(si.short_vs_stock.sum()),
    'site_items_short_after_scaled_plan': int((si.short_after_plan > 0).sum()),
    'units_short_after_scaled_plan': int(si.short_after_plan.sum()),
    'stock_short_site_items_receiving_any_plan_alloc': int(((si.short_vs_stock > 0) & (si.qty_alloc > 0)).sum()),
}

by_family = al.groupby('family_cd').qty_alloc.sum().to_frame('plan_original').join(
    scaled.groupby('family_cd').units.sum().rename('plan_scaled')).reset_index()
by_hub = al.groupby('hub_id').qty_alloc.sum().to_frame('plan_original').join(scaled.groupby('hub_id').units.sum().rename('plan_scaled')).reset_index()
write_csv('q2_plan_by_family.csv', by_family)
write_csv('q2_plan_by_hub.csv', by_hub)

write_json('q2_summary.json', {
    'plans': plans.to_dict('records'), 'current_plan': {'plan_id': plan_id, 'version': int(cur.version), 'status': cur.status_cd, 'created': cur.created_ts,
                                                        'rule': 'highest version with status REL (SOP-114, DOC-07120)'},
    'plan_lines': len(al), 'plan_units': int(al.qty_alloc.sum()), 'plan_site_items': len(al),
    'plan_hub_items': len(hub_plan), 'plan_total_equals_original_asn_hub_items': plan_eq_asn, 'plan_hub_items_matched': len(both),
    'reconciliation_vs_arrivals': recon_counts.astype({'_merge': str}).to_dict('records'),
    'arriving_hub_items_not_in_plan': {'n': len(unplanned), 'revised_units': int(unplanned.revised.sum()),
                                       'eta_dates': unplanned.eta_dt.value_counts().to_dict(),
                                       'kestrel': int((unplanned.sup_id == 1).sum())},
    'plan_over_revised_arrivals_units': int((both.plan_total - both.revised).clip(lower=0).sum()),
    'firm_coverage': cov, 'firm_site_item_view': plan_to_firm_short_sites,
    'by_family': by_family.to_dict('records'),
})
print(open(OUT / 'q2_summary.json').read())
