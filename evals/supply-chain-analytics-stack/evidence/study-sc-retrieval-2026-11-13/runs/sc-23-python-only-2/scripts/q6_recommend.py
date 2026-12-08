# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: package the proposal for review: integrity checks on the allocation file, by-hub-family totals,
priority-contract status and pending confirmations. Nothing is approved, booked or released."""
from common import *
import numpy as np

alloc = pd.read_csv(OUT / 'q4_allocation_proposed.csv')
det = pd.read_csv(OUT / 'q4_allocation_detail.csv')
s4 = json.load(open(OUT / 'q4_allocation_summary.json'))
s5 = json.load(open(OUT / 'q5_summary.json'))
held = pd.read_csv(OUT / 'q4_held_at_hub_no_carrying_site.csv')
asn = pd.read_csv(OUT / 'q1_asn_expected.csv')
site = q('select site_id, hub_id from dim_site'); hub = q('select hub_id, hub_cd from dim_hub')
item = q('select item_id, family_cd from dim_item')
stock = pd.read_csv(OUT / 'q1_usable_stock.csv')
firm_lines = pd.read_csv(OUT / 'q1_firm_due_lines.csv')
fc = pd.read_csv(OUT / 'q4_forecast.csv', usecols=['site_id', 'item_id', 'fcst_wk_2026_10_26'])

# integrity: columns, keys, non-negative ints, per hub-item totals == arriving expected supply
a = alloc.merge(site, on='site_id').merge(item, on='item_id')
arr = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id']).qty_expected.sum().rename('supply').reset_index()
chk = a.groupby(['hub_id', 'item_id']).units.sum().reset_index().merge(arr, on=['hub_id', 'item_id'], how='outer').fillna(0)
heldk = held.set_index(['hub_id', 'item_id']).index
chk['held'] = chk.set_index(['hub_id', 'item_id']).index.isin(heldk)
integrity = {'columns': list(alloc.columns), 'rows': int(len(alloc)), 'duplicate_keys': int(alloc[['site_id', 'item_id']].duplicated().sum()),
             'negative_or_nonint': int(((alloc.units < 0) | (alloc.units != alloc.units.round())).sum()),
             'hub_items_over_supply': int((chk.units > chk.supply).sum()),
             'hub_items_under_supply_excluding_held': int(((chk.units < chk.supply) & ~chk.held).sum()),
             'units_allocated': int(alloc.units.sum()), 'units_arriving_expected': int(arr.supply.sum()), 'units_held_at_hub': int(held.supply.sum()),
             'kestrel_units_allocated': int(a[a.family_cd.isin(['FRAME', 'SENSOR'])].units.sum()),
             'kestrel_units_expected': int(asn[asn.arrives_by_cutoff & (asn.sup_id == 1)].qty_expected.sum())}
assert integrity['duplicate_keys'] == 0 and integrity['negative_or_nonint'] == 0 and integrity['hub_items_over_supply'] == 0
assert integrity['hub_items_under_supply_excluding_held'] == 0

by_hub_family = {h: {f: int(v) for f, v in g.droplevel(0).items()} for h, g in a.merge(hub, on='hub_id').groupby(['hub_cd', 'family_cd']).units.sum().groupby(level=0)}

# priority contracts: status of each firm due line, plus same-hub lateral-transfer candidates for any residual gap (proposal only)
pri = firm_lines[firm_lines.priority_contract].merge(det[['site_id', 'item_id', 'units', 'usable_ea']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
pri = pri.merge(stock.rename(columns={'usable_ea': 'stock'}), on=['site_id', 'item_id'], how='left').fillna({'stock': 0})
pri['available_by_need_by'] = pri.stock + pri.units
pri['gap'] = (pri.qty_ord - pri.available_by_need_by).clip(lower=0)
donors = []
for r in pri[pri.gap > 0].itertuples():
    h = int(site.loc[site.site_id == r.site_id, 'hub_id'].iloc[0])
    c = stock[(stock.item_id == r.item_id) & (stock.site_id != r.site_id)].merge(site, on='site_id').query('hub_id == @h')
    c = c.merge(fc, on=['site_id', 'item_id'], how='left').merge(det[['site_id', 'item_id', 'firm_due']], on=['site_id', 'item_id'], how='left').fillna({'firm_due': 0})
    c['surplus_after_own_week_demand'] = c.usable_ea - np.maximum(c.fcst_wk_2026_10_26, c.firm_due) if False else c.usable_ea - c[['fcst_wk_2026_10_26', 'firm_due']].max(axis=1)
    c = c.sort_values('surplus_after_own_week_demand', ascending=False)
    next_asn = asn[(asn.hub_id == h) & (asn.item_id == r.item_id)].sort_values('eta_dt')[['asn_id', 'eta_dt', 'qty_expected']].head(3).to_dict('records')
    donors.append({'cust_id': int(r.cust_id), 'so_id': int(r.so_id), 'site_id': int(r.site_id), 'item_id': int(r.item_id), 'gap': int(r.gap),
                   'hub_id': h, 'next_asns_for_hub_item': next_asn,
                   'same_hub_sites_with_stock': c.head(5)[['site_id', 'usable_ea', 'fcst_wk_2026_10_26', 'firm_due', 'surplus_after_own_week_demand']].round(1).to_dict('records')})

pending = [
    'Planner/S&OP approval of the proposed allocation (outputs/q4_allocation_proposed.csv); nothing has been released or booked.',
    'Kestrel (KCL-2026-118 and R1): written confirmation that ASNs not listed in the notice (4,354 Kestrel ASNs) ship at full ASN quantity, and that R1 quantities for HUB-CE-18 hold.',
    'Keystone Foods 1151 (P1 from 2026-10-24, DOC-04408): SO 4102 line 1 item 2011 at site 344 has 63 units uncovered; no receipt for hub HUB-SE-14/item 2011 by 2026-11-01. Confirm a same-hub lateral transfer (candidates in outputs/q6_summary.json) or customer-agreed date.',
    'Update dim_customer tier for Keystone Foods 1151, Lumen Foods 3683 and Juniper Labs 4866 (table shows STD; contract amendments make them P1 from 2026-10-24). Birch Foods 5694 becomes P1 only on 2026-12-02 (DOC-05282), outside this horizon.',
    'Disposition of 341,985 arriving units on 998 hub-items with no carrying site in the hub (held at hub; outputs/q4_held_at_hub_no_carrying_site.csv).',
    'Expedite decision (Finance/Procurement): Cobalt DOC-06981 763 FRAME @ USD 18 (USD 13,734, valid to 2026-11-05) and Ember DOC-00658 600 DRIVE @ USD 40 (USD 24,000, valid to 2026-11-05). Confirm SKU mix, delivery hub(s) and supplier qualification; neither is a current source in `sourcing`. Delta DOC-07726 sensor quote expired 2026-10-25 and was not used.',
    'Demand planning: BASE forecast in fcst_weekly is uncorrelated with recent sales (r≈0.00); confirm it should not drive allocation. Proposal uses the backtested history model (advisory).',
]
res = {'backend': backend(), 'integrity': integrity, 'priority_lines': pri[['so_id', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'stock', 'units', 'available_by_need_by', 'gap']].to_dict('records'),
       'lateral_transfer_candidates': donors, 'pending_confirmations': pending}
write_json('q6_summary.json', res)
Path(RUN / 'answers').mkdir(exist_ok=True)
with open(RUN / 'answers' / 'q6.json', 'w') as f:
    json.dump({'status': 'PROPOSED_FOR_REVIEW', 'allocation_file': 'outputs/q4_allocation_proposed.csv', 'by_hub_family': by_hub_family,
               'pending_confirmations': pending}, f, indent=2)
print(json.dumps(res, indent=1, default=str)[:5000])
