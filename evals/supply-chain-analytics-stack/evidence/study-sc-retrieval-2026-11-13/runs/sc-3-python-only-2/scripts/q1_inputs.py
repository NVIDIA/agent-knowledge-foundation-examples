# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Stock, firm due orders, expected supply, supplier updates."""
import re
import pandas as pd
from common import *

d = load_core()
inv, stock, firm, so, asn, item, site = d['inv'], d['stock'], d['firm'], d['so'], d['asn'], d['item'], d['site']

# --- stock
inv_sum = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock_fam = stock.merge(item[['item_id', 'family_cd']]).groupby('family_cd').usable_ea.sum()

# --- orders
so_mix = so.groupby(['status_cd', 'ord_type_cd']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = firm.merge(item[['item_id', 'family_cd']])
firm_sum = firm.groupby(['priority_src']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum'), customers=('cust_id', 'nunique')).reset_index()
firm_fam = firm.groupby('family_cd').qty_ord.sum()
past_due = firm[firm.req_dt < AS_OF].qty_ord.sum()

# --- supply
asn['disrupted'] = asn.sup_id == DISRUPTED_SUP
sup = asn.groupby(['disrupted', 'family_cd', 'arrives_by']).agg(asns=('asn_id', 'size'), qty_asn=('qty_ship', 'sum'),
                                                               qty_expected=('qty_expected', 'sum'),
                                                               revised=('qty_revised', 'count')).reset_index()
k = asn[asn.disrupted]
kestrel_eta = k.groupby('eta_dt').agg(asns=('asn_id', 'size'), revised=('qty_revised', 'count'),
                                      qty_asn=('qty_ship', 'sum'), qty_expected=('qty_expected', 'sum')).reset_index()
rev = d['rev']
rev_check = rev.merge(asn[['asn_id', 'hub_cd', 'item_cd', 'qty_ship', 'sup_id']], on='asn_id', how='left', suffixes=('', '_tbl'))
checks = {
    'notice_rows': int(rev.qty_notice.notna().sum()), 'correction_rows': int(rev.qty_corr.notna().sum()),
    'notice_asn_missing_from_table': int(rev_check.qty_ship.isna().sum()),
    'notice_hub_or_item_mismatch': int(((rev_check.hub_cd != rev_check.hub_cd_tbl) | (rev_check.item_cd != rev_check.item_cd_tbl)).sum()),
    'notice_old_qty_mismatch': int((rev_check.qty_asn_doc != rev_check.qty_ship).sum()),
    'notice_non_kestrel': int((rev_check.sup_id != 1).sum()),
    'notice_ratio_mean': float((rev.qty_notice / rev.qty_asn_doc).mean()),
    'correction_ratio_mean_vs_asn': float((rev.qty_corr / rev.qty_asn_doc).dropna().mean()),
    'correction_hubs': sorted(rev[rev.qty_corr.notna()].hub_cd.unique().tolist()),
    'kestrel_arriving_asns_not_in_notice': int((k.arrives_by & k.qty_revised.isna()).sum()),
}

# demand that has no arriving supply at its hub
fh = firm.merge(site[['site_id', 'hub_id']])
arr = asn[asn.arrives_by][['hub_id', 'item_id']].drop_duplicates()
fh = fh.merge(arr.assign(has_supply=True), on=['hub_id', 'item_id'], how='left')
no_supply_units = int(fh[fh.has_supply.isna()].qty_ord.sum())

quotes = pd.DataFrame([
    {'doc_id': 'DOC-01531', 'supplier': 'Cobalt Supply 2', 'family': 'FRAME', 'units': 517, 'usd_per_unit': 40, 'valid_until': '2026-11-05'},
    {'doc_id': 'DOC-02167', 'supplier': 'Ember Manufacturing 4', 'family': 'DRIVE', 'units': 660, 'usd_per_unit': 24, 'valid_until': '2026-11-05'},
    {'doc_id': 'DOC-04007', 'supplier': 'Delta Industries 3', 'family': 'SENSOR', 'units': 641, 'usd_per_unit': 24, 'valid_until': '2026-10-25'}])
for q in quotes.itertuples():  # verify quote text against document
    t = doc(q.doc_id)
    assert f'expedite {q.units} ' in t and f'USD {q.usd_per_unit} ' in t and q.valid_until in t, q.doc_id
quotes['valid_as_of'] = quotes.valid_until >= AS_OF
src = d['sourcing']
quotes['supplier_in_sourcing_for_family'] = [bool(((src.sup_id == s) & (src.family_cd == f)).any())
                                             for s, f in zip([2, 4, 3], quotes.family)]

docs = pd.DataFrame([
    ('DOC-02102', 'Kestrel Components Ltd - Supply Planning', '2026-10-24', 'formal notice KCL-2026-118', 'binding for planning; ~40% cut on 13,500 FRAME/SENSOR ASNs (ETA 10-28..10-31)', 'HIGH - used'),
    ('DOC-02619', 'Kestrel Components Ltd - Supply Planning', '2026-10-25', 'formal correction KCL-2026-118-R1', 'supersedes notice for 750 HUB-CE-18 ASNs (~80% of ASN); others stand', 'HIGH - used, overrides DOC-02102'),
    ('DOC-03750', 'j.ortiz@kestrel-components.example', '2026-10-22', 'informal email', '"short roughly a third" on frames and sensors', 'LOW - superseded by formal notice; not used for quantities'),
    ('DOC-06259', 'Kestral Logistics (carrier, not supplier)', '2026-10-23', 'carrier notice', '2% freight surcharge, no quantity change', 'NOT RELEVANT - name look-alike'),
    ('DOC-00762', 'Planning Excellence', '2026-04-09', 'SOP-114 data definitions', 'usable stock, UoM, alias, firm demand, plan status, notices govern ASN', 'HIGH - governs definitions'),
    ('DOC-02910/05638/05792', 'Commercial Contracts', '2026-09-27..10-16', 'contract amendments', 'priority-one effective 2026-10-24', 'HIGH - used (overrides stale tier_cd=STD)'),
    ('DOC-06113', 'Commercial Contracts', '2026-10-23', 'contract amendment', 'Iris Health 5652 priority-one effective 2026-12-02', 'HIGH but not in force by need-by - excluded'),
    ('DOC-01531/02167/04007', 'supplier sales desks', '2026-10-21..24', 'expedite quotations', 'see quotes table', 'MEDIUM - commercial offers, not bookings'),
], columns=['doc', 'from', 'date', 'type', 'content', 'authority_and_use'])

write_csv('q1_inventory_status.csv', inv_sum)
write_csv('q1_supply_by_family.csv', sup)
write_csv('q1_kestrel_by_eta.csv', kestrel_eta)
write_csv('q1_order_mix.csv', so_mix)
write_csv('q1_quotes.csv', quotes)
write_csv('q1_documents.csv', docs)
write_csv('q1_amendments.csv', d['amend'])
write_json('q1_summary.json', {
    'as_of': AS_OF, 'need_by': NEED_BY, 'arrive_by': ARRIVE_BY,
    'stock': {'usable_ea_total': int(stock.usable_ea.sum()), 'usable_by_family': stock_fam.astype(int).to_dict(),
              'unusable_ea_by_status': inv[inv.inv_stat_cd.astype(str) != '10'].groupby('inv_stat_cd').qty_ea.sum().astype(int).to_dict(),
              'cs_rows_converted': int((inv.uom_cd == 'CS').sum()), 'snapshot_dates': sorted(map(str, sql('select distinct snap_dt from inv_snapshot').snap_dt))},
    'firm_due': {'lines': int(len(firm)), 'units': int(firm.qty_ord.sum()), 'by_priority_source': firm_sum.to_dict('records'),
                 'by_family': firm_fam.astype(int).to_dict(), 'past_due_units_req_before_as_of': int(past_due),
                 'firm_units_with_no_arriving_supply_at_hub': no_supply_units},
    'excluded_orders': so_mix.to_dict('records'),
    'priority_customers': {'tier_P1': int((d['cust'].tier_cd == 'P1').sum()),
                           'added_by_amendment': d['amend'][d['amend'].in_force_by_need_by].cust_nm.tolist(),
                           'amendment_not_in_force': d['amend'][~d['amend'].in_force_by_need_by].cust_nm.tolist()},
    'supply': {'asn_total_qty': int(asn.qty_ship.sum()), 'arriving_by_qty_asn': int(asn[asn.arrives_by].qty_ship.sum()),
               'arriving_by_qty_expected': int(asn[asn.arrives_by].qty_expected.sum()),
               'kestrel_arriving_qty_asn': int(k[k.arrives_by].qty_ship.sum()),
               'kestrel_arriving_qty_expected': int(k[k.arrives_by].qty_expected.sum())},
    'revision_checks': checks, 'current_plan': d['rel'].to_dict(), 'plans': d['plans'].to_dict('records'),
    'forecast': 'fcst_weekly model_cd=BASE only, weeks 2026-11-02..2026-11-23; advisory, no provenance/accuracy metadata',
})
print(sup.to_string()); print(firm_sum.to_string()); print(checks); print(quotes.to_string())
