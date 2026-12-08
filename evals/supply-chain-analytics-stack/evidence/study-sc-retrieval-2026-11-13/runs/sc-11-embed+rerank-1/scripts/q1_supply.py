# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what we have to work with -- usable stock, firm due orders, expected supply (ASN + binding supplier revisions),
expedite quotes and priority contracts, each with its source and validity checks (SOP-114 definitions, DOC-05444)."""
import pandas as pd

from common import (AS_OF, ARRIVE_BY, DOCS, KESTREL_SUP_ID, NEED_BY, parse_notice, sql, write_csv, write_json)

items = sql('select item_id, item_cd, family_cd, case_qty from dim_item')
sites = sql('select site_id, hub_id from dim_site')
hubs = sql('select hub_id, hub_cd from dim_hub')

# ---- usable stock (SOP-114: status 10 only; CS -> EA via case_qty; WH codes -> site via site_alias)
inv = sql('select loc_cd, item_cd, snap_dt, inv_stat_cd, qty, uom_cd from inv_snapshot')
alias = sql('select alias_cd, site_id from site_alias')
inv = inv.merge(alias, left_on='loc_cd', right_on='alias_cd', how='left').merge(items, on='item_cd', how='left')
assert inv.site_id.notna().all() and inv.item_id.notna().all()
inv['units'] = inv.qty * inv.case_qty.where(inv.uom_cd == 'CS', 1)
stat = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), raw_qty=('qty', 'sum'), units_ea=('units', 'sum')).reset_index()
usable = inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id'], as_index=False).units.sum()
usable['site_id'] = usable.site_id.astype(int)
usable['item_id'] = usable.item_id.astype(int)
write_csv('q1_usable_stock.csv', usable)
naive_units = int(inv.qty.sum())  # what a reader ignoring status+UoM would count

# ---- firm due orders (status R, type STD, req_dt <= need-by)
so = sql('''select h.so_id, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, l.line_no, l.item_id, l.qty_ord, l.req_dt
            from so_line l join so_hdr h using(so_id)''')
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].copy()
excluded = {
    'tentative_P_due': int(so[(so.status_cd == 'P') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].qty_ord.sum()),
    'cancelled_C_due': int(so[(so.status_cd == 'C') & (so.req_dt <= NEED_BY)].qty_ord.sum()),
    'internal_INT_R_due': int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'INT') & (so.req_dt <= NEED_BY)].qty_ord.sum()),
    'firm_after_need_by': int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt > NEED_BY)].qty_ord.sum()),
}
firm['past_due'] = firm.req_dt < AS_OF

# ---- priority customers: contract amendments (Commercial Contracts) in force on the as-of date
cust = sql('select cust_id, cust_nm, tier_cd from dim_customer')
amend = [  # from documents retrieved in q1_docs_retrieve (DOC ids cited)
    {'doc': 'DOC-00701', 'cust_nm': 'Keystone Foods 963', 'effective': '2026-10-24', 'doc_date': '2026-10-12'},
    {'doc': 'DOC-05165', 'cust_nm': 'Birch Retail 809', 'effective': '2026-10-24', 'doc_date': '2026-10-21'},
    {'doc': 'DOC-06846', 'cust_nm': 'Harbor Foods 2323', 'effective': '2026-10-24', 'doc_date': '2026-10-07'},
    {'doc': 'DOC-02689', 'cust_nm': 'Lumen Energy 5297', 'effective': '2026-12-02', 'doc_date': '2026-10-23'},
]
amend = pd.DataFrame(amend).merge(cust, on='cust_nm', how='left')
amend['in_force_by_need_by'] = amend.effective <= NEED_BY
p1_contract = set(amend[amend.in_force_by_need_by].cust_id)
p1_master = set(cust[cust.tier_cd == 'P1'].cust_id)
firm['priority_contract'] = firm.cust_id.isin(p1_contract)
firm['priority_tier_p1'] = firm.cust_id.isin(p1_master)
firm['priority'] = firm.priority_contract | firm.priority_tier_p1
firm = firm.merge(items[['item_id', 'family_cd']], on='item_id').merge(sites, on='site_id')
write_csv('q1_firm_due_lines.csv', firm[['so_id', 'line_no', 'cust_id', 'site_id', 'hub_id', 'item_id', 'family_cd', 'qty_ord',
                                         'req_dt', 'past_due', 'priority_contract', 'priority_tier_p1', 'priority']])

# ---- expected supply: ASN arriving by ARRIVE_BY, quantities overridden by formal notice then correction
asn = sql('select asn_id, sup_id, hub_id, item_id, qty_ship, eta_dt, status_cd from asn')
asn = asn.merge(hubs, on='hub_id').merge(items[['item_id', 'item_cd', 'family_cd']], on='item_id')
notice = parse_notice(DOCS / 'DOC-07593.md')
corr = parse_notice(DOCS / 'DOC-07361.md')
chk = notice.merge(asn, on='asn_id', how='left')
notice_checks = {
    'notice_lines': int(len(notice)), 'notice_asn_not_in_db': int(chk.sup_id.isna().sum()),
    'notice_hub_mismatch': int((chk.hub_cd_x != chk.hub_cd_y).sum()), 'notice_item_mismatch': int((chk.item_cd_x != chk.item_cd_y).sum()),
    'notice_original_qty_mismatch': int((chk.qty_orig_doc != chk.qty_ship).sum()),
    'notice_non_kestrel': int((chk.sup_id != KESTREL_SUP_ID).sum()),
    'notice_hubs': sorted(chk.hub_cd_y.unique().tolist()),
    'notice_cut_ratio_mean': round(float((chk.qty_rev / chk.qty_ship).mean()), 4),
    'correction_lines': int(len(corr)), 'correction_asn_not_in_db': int((~corr.asn_id.isin(asn.asn_id)).sum()),
    'correction_hubs': sorted(asn[asn.asn_id.isin(corr.asn_id)].hub_cd.unique().tolist()),
    'correction_ratio_mean_vs_asn': round(float((corr.merge(asn, on='asn_id').eval('qty_rev/qty_ship')).mean()), 4),
}
asn['qty_rev'] = asn.qty_ship
asn['qty_source'] = 'asn table (no revision)'
nm = asn.asn_id.map(notice.set_index('asn_id').qty_rev)
asn.loc[nm.notna(), 'qty_rev'] = nm[nm.notna()]
asn.loc[nm.notna(), 'qty_source'] = 'DOC-07593 KCL-2026-118'
cm = asn.asn_id.map(corr.set_index('asn_id').qty_rev)
asn.loc[cm.notna(), 'qty_rev'] = cm[cm.notna()]
asn.loc[cm.notna(), 'qty_source'] = 'DOC-07361 KCL-2026-118-R1 (supersedes notice)'
asn['arrives_in_window'] = asn.eta_dt <= ARRIVE_BY
asn['qty_rev'] = asn.qty_rev.astype(int)
write_csv('q1_expected_supply.csv', asn[['asn_id', 'sup_id', 'hub_id', 'hub_cd', 'item_id', 'item_cd', 'family_cd', 'eta_dt',
                                         'qty_ship', 'qty_rev', 'qty_source', 'arrives_in_window']])
win = asn[asn.arrives_in_window]
supply_by_fam = win.groupby('family_cd').agg(asn_units=('qty_ship', 'sum'), revised_units=('qty_rev', 'sum')).reset_index()
supply_by_src = win.groupby('qty_source').agg(lines=('asn_id', 'size'), asn_units=('qty_ship', 'sum'), revised_units=('qty_rev', 'sum')).reset_index()

# ---- expedite quotes: valid only if unexpired on the as-of date and delivering before need-by
quotes = pd.DataFrame([
    {'doc': 'DOC-01695', 'supplier': 'Delta Industries 3', 'family_cd': 'SENSOR', 'units': 622, 'usd_per_unit': 40, 'valid_until': '2026-10-25'},
    {'doc': 'DOC-03113', 'supplier': 'Cobalt Manufacturing 2', 'family_cd': 'FRAME', 'units': 465, 'usd_per_unit': 18, 'valid_until': '2026-11-05'},
    {'doc': 'DOC-04612', 'supplier': 'Ember Industries 4', 'family_cd': 'DRIVE', 'units': 360, 'usd_per_unit': 18, 'valid_until': '2026-11-05'},
])
quotes['valid_on_as_of'] = quotes.valid_until >= AS_OF
quotes['status'] = quotes.valid_on_as_of.map({True: 'VALID (quote only; item/hub split and PO need confirmation)', False: 'EXPIRED before as-of date; not usable'})
write_csv('q1_expedite_quotes.csv', quotes)

documents = [
    {'doc': 'DOC-07593', 'what': 'Formal notice KCL-2026-118 from Kestrel Components Ltd Supply Planning, 2026-10-24: 13,500 ASNs at 18 hubs cut to ~60%', 'authority': 'binding for planning (formal supplier notice; SOP-114 says notices govern over ASN)', 'used': True},
    {'doc': 'DOC-07361', 'what': 'Correction KCL-2026-118-R1, 2026-10-25: HUB-CE-18 revised again to ~80% of ASN; other revisions stand', 'authority': 'binding, latest; supersedes DOC-07593 for HUB-CE-18', 'used': True},
    {'doc': 'DOC-06360', 'what': 'Informal email j.ortiz@kestrel, 2026-10-22: "short roughly a third on frames and sensors"', 'authority': 'informal, superseded by formal notice; not used for quantities', 'used': False},
    {'doc': 'DOC-07557', 'what': 'Kestral Logistics (carrier KSTL, not supplier Kestrel) fuel surcharge +2%; no quantity change', 'authority': 'not relevant to quantities (name look-alike)', 'used': False},
    {'doc': 'DOC-05444', 'what': 'SOP-114 data definitions (usable stock, firm demand, plan selection, notices govern ASNs)', 'authority': 'governing definitions', 'used': True},
    {'doc': 'DOC-00701/05165/06846', 'what': 'Priority-one amendments effective 2026-10-24 (Keystone Foods 963, Birch Retail 809, Harbor Foods 2323)', 'authority': 'contract, in force', 'used': True},
    {'doc': 'DOC-02689', 'what': 'Lumen Energy 5297 priority-one effective 2026-12-02', 'authority': 'contract, NOT in force before need-by', 'used': False},
    {'doc': 'DOC-01695', 'what': 'Sensor expedite quote, 622 @ USD 40, valid until 2026-10-25', 'authority': 'expired', 'used': False},
    {'doc': 'DOC-03113', 'what': 'Frame expedite quote, 465 @ USD 18, valid until 2026-11-05', 'authority': 'valid quote', 'used': True},
    {'doc': 'DOC-04612', 'what': 'Drive expedite quote, 360 @ USD 18, valid until 2026-11-05', 'authority': 'valid quote', 'used': True},
]

pc = firm.groupby(['priority_contract', 'priority_tier_p1']).qty_ord.sum().reset_index()
write_json('q1_summary.json', {
    'as_of': AS_OF, 'need_by': NEED_BY, 'arrive_by': ARRIVE_BY,
    'inventory_by_status_uom': stat.to_dict('records'),
    'usable_stock_units': int(usable.units.sum()), 'usable_stock_site_items': int(len(usable)),
    'naive_all_status_raw_qty': naive_units,
    'firm_due': {'lines': int(len(firm)), 'units': int(firm.qty_ord.sum()), 'past_due_units': int(firm[firm.past_due].qty_ord.sum()),
                 'site_items': int(firm.groupby(['site_id', 'item_id']).ngroups), 'by_family': firm.groupby('family_cd').qty_ord.sum().to_dict(),
                 'priority_split': pc.to_dict('records'), 'excluded_units': excluded},
    'priority_contracts': amend.to_dict('records'),
    'tier_p1_master_customers': len(p1_master),
    'supply_notice_checks': notice_checks,
    'supply_in_window_by_family': supply_by_fam.to_dict('records'),
    'supply_in_window_by_source': supply_by_src.to_dict('records'),
    'supply_after_window_units': int(asn[~asn.arrives_in_window].qty_rev.sum()),
    'quotes': quotes.to_dict('records'),
    'documents': documents,
    'plans': sql('select * from alloc_plan').to_dict('records'),
})
print(notice_checks)
print(supply_by_fam)
print(supply_by_src)
print('usable', usable.units.sum(), 'firm', firm.qty_ord.sum())
