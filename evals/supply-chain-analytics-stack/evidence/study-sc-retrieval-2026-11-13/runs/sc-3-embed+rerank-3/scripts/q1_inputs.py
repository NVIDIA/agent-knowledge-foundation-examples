# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: build the decision inputs (usable stock, firm due orders, expected supply after supplier revisions).

Definitions follow SOP-114 (DOC-00762). Supplier revisions follow KCL-2026-118 (DOC-02102) and its
correction KCL-2026-118-R1 (DOC-02619), which govern over the un-updated ASN table.
"""
import re
import numpy as np
import pandas as pd
from common import DATA, OUT, AS_OF, NEED_BY, ARRIVE_BY, q, dump, backend

DOCS = DATA / 'docs'
item = q('select item_id,item_cd,family_cd,case_qty from dim_item')
site = q('select s.site_id,s.site_cd,s.hub_id,h.hub_cd from dim_site s join dim_hub h using(hub_id)')
alias = q('select alias_cd,site_id from site_alias')
cust = q('select cust_id,cust_nm,tier_cd,home_site_id from dim_customer')

# ---------- stock (SOP-114: status 10 only usable; CS -> EA via case_qty; WH codes -> site via alias)
inv = q('select loc_cd,item_cd,snap_dt,inv_stat_cd,qty,uom_cd from inv_snapshot')
inv = inv.merge(alias, left_on='loc_cd', right_on='alias_cd', how='left').merge(item, on='item_cd', how='left')
assert inv.site_id.notna().all() and inv.item_id.notna().all()
inv['qty_ea'] = np.where(inv.uom_cd == 'CS', inv.qty * inv.case_qty, inv.qty)
assert set(inv.uom_cd) <= {'CS', 'EA'}
stat_name = {10: 'usable', 20: 'qa_hold', 30: 'quarantine', 40: 'in_transit'}
inv['stat'] = inv.inv_stat_cd.astype(int).map(stat_name)
stock_all = inv.pivot_table(index=['site_id', 'item_id'], columns='stat', values='qty_ea', aggfunc='sum', fill_value=0).reset_index()
stock_all.columns.name = None
stock_all.to_parquet(OUT / 'q1_stock_by_status.parquet')
naive_usable_no_case_conv = int(inv.loc[inv.inv_stat_cd.astype(int) == 10, 'qty'].sum())

# ---------- firm demand (SOP-114: header R, type STD, req_dt <= need-by)
so = q('select h.so_id,h.cust_id,h.site_id,h.ord_dt,h.status_cd,h.ord_type_cd,l.line_no,l.item_id,l.qty_ord,l.req_dt '
       'from so_hdr h join so_line l using(so_id)')
so['due'] = so.req_dt <= NEED_BY
so['firm'] = (so.status_cd == 'R') & (so.ord_type_cd == 'STD') & so.due

# priority-one customers: dim_customer tier P1 plus contract amendments effective on/before the as-of date
amend = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    if t.startswith('# Amendment: service terms'):
        m = re.search(r'Effective (\d{4}-\d\d-\d\d), (.+?) (?:is designated|becomes) a priority-one', t)
        d = re.search(r'Date: (\S+)', t).group(1)
        amend.append({'doc': f.stem, 'doc_date': d, 'effective': m.group(1), 'cust_nm': m.group(2)})
amend = pd.DataFrame(amend).merge(cust[['cust_id', 'cust_nm', 'tier_cd']], on='cust_nm', how='left')
amend['in_force_at_as_of'] = amend.effective <= AS_OF
p1 = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(amend.loc[amend.in_force_at_as_of, 'cust_id'])
so = so.merge(cust[['cust_id', 'tier_cd']], on='cust_id', how='left')
so['p1'] = so.cust_id.isin(p1)
so.to_parquet(OUT / 'q1_order_lines.parquet')
firm = so[so.firm]
dem = firm.groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum')).join(
    firm[firm.p1].groupby(['site_id', 'item_id']).agg(firm_due_p1=('qty_ord', 'sum'))).fillna(0).astype(int).reset_index()
dem.to_parquet(OUT / 'q1_firm_demand.parquet')

# ---------- supply: ASN + supplier revisions
asn = q('select asn_id,sup_id,hub_id,item_id,qty_ship,eta_dt,status_cd from asn').merge(
    site[['hub_id', 'hub_cd']].drop_duplicates(), on='hub_id').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id')
notice = (DOCS / 'DOC-02102.md').read_text()
rev = pd.DataFrame([dict(asn_id=int(a), n_hub=h, n_item=i, n_old=int(o), qty_notice=int(n)) for a, h, i, o, n in
                    re.findall(r'ASN (\d+) \((\S+), item (\S+)\): (\d+) -> (\d+) units', notice)])
corr = (DOCS / 'DOC-02619.md').read_text()
r1 = pd.DataFrame([dict(asn_id=int(a), qty_r1=int(n)) for a, n in re.findall(r'ASN (\d+): (\d+) units', corr)])
chk = rev.merge(asn, on='asn_id', how='left')
checks = {
    'notice_lines': len(rev), 'notice_duplicate_asn': int(rev.asn_id.duplicated().sum()),
    'notice_asn_not_in_table': int(chk.qty_ship.isna().sum()),
    'notice_hub_item_mismatch': int(((chk.n_hub != chk.hub_cd) | (chk.n_item != chk.item_cd)).sum()),
    'notice_old_qty_mismatch': int((chk.n_old != chk.qty_ship).sum()),
    'notice_non_kestrel_asn': int((chk.sup_id != 1).sum()),
    'r1_lines': len(r1), 'r1_not_in_notice': int((~r1.asn_id.isin(rev.asn_id)).sum()),
    'r1_hubs': sorted(set(chk[chk.asn_id.isin(r1.asn_id)].hub_cd)),
    'r1_ce18_notice_lines_not_in_r1': int((chk.hub_cd.eq('HUB-CE-18') & ~chk.asn_id.isin(r1.asn_id)).sum()),
}
asn = asn.merge(rev[['asn_id', 'qty_notice']], on='asn_id', how='left').merge(r1, on='asn_id', how='left')
asn['qty_expected'] = asn.qty_r1.fillna(asn.qty_notice).fillna(asn.qty_ship).astype(int)
asn['revision_src'] = np.select([asn.qty_r1.notna(), asn.qty_notice.notna()], ['KCL-2026-118-R1 (DOC-02619)', 'KCL-2026-118 (DOC-02102)'], 'ASN table (no revision)')
asn['arrives'] = asn.eta_dt <= ARRIVE_BY
r1chk = asn[asn.qty_r1.notna()]
checks['r1_between_notice_and_original'] = int(((r1chk.qty_r1 >= r1chk.qty_notice) & (r1chk.qty_r1 <= r1chk.qty_ship)).sum())
kes = asn[(asn.sup_id == 1)]
checks['kestrel_asn_total'] = len(kes); checks['kestrel_asn_revised'] = int(kes.qty_notice.notna().sum())
checks['kestrel_arriving_unrevised'] = int((kes.arrives & kes.qty_notice.isna()).sum())
checks['notice_hubs'] = sorted(set(chk.hub_cd)); checks['notice_n_hubs'] = len(set(chk.hub_cd))
asn.to_parquet(OUT / 'q1_supply_asn.parquet')

# ---------- quotes
quotes = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    if t.startswith('# Expedite quotation'):
        m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\S+)\.', t)
        quotes.append({'doc': f.stem, 'from': re.search(r'From: (.+)', t).group(1), 'date': re.search(r'Date: (\S+)', t).group(1),
                       'units': int(m.group(1)), 'family': m.group(2).upper(), 'usd_per_unit': int(m.group(3)),
                       'valid_until': m.group(4), 'valid_at_as_of': m.group(4) >= AS_OF})

# ---------- summary
arr = asn[asn.arrives]
fam_sup = arr.groupby(['family_cd', 'sup_id']).agg(asn_lines=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), expected_qty=('qty_expected', 'sum')).reset_index()
summary = {
    'backend': backend(), 'as_of': AS_OF, 'need_by': NEED_BY, 'arrive_by': ARRIVE_BY,
    'stock_units_ea': {k: int(stock_all[k].sum()) for k in stat_name.values()},
    'usable_if_cases_not_converted (wrong, shown for contrast)': naive_usable_no_case_conv,
    'stock_site_items_with_usable': int((stock_all.usable > 0).sum()),
    'orders': {
        'firm_due_lines': int(so.firm.sum()), 'firm_due_units': int(firm.qty_ord.sum()),
        'firm_due_units_p1': int(firm[firm.p1].qty_ord.sum()), 'firm_due_site_items': len(dem),
        'firm_past_due_units(req_dt<as_of)': int(firm[firm.req_dt < AS_OF].qty_ord.sum()),
        'excluded_tentative_P_due_units': int(so[(so.status_cd == 'P') & (so.ord_type_cd == 'STD') & so.due].qty_ord.sum()),
        'excluded_INT_transfer_due_units': int(so[(so.ord_type_cd == 'INT') & so.due & (so.status_cd != 'C')].qty_ord.sum()),
        'excluded_cancelled_C_units': int(so[so.status_cd == 'C'].qty_ord.sum()),
        'R_STD_after_need_by_units': int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & ~so.due].qty_ord.sum()),
    },
    'p1_customers': {'dim_customer_P1': int((cust.tier_cd == 'P1').sum()), 'amendments': amend.to_dict('records'),
                     'p1_total_in_force': len(p1)},
    'supply': {
        'asn_lines_arriving': int(arr.shape[0]), 'asn_units_arriving_as_recorded': int(arr.qty_ship.sum()),
        'units_arriving_after_revisions': int(arr.qty_expected.sum()),
        'cut_units': int((arr.qty_ship - arr.qty_expected).sum()),
        'asn_units_after_arrive_by(not counted)': int(asn[~asn.arrives].qty_expected.sum()),
        'by_family_supplier_arriving': fam_sup.to_dict('records'),
    },
    'revision_checks': checks, 'quotes': quotes,
}
dump('q1_summary.json', summary)
print({k: v for k, v in summary.items() if k in ('stock_units_ea', 'orders', 'supply')})
print(checks); print(quotes); print(amend)
