# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: build the governed inputs (usable stock, firm due orders, arriving supply with supplier revisions).
Rules from SOP-114 (DOC-07120); supplier quantities from KCL-2026-118 (DOC-05691) and KCL-2026-118-R1 (DOC-01483)."""
import re
import pandas as pd
from common import DATA, sql, write_json, write_csv, NEED_BY, RECEIPT_CUTOFF, AS_OF

items = sql('select item_id,item_cd,family_cd,case_qty from dim_item')
sites = sql('select s.site_id,s.hub_id,h.hub_cd from dim_site s join dim_hub h using(hub_id)')
hubs = sql('select hub_id,hub_cd from dim_hub')

# --- Stock (SOP-114: status 10 only; CS -> EA via case_qty; WH- loc -> site via site_alias)
inv = sql('select * from inv_snapshot')
inv = inv.merge(sql('select alias_cd loc_cd, site_id from site_alias'), on='loc_cd', how='left') \
         .merge(items[['item_id', 'item_cd', 'case_qty']], on='item_cd', how='left')
assert inv.site_id.notna().all() and inv.item_id.notna().all()
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
inv_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), raw_qty=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum() \
           .rename(columns={'qty_ea': 'usable_stock'})
write_csv('q1_usable_stock.csv', stock)

# --- Firm due orders (R + STD + req_dt <= need-by); priority customers
so = sql('select h.so_id,h.cust_id,h.site_id,h.status_cd,h.ord_type_cd,l.line_no,l.item_id,l.qty_ord,l.req_dt,c.cust_nm,c.tier_cd '
         'from so_hdr h join so_line l using(so_id) join dim_customer c using(cust_id)')
order_mix = so.assign(due=so.req_dt <= NEED_BY).groupby(['status_cd', 'ord_type_cd', 'due']).qty_ord.agg(['size', 'sum']).reset_index()
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].copy()
AMEND = {  # Commercial Contracts amendments; effective date decides
    'Keystone Labs 3910': ('DOC-07345', '2026-10-24'), 'Cobalt Retail 2672': ('DOC-03824', '2026-10-24'),
    'Apex Retail 3254': ('DOC-03383', '2026-10-24'), 'Harbor Retail 3322': ('DOC-06057', '2026-12-02')}
eff = {k: v for k, v in AMEND.items() if v[1] <= NEED_BY}
firm['priority'] = (firm.tier_cd == 'P1') | firm.cust_nm.isin(eff)
firm['priority_basis'] = firm.apply(lambda r: f'contract {eff[r.cust_nm][0]}' if r.cust_nm in eff else ('tier P1' if r.tier_cd == 'P1' else ''), axis=1)
firm['past_due'] = firm.req_dt < AS_OF
write_csv('q1_firm_order_lines.csv', firm)
due = firm.groupby(['site_id', 'item_id'], as_index=False).agg(firm_due=('qty_ord', 'sum'))
due = due.merge(firm[firm.priority].groupby(['site_id', 'item_id'], as_index=False).qty_ord.sum().rename(columns={'qty_ord': 'priority_due'}),
                on=['site_id', 'item_id'], how='left').fillna({'priority_due': 0})
write_csv('q1_firm_due.csv', due)
amend_check = firm[firm.cust_nm.isin(AMEND)].groupby(['cust_nm', 'tier_cd', 'priority']).qty_ord.agg(['size', 'sum']).reset_index()
harbor_open = so[so.cust_nm == 'Harbor Retail 3322'].groupby(['status_cd', 'ord_type_cd']).qty_ord.sum().to_dict()

# --- Supply: ASN with formal-notice revisions (ASNs are not updated for revisions, SOP-114)
asn = sql('select * from asn').merge(hubs, on='hub_id').merge(items[['item_id', 'item_cd', 'family_cd']], on='item_id')
notice = pd.DataFrame(re.findall(r'- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units',
                                 (DATA / 'docs/DOC-05691.md').read_text()), columns=['asn_id', 'n_hub', 'n_item', 'n_old', 'n_new']).astype({'asn_id': int, 'n_old': int, 'n_new': int})
corr = pd.DataFrame(re.findall(r'- ASN (\d+): (\d+) units', (DATA / 'docs/DOC-01483.md').read_text()), columns=['asn_id', 'r1_qty']).astype(int)
asn = asn.merge(notice, on='asn_id', how='left').merge(corr, on='asn_id', how='left')
chk = asn[asn.n_new.notna()]
checks = {'notice_lines': len(notice), 'notice_matched_asn': int(len(chk)), 'notice_hub_item_old_qty_match': bool(((chk.n_hub == chk.hub_cd) & (chk.n_item == chk.item_cd) & (chk.n_old == chk.qty_ship)).all()),
          'notice_supplier_ids': chk.sup_id.unique().tolist(), 'r1_lines': len(corr), 'r1_all_in_notice': bool(corr.asn_id.isin(notice.asn_id).all()),
          'r1_hubs': sorted(asn[asn.r1_qty.notna()].hub_cd.unique().tolist()), 'notice_hubs': sorted(chk.hub_cd.unique().tolist())}
asn['qty_planning'] = asn.r1_qty.fillna(asn.n_new).fillna(asn.qty_ship)
asn['qty_source'] = 'ASN table (no revision)'
asn.loc[asn.n_new.notna(), 'qty_source'] = 'KCL-2026-118 (DOC-05691)'
asn.loc[asn.r1_qty.notna(), 'qty_source'] = 'KCL-2026-118-R1 (DOC-01483)'
asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
asn['kestrel_unconfirmed'] = (asn.sup_id == 1) & asn.n_new.isna()
write_csv('q1_supply_asn.csv', asn[['asn_id', 'sup_id', 'hub_id', 'hub_cd', 'item_id', 'item_cd', 'family_cd', 'eta_dt', 'qty_ship', 'n_new', 'r1_qty', 'qty_planning', 'qty_source', 'arrives_by_cutoff', 'kestrel_unconfirmed']])
arr = asn[asn.arrives_by_cutoff]
sup_sum = arr.groupby(['sup_id', 'qty_source']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), planning_qty=('qty_planning', 'sum')).reset_index()
fam_sum = arr.groupby('family_cd').agg(asn_qty=('qty_ship', 'sum'), planning_qty=('qty_planning', 'sum')).reset_index()

# Forecast (advisory) for the need-by week
fc = sql("select sum(qty_fcst) q, count(*) n, min(wk_start) a, max(wk_start) b from fcst_weekly").iloc[0].to_dict()
plans = sql('select * from alloc_plan').to_dict('records')

summary = {
    'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'usable_stock_ea': int(stock.usable_stock.sum()), 'usable_stock_site_items': len(stock),
    'inventory_by_status_uom': inv_status.to_dict('records'),
    'naive_status10_sum_ignoring_uom': int(inv[inv.inv_stat_cd.astype(str) == '10'].qty.sum()),
    'order_mix': order_mix.to_dict('records'),
    'firm_due_units': int(firm.qty_ord.sum()), 'firm_due_lines': len(firm), 'firm_due_site_items': len(due),
    'firm_past_due_units': int(firm[firm.past_due].qty_ord.sum()),
    'priority_due_units': int(firm[firm.priority].qty_ord.sum()), 'priority_by_basis': firm[firm.priority].groupby('priority_basis').qty_ord.sum().to_dict(),
    'amended_customers_firm': amend_check.to_dict('records'), 'harbor_3322_all_orders_by_status': {f'{k[0]}/{k[1]}': int(v) for k, v in harbor_open.items()},
    'arriving_supply_by_supplier_source': sup_sum.to_dict('records'), 'arriving_supply_by_family': fam_sum.to_dict('records'),
    'arriving_planning_units': int(arr.qty_planning.sum()), 'arriving_asn_units': int(arr.qty_ship.sum()),
    'kestrel_unconfirmed_hubs': sorted(asn[asn.kestrel_unconfirmed].hub_cd.unique().tolist()),
    'kestrel_unconfirmed_arriving_units': int(arr[arr.kestrel_unconfirmed].qty_planning.sum()),
    'notice_checks': checks, 'forecast_table': fc, 'alloc_plans': plans,
}
write_json('q1_inputs_summary.json', summary)
import json; print(json.dumps(summary, indent=1, default=str)[:6000])
