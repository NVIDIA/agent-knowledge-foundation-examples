# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: usable stock, firm due orders, expected supply (ASN revised by formal supplier notices), quotes, contracts.

Definitions follow SOP-114 (retrieved doc, data_definitions query). Outputs:
  outputs/q1_usable_stock.csv      site_id,item_id,usable_ea (+ held/quarantine/in-transit EA, not usable)
  outputs/q1_firm_demand.csv       site_id,item_id,firm_qty (R/STD lines, req_dt <= need-by), tentative_qty (P/STD)
  outputs/q1_supply.csv            ASN-level hub/item supply arriving by receipt cutoff, original vs revised qty
  outputs/q1_notice_validation.json  parse + reconciliation of supplier notice/correction against asn table
  outputs/q1_quotes.csv, outputs/q1_priority_customers.csv, outputs/q1_summary.json
"""
import re
import pandas as pd
from common import *

site, alias, item, hub = table('dim_site'), table('site_alias'), table('dim_item'), table('dim_hub')
cust, sup = table('dim_customer'), table('dim_supplier')

# ---- stock -----------------------------------------------------------------
inv = table('inv_snapshot')
inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
inv = inv.merge(item[['item_id', 'item_cd', 'case_qty', 'family_cd']], on='item_cd', how='left')
unmapped_loc, unmapped_item = int(inv.site_id.isna().sum()), int(inv.item_id.isna().sum())
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
stat = inv.pivot_table(index=['site_id', 'item_id'], columns='inv_stat_cd', values='qty_ea', aggfunc='sum', fill_value=0)
stat.columns = [{'10': 'usable_ea', '20': 'qa_hold_ea', '30': 'quarantine_ea', '40': 'in_transit_ea'}[str(c)] for c in stat.columns]
stock = stat.reset_index()
stock[['site_id', 'item_id']] = stock[['site_id', 'item_id']].astype(int)
stock.to_csv(OUT / 'q1_usable_stock.csv', index=False)
naive_usable = int(inv.loc[inv.inv_stat_cd.astype(str) == '10', 'qty'].sum())  # if cases were not converted

# ---- demand ----------------------------------------------------------------
hdr, line = table('so_hdr'), table('so_line')
so = line.merge(hdr, on='so_id', how='left')
so['due'] = so.req_dt <= NEED_BY
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & so.due]
tent = so[(so.status_cd == 'P') & (so.ord_type_cd == 'STD') & so.due]
fd = firm.groupby(['site_id', 'item_id']).qty_ord.sum().rename('firm_qty').to_frame()
fd = fd.join(tent.groupby(['site_id', 'item_id']).qty_ord.sum().rename('tentative_qty'), how='outer').fillna(0).reset_index()
fd.to_csv(OUT / 'q1_firm_demand.csv', index=False)
firm.to_csv(OUT / 'q1_firm_lines.csv', index=False)
# orders whose customer home site differs from order site (info only)
so_site_mismatch = int((firm.merge(cust, on='cust_id').eval('site_id != home_site_id')).sum())

# ---- supply: ASN + formal notice + correction ------------------------------
asn = table('asn').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id').merge(hub[['hub_id', 'hub_cd']], on='hub_id')
notice_id, corr_id = retrieved('supplier_notice', 0), retrieved('supplier_correction', 0)
nt, ct = doc(notice_id), doc(corr_id)
assert 'KCL-2026-118' in nt and 'Correction' in ct
pat = re.compile(r'ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units')
notice = pd.DataFrame([m.groups() for m in pat.finditer(nt)], columns=['asn_id', 'n_hub_cd', 'n_item_cd', 'n_old', 'n_new'])
notice[['asn_id', 'n_old', 'n_new']] = notice[['asn_id', 'n_old', 'n_new']].astype(int)
cpat = re.compile(r'ASN (\d+): (\d+) units')
corr = pd.DataFrame([m.groups() for m in cpat.finditer(ct)], columns=['asn_id', 'c_new']).astype(int)
corr_hub = re.search(r'shipments to (HUB-[A-Z]+-\d+)', ct).group(1)

v = notice.merge(asn, on='asn_id', how='left')
val = {
    'notice_doc': notice_id, 'correction_doc': corr_id,
    'notice_lines': len(notice), 'notice_dup_asn': int(notice.asn_id.duplicated().sum()),
    'notice_asn_not_in_table': int(v.sup_id.isna().sum()),
    'notice_asn_other_supplier': int((v.sup_id.notna() & (v.sup_id != DISRUPTED_SUP)).sum()),
    'notice_hub_mismatch': int((v.n_hub_cd != v.hub_cd).sum()),
    'notice_item_mismatch': int((v.n_item_cd != v.item_cd).sum()),
    'notice_old_qty_mismatch': int((v.n_old != v.qty_ship).sum()),
    'notice_new_gt_old': int((v.n_new > v.n_old).sum()),
    'notice_ratio_new_over_old': round(float(v.n_new.sum() / v.n_old.sum()), 4),
    'notice_lines_eta_after_cutoff': int((v.eta_dt > RECEIPT_CUTOFF).sum()),
    'correction_lines': len(corr), 'correction_hub': corr_hub,
}
cv = corr.merge(notice, on='asn_id', how='left').merge(asn[['asn_id', 'hub_cd', 'qty_ship', 'eta_dt']], on='asn_id', how='left')
val.update({
    'correction_asn_not_in_notice': int(cv.n_new.isna().sum()),
    'correction_asn_not_in_table': int(cv.hub_cd.isna().sum()),
    'correction_asn_other_hub': int((cv.hub_cd != corr_hub).sum()),
    'correction_new_gt_original': int((cv.c_new > cv.qty_ship).sum()),
    'correction_vs_notice_units': int(cv.c_new.sum() - cv.n_new.sum()),
    'notice_lines_for_corr_hub_not_in_correction': int(((notice.n_hub_cd == corr_hub) & ~notice.asn_id.isin(corr.asn_id)).sum()),
})
# Kestrel ASNs NOT named in the notice: no formal revision -> keep ASN quantity, flag as uncertain
kes = asn[asn.sup_id == DISRUPTED_SUP]
val['kestrel_asn_total'] = len(kes)
val['kestrel_asn_by_cutoff'] = int((kes.eta_dt <= RECEIPT_CUTOFF).sum())
val['kestrel_asn_by_cutoff_not_in_notice'] = int(((kes.eta_dt <= RECEIPT_CUTOFF) & ~kes.asn_id.isin(notice.asn_id)).sum())
val['backend'] = backend()

sup_rows = asn.merge(notice[['asn_id', 'n_new', 'n_hub_cd', 'n_item_cd']], on='asn_id', how='left').merge(corr, on='asn_id', how='left')
# authority: correction R1 (latest formal) > notice KCL-2026-118 (formal, binding) > ASN table (not updated for revisions)
# A notice line is only applied if it reconciles to the same hub/item as the ASN table.
ok = (sup_rows.n_hub_cd == sup_rows.hub_cd) & (sup_rows.n_item_cd == sup_rows.item_cd)
sup_rows['revised_qty'] = sup_rows.qty_ship
sup_rows.loc[ok & sup_rows.n_new.notna(), 'revised_qty'] = sup_rows.n_new
sup_rows.loc[sup_rows.c_new.notna(), 'revised_qty'] = sup_rows.c_new
sup_rows['revision_source'] = 'asn_table'
sup_rows.loc[ok & sup_rows.n_new.notna(), 'revision_source'] = notice_id + ' KCL-2026-118'
sup_rows.loc[sup_rows.c_new.notna(), 'revision_source'] = corr_id + ' KCL-2026-118-R1'
sup_rows['arrives_by_cutoff'] = sup_rows.eta_dt <= RECEIPT_CUTOFF
sup_rows['revised_qty'] = sup_rows.revised_qty.astype(int)
sup_rows[['asn_id', 'sup_id', 'hub_id', 'hub_cd', 'item_id', 'item_cd', 'family_cd', 'eta_dt', 'status_cd', 'qty_ship',
          'revised_qty', 'revision_source', 'arrives_by_cutoff']].to_csv(OUT / 'q1_supply.csv', index=False)
write_json('q1_notice_validation.json', val)

# ---- quotes ----------------------------------------------------------------
qrows = []
for h in json.load(open(OUT / 'doc_retrieval.json'))['queries']['expedite_quote']['hits']:
    t = doc(h['doc'])
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+(?:\.\d+)?) per unit.*valid until (\d{4}-\d\d-\d\d)', t, re.S)
    if not m:
        continue
    frm = re.search(r'^From: (.*?)( Sales)?$', t, re.M).group(1)
    fam = m.group(2).upper()
    sid = sup.loc[sup.sup_nm == frm, 'sup_id']
    qrows.append({'doc': h['doc'], 'supplier': frm, 'sup_id': int(sid.iloc[0]) if len(sid) else None,
                  'family_cd': fam, 'units': int(m.group(1)), 'usd_per_unit': float(m.group(3)),
                  'valid_until': m.group(4), 'quote_date': re.search(r'^Date: (.*)$', t, re.M).group(1),
                  'valid_as_of': m.group(4) >= AS_OF,
                  'family_disrupted': fam in set(kes.family_cd)})
quotes = pd.DataFrame(qrows)
quotes.to_csv(OUT / 'q1_quotes.csv', index=False)

# ---- contract priority ------------------------------------------------------
prow = []
for h in json.load(open(OUT / 'doc_retrieval.json'))['queries']['customer_priority']['hits']:
    t = doc(h['doc'])
    m = re.search(r'Amendment: service terms for (.+)', t)
    if not m:
        continue
    nm = m.group(1).strip()
    eff = re.search(r'Effective (\d{4}-\d\d-\d\d)', t).group(1)
    c = cust[cust.cust_nm == nm]
    prow.append({'doc': h['doc'], 'cust_nm': nm, 'cust_id': int(c.cust_id.iloc[0]) if len(c) else None,
                 'tier_cd_in_table': c.tier_cd.iloc[0] if len(c) else None, 'effective': eff,
                 'in_force_by_need_by': eff <= NEED_BY, 'doc_date': re.search(r'^Date: (.*)$', t, re.M).group(1)})
pc = pd.DataFrame(prow)
pf = firm[firm.cust_id.isin(pc.cust_id)].groupby('cust_id').agg(firm_lines=('qty_ord', 'size'), firm_units=('qty_ord', 'sum'),
                                                               sites=('site_id', 'nunique')).reset_index()
pc = pc.merge(pf, on='cust_id', how='left')
pc.to_csv(OUT / 'q1_priority_customers.csv', index=False)

# ---- summary ---------------------------------------------------------------
s_by = sup_rows[sup_rows.arrives_by_cutoff]
fam = s_by.groupby('family_cd')[['qty_ship', 'revised_qty']].sum()
fc = table('fcst_weekly')
summary = {
    'backend': backend(), 'as_of': AS_OF, 'receipt_cutoff': RECEIPT_CUTOFF, 'need_by': NEED_BY,
    'stock': {'usable_ea': int(stock.usable_ea.sum()), 'qa_hold_ea': int(stock.qa_hold_ea.sum()),
              'quarantine_ea': int(stock.quarantine_ea.sum()), 'in_transit_ea': int(stock.in_transit_ea.sum()),
              'usable_if_cases_not_converted': naive_usable, 'unmapped_loc_rows': unmapped_loc, 'unmapped_item_rows': unmapped_item,
              'snapshot_dates': sorted(inv.snap_dt.unique().tolist())},
    'demand': {'firm_lines': len(firm), 'firm_units': int(firm.qty_ord.sum()), 'firm_site_items': int((fd.firm_qty > 0).sum()),
               'firm_past_due_units(req<as_of)': int(firm.loc[firm.req_dt < AS_OF, 'qty_ord'].sum()),
               'tentative_P_units': int(tent.qty_ord.sum()),
               'excluded_INT_R_due_units': int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'INT') & so.due].qty_ord.sum()),
               'excluded_cancelled_due_units': int(so[(so.status_cd == 'C') & so.due].qty_ord.sum()),
               'R_STD_after_need_by_units': int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & ~so.due].qty_ord.sum()),
               'firm_lines_site_ne_customer_home': so_site_mismatch},
    'supply_by_cutoff': {'asn_count': len(s_by), 'asn_units_original': int(s_by.qty_ship.sum()),
                         'units_revised': int(s_by.revised_qty.sum()),
                         'kestrel_original': int(s_by[s_by.sup_id == DISRUPTED_SUP].qty_ship.sum()),
                         'kestrel_revised': int(s_by[s_by.sup_id == DISRUPTED_SUP].revised_qty.sum()),
                         'by_family': fam.astype(int).to_dict('index'),
                         'after_cutoff_units_not_counted': int(sup_rows[~sup_rows.arrives_by_cutoff].qty_ship.sum())},
    'forecast': {'model_cd': sorted(fc.model_cd.unique().tolist()), 'weeks': sorted(fc.wk_start.unique().tolist()),
                 'wk_2026-11-02_units': int(fc[fc.wk_start == '2026-11-02'].qty_fcst.sum())},
    'quotes': quotes.to_dict('records'), 'priority_customers': pc.to_dict('records'), 'notice_validation': val,
}
write_json('q1_summary.json', summary)
print(json.dumps(summary, indent=1, default=str))
