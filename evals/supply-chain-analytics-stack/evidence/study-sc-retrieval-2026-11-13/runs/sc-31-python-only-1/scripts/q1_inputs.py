# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Stock, firm due orders, expected supply, supplier updates, quotes, contracts."""
import re
import pandas as pd
from common import sql, write_csv, write_json, DOCS, AS_OF, NEED_BY, RECEIPT_CUTOFF, doc_header

# ---------------- document register ----------------
rows = []
for p in sorted(DOCS.glob('*.md')):
    title, frm, dt, lines = doc_header(p)
    body = ' '.join(l for l in lines[5:] if l.strip())
    rows.append({'doc': p.name, 'title': title, 'from': frm, 'date': dt,
                 'routine': body.startswith('Routine '), 'n_lines': len(lines)})
reg = pd.DataFrame(rows)
rel = reg[~reg['routine']].copy()

def classify(r):
    t, f = r['title'], r['from'] or ''
    if t.startswith('Formal notice'): return 'supplier_formal_notice', 'binding for planning (supplier planning dept, formal)'
    if t.startswith('Correction'): return 'supplier_formal_correction', 'supersedes formal notice for listed ASNs (later date, same issuer)'
    if t.startswith('Re:'): return 'informal_email', 'informal, non-binding; superseded by formal notice'
    if t.startswith('SOP'): return 'sop_definitions', 'governing data definitions (Planning Excellence SOP)'
    if t.startswith('Amendment'): return 'contract_amendment', 'contractual (Commercial Contracts)'
    if t.startswith('Expedite quotation'): return 'expedite_quote', 'commercial offer; valid only within stated validity'
    if 'surcharge' in t.lower(): return 'carrier_notice', 'carrier (Kestral Logistics, not the supplier Kestrel); no quantity impact'
    return 'other', ''
rel[['doc_class', 'authority']] = rel.apply(lambda r: pd.Series(classify(r)), axis=1)

# ---------------- supplier notices ----------------
def parse_asn_lines(path):
    out = []
    for l in path.read_text().splitlines():
        m = re.match(r'- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units', l)
        if m:
            out.append((int(m[1]), m[2], m[3], int(m[4]), int(m[5])))
            continue
        m = re.match(r'- ASN (\d+): (\d+) units', l)
        if m:
            out.append((int(m[1]), None, None, None, int(m[2])))
    return out

notice_doc = rel.loc[rel.doc_class == 'supplier_formal_notice', 'doc'].iloc[0]
corr_doc = rel.loc[rel.doc_class == 'supplier_formal_correction', 'doc'].iloc[0]
notice = pd.DataFrame(parse_asn_lines(DOCS / notice_doc), columns=['asn_id', 'hub_cd', 'item_cd', 'notice_old_qty', 'notice_qty'])
corr = pd.DataFrame(parse_asn_lines(DOCS / corr_doc), columns=['asn_id', 'h', 'i', 'o', 'r1_qty'])[['asn_id', 'r1_qty']]

asn = sql('select a.*, h.hub_cd, i.item_cd, i.family_cd from asn a join dim_hub h using(hub_id) join dim_item i using(item_id)')
asn = asn.merge(notice, on='asn_id', how='left', suffixes=('', '_n')).merge(corr, on='asn_id', how='left')
chk = asn[asn.notice_qty.notna()]
notice_checks = {
    'notice_lines': len(notice), 'correction_lines': len(corr),
    'notice_asn_not_in_table': int((~notice.asn_id.isin(asn.asn_id)).sum()),
    'correction_asn_not_in_notice': int((~corr.asn_id.isin(notice.asn_id)).sum()),
    'notice_old_qty_mismatch_vs_asn_table': int((chk.notice_old_qty != chk.qty_ship).sum()),
    'notice_hub_item_mismatch': int(((chk.hub_cd_n != chk.hub_cd) | (chk.item_cd_n != chk.item_cd)).sum()),
    'notice_asns_not_kestrel': int((chk.sup_id != 1).sum()),
    'kestrel_asns_total': int((asn.sup_id == 1).sum()),
    'kestrel_asns_not_in_notice': int(((asn.sup_id == 1) & asn.notice_qty.isna()).sum()),
    'correction_hubs': sorted(asn.loc[asn.r1_qty.notna(), 'hub_cd'].unique().tolist()),
}
asn['revised_qty'] = asn['r1_qty'].fillna(asn['notice_qty']).fillna(asn['qty_ship'])
asn['qty_source'] = 'asn_table'
asn.loc[asn.notice_qty.notna(), 'qty_source'] = notice_doc + ' (KCL-2026-118)'
asn.loc[asn.r1_qty.notna(), 'qty_source'] = corr_doc + ' (KCL-2026-118-R1)'
asn['arrives_by_cutoff'] = asn['eta_dt'] <= RECEIPT_CUTOFF
supply = asn[['asn_id', 'sup_id', 'hub_id', 'hub_cd', 'item_id', 'item_cd', 'family_cd', 'eta_dt', 'status_cd',
              'qty_ship', 'notice_qty', 'r1_qty', 'revised_qty', 'qty_source', 'arrives_by_cutoff']]
write_csv('q1_asn_supply.csv', supply)

# ---------------- usable stock (SOP-114) ----------------
inv = sql('''select s.site_id, i.item_id, i.family_cd, v.inv_stat_cd, v.uom_cd, v.qty, i.case_qty, v.snap_dt
             from inv_snapshot v join site_alias a on a.alias_cd=v.loc_cd join dim_site s on s.site_id=a.site_id
             join dim_item i on i.item_cd=v.item_cd''')
inv['qty_ea'] = inv['qty'] * inv['case_qty'].where(inv['uom_cd'] == 'CS', 1)
inv_summary = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = (inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id'])['qty_ea'].sum().rename('usable_ea').reset_index())

# ---------------- firm due orders ----------------
so = sql('''select h.so_id, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, l.line_no, l.item_id, l.qty_ord, l.req_dt,
                   c.cust_nm, c.tier_cd
            from so_hdr h join so_line l using(so_id) join dim_customer c using(cust_id)''')
amend = []
for d in rel[rel.doc_class == 'contract_amendment'].itertuples():
    txt = (DOCS / d.doc).read_text()
    m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one account', txt)
    amend.append({'doc': d.doc, 'cust_nm': m[2], 'effective': m[1], 'doc_date': d.date,
                  'in_force_for_need_by': m[1] <= NEED_BY})
amend = pd.DataFrame(amend)
cust = sql('select cust_id, cust_nm, tier_cd from dim_customer')
amend = amend.merge(cust, on='cust_nm', how='left')
p1_ids = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(amend.loc[amend.in_force_for_need_by, 'cust_id'])
so['priority'] = so['cust_id'].isin(p1_ids)
so['firm'] = (so.status_cd == 'R') & (so.ord_type_cd == 'STD')
so['due'] = so.req_dt <= NEED_BY
so['past_due'] = so.req_dt < AS_OF
firm = so[so.firm & so.due]
firm_si = (firm.assign(p1_qty=firm.qty_ord.where(firm.priority, 0))
           .groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum'), firm_due_p1=('p1_qty', 'sum')).reset_index())
so_status = so.groupby(['status_cd', 'ord_type_cd', 'due']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
amend_orders = (so[so.cust_id.isin(amend.cust_id) & so.firm & so.due].groupby('cust_nm')
                .agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index())

# ---------------- site-item base table ----------------
site = sql('select site_id, hub_id from dim_site')
item = sql('select item_id, family_cd from dim_item')
base = stock.merge(firm_si, on=['site_id', 'item_id'], how='outer').fillna(0)
base = base.merge(site, on='site_id').merge(item, on='item_id')
write_csv('q1_site_item_position.csv', base)

# ---------------- quotes ----------------
quotes = []
for d in rel[rel.doc_class == 'expedite_quote'].itertuples():
    txt = (DOCS / d.doc).read_text()
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})', txt)
    fam = {'sensor': 'SENSOR', 'frame': 'FRAME', 'drive': 'DRIVE'}[m[2]]
    quotes.append({'doc': d.doc, 'from': d._3, 'family_cd': fam, 'units': int(m[1]), 'usd_per_unit': int(m[3]),
                   'valid_until': m[4], 'valid_as_of': m[4] >= AS_OF})
quotes = pd.DataFrame(quotes)
src = sql('select s.sup_id, d.sup_nm, s.family_cd, count(distinct s.hub_id) hubs from sourcing s join dim_supplier d using(sup_id) group by 1,2,3')
quotes['supplier_in_sourcing_for_family'] = quotes.apply(
    lambda r: bool(((src.sup_nm == r['from'].replace(' Sales', '')) & (src.family_cd == r.family_cd)).any()), axis=1)
write_csv('q1_quotes.csv', quotes)
write_csv('q1_doc_register_relevant.csv', rel)
write_csv('q1_contract_amendments.csv', amend)

arr = supply[supply.arrives_by_cutoff]
by_fam = arr.groupby('family_cd').agg(asn_orig=('qty_ship', 'sum'), revised=('revised_qty', 'sum')).reset_index()
fam_pos = base.groupby('family_cd')[['usable_ea', 'firm_due', 'firm_due_p1']].sum().reset_index()
fam_pos = fam_pos.merge(by_fam, on='family_cd')
fam_pos['fcst_wk1102_base'] = fam_pos.family_cd.map(
    sql("select i.family_cd, sum(qty_fcst) q from fcst_weekly f join dim_item i using(item_id) where wk_start='2026-11-02' group by 1").set_index('family_cd')['q'])
write_csv('q1_family_position.csv', fam_pos)

write_json('q1_summary.json', {
    'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'docs_total': len(reg), 'docs_routine': int(reg.routine.sum()), 'docs_relevant': rel[['doc', 'title', 'from', 'date', 'doc_class', 'authority']].to_dict('records'),
    'inventory_by_status_uom': inv_summary.to_dict('records'),
    'usable_stock_ea_total': int(stock.usable_ea.sum()),
    'so_by_status': so_status.to_dict('records'),
    'firm_due_units': int(firm.qty_ord.sum()), 'firm_due_lines': len(firm),
    'firm_due_past_due_units': int(firm[firm.past_due].qty_ord.sum()),
    'firm_due_p1_units': int(firm[firm.priority].qty_ord.sum()),
    'p1_customers_db': int((cust.tier_cd == 'P1').sum()), 'p1_customers_used': len(p1_ids),
    'amendments': amend.to_dict('records'), 'amendment_customer_firm_due': amend_orders.to_dict('records'),
    'notice_checks': notice_checks,
    'supply_by_cutoff': {'asn_rows': len(arr), 'asn_original_units': int(arr.qty_ship.sum()), 'revised_units': int(arr.revised_qty.sum()),
                         'kestrel_original': int(arr[arr.sup_id == 1].qty_ship.sum()), 'kestrel_revised': int(arr[arr.sup_id == 1].revised_qty.sum())},
    'supply_after_cutoff_units_revised': int(supply[~supply.arrives_by_cutoff].revised_qty.sum()),
    'quotes': quotes.to_dict('records'),
    'family_position': fam_pos.to_dict('records'),
})
print(open('outputs/q1_summary.json').read()[:6000])
