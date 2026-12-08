# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Builds the cleaned planning inputs (stock, firm due orders, expected supply,
supplier revisions, priority customers, expedite quotes) and a document register with authority ranking."""
import re
from common import *

# ---------------- document register ----------------
ROUTINE = ('It Maintenance Window', 'Carrier Scorecard', 'Returns Policy Reminder', 'Cycle Count Results',
           'Quarterly Business Review Notes', 'Packaging Spec Change', 'Warehouse Safety Bulletin',
           'Demand Review Minutes', 'Supplier Onboarding Checklist', 'Holiday Staffing Plan')
docs = []
for p in sorted(DOCS.glob('*.md')):
    txt = p.read_text()
    lines = txt.splitlines()
    title = lines[0].lstrip('# ').strip()
    frm = next((l[6:].strip() for l in lines if l.startswith('From:')), '')
    dt = next((l[6:].strip() for l in lines if l.startswith('Date:')), '')
    routine = title.split(' #')[0] in ROUTINE
    docs.append({'doc_id': p.stem, 'title': title, 'from': frm, 'date': dt, 'routine': routine, 'n_lines': len(lines),
                 'text': txt})
docs = pd.DataFrame(docs)
sub = docs[~docs.routine].copy()


def classify(r):
    t = r.title
    if t.startswith('SOP-114'):
        return 'data definitions (SOP, governing)', 1
    if t.startswith('Formal notice'):
        return 'formal supplier notice (binding for planning)', 1
    if t.startswith('Correction'):
        return 'formal supplier correction (supersedes notice for HUB-CE-18)', 1
    if t.startswith('Amendment'):
        return 'contract amendment (commercial, binding when effective)', 1
    if t.startswith('Expedite quotation'):
        return 'supplier quotation (offer; valid only within validity date)', 2
    if t.startswith('Re: next week'):
        return 'informal supplier email (advisory, superseded by formal notice)', 3
    if t.startswith('Fuel surcharge'):
        return 'carrier notice (cost only, no quantity change)', 3
    return 'other', 3


sub[['doc_class', 'authority_rank']] = sub.apply(lambda r: pd.Series(classify(r)), axis=1)
reg = sub.drop(columns=['text']).sort_values(['authority_rank', 'date'])
save(reg, 'q1_doc_register.csv', note='non-routine documents; 8002 routine docs (10 templated types) carry no '
     'quantities, terms or decisions', routine_docs=int(docs.routine.sum()))

# ---------------- supplier revisions ----------------
notice = sub[sub.title.str.startswith('Formal notice')].iloc[0]
corr = sub[sub.title.str.startswith('Correction')].iloc[0]
rx_n = re.compile(r'- ASN (\d+) \((HUB-[A-Z]{2}-\d{2}), item (IT-[A-Z]{3}-\d{5})\): (\d+) -> (\d+) units')
rx_c = re.compile(r'- ASN (\d+): (\d+) units')
nrev = pd.DataFrame(rx_n.findall(notice.text), columns=['asn_id', 'hub_cd', 'item_cd', 'qty_from', 'qty_notice'])
nrev = nrev.astype({'asn_id': int, 'qty_from': int, 'qty_notice': int})
crev = pd.DataFrame(rx_c.findall(corr.text), columns=['asn_id', 'qty_correction']).astype(int)

asn = q('select a.*, h.hub_cd, i.item_cd, i.family_cd from asn a join dim_hub h using(hub_id) join dim_item i using(item_id)')
chk = nrev.merge(asn[['asn_id', 'hub_cd', 'item_cd', 'qty_ship', 'sup_id', 'eta_dt']], on='asn_id', how='left',
                 suffixes=('', '_asn'))
notice_checks = {
    'notice_lines': len(nrev), 'notice_asn_not_in_table': int(chk.qty_ship.isna().sum()),
    'notice_from_qty_mismatch': int((chk.qty_from != chk.qty_ship).sum()),
    'notice_hub_item_mismatch': int(((chk.hub_cd != chk.hub_cd_asn) | (chk.item_cd != chk.item_cd_asn)).sum()),
    'notice_suppliers': sorted(chk.sup_id.dropna().astype(int).unique().tolist()),
    'notice_hubs': sorted(nrev.hub_cd.unique().tolist()),
    'correction_lines': len(crev),
    'correction_asn_not_in_notice': int((~crev.asn_id.isin(nrev.asn_id)).sum()),
    'correction_hubs': sorted(chk[chk.asn_id.isin(crev.asn_id)].hub_cd.unique().tolist()),
    'notice_cut_ratio': round(nrev.qty_notice.sum() / nrev.qty_from.sum(), 4),
    'correction_ratio_vs_original': round(crev.qty_correction.sum() /
                                          chk.set_index('asn_id').loc[crev.asn_id, 'qty_from'].sum(), 4),
}

asn = asn.merge(nrev[['asn_id', 'qty_notice']], on='asn_id', how='left').merge(crev, on='asn_id', how='left')
asn['qty_expected'] = asn.qty_correction.fillna(asn.qty_notice).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = np.select([asn.qty_correction.notna(), asn.qty_notice.notna()],
                              ['DOC-07361 correction KCL-2026-118-R1', 'DOC-07593 notice KCL-2026-118'], 'ASN table')
asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
save(asn, 'q1_asn_revised.parquet', rule='ASN qty overridden by formal notice, then by correction (SOP-114: ASN not '
     'updated for supplier revisions; formal notices govern)', checks=notice_checks)

# ---------------- usable stock ----------------
inv = q('select * from inv_snapshot')
item = q('select * from dim_item')
alias = q('select * from site_alias')
site = q('select s.*, h.hub_cd from dim_site s join dim_hub h using(hub_id)')
inv = inv.merge(item[['item_id', 'item_cd', 'case_qty', 'family_cd']], on='item_cd', how='left') \
         .merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
inv_checks = {'rows': len(inv), 'unmapped_item': int(inv.item_id.isna().sum()), 'unmapped_loc': int(inv.site_id.isna().sum()),
              'snap_dates': sorted(inv.snap_dt.unique().tolist())}
inv['qty_ea'] = np.where(inv.uom_cd == 'CS', inv.qty * inv.case_qty, inv.qty)
by_stat = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
usable = inv[inv.inv_stat_cd == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum() \
    .rename(columns={'qty_ea': 'usable_ea'})
usable[['site_id', 'item_id']] = usable[['site_id', 'item_id']].astype(int)
save(usable, 'q1_usable_stock.parquet', rule='SOP-114: status 10 only; CS x case_qty -> EA; WH alias -> site_id',
     checks=inv_checks)

# ---------------- firm orders due ----------------
so = q('select l.*, h.cust_id, h.site_id, h.ord_dt, h.status_cd, h.ord_type_cd from so_line l join so_hdr h using(so_id)')
cust = q('select * from dim_customer')
amend = sub[sub.title.str.startswith('Amendment')].copy()
amend['cust_nm'] = amend.title.str.replace('Amendment: service terms for ', '', regex=False)
amend['effective'] = amend.text.str.extract(r'Effective (\d{4}-\d{2}-\d{2})')[0]
amend['in_force_by_need_by'] = amend.effective <= NEED_BY
amend = amend.merge(cust[['cust_id', 'cust_nm', 'tier_cd']], on='cust_nm', how='left')
p1_amended = set(amend.loc[amend.in_force_by_need_by, 'cust_id'])
cust['priority_one'] = (cust.tier_cd == 'P1') | cust.cust_id.isin(p1_amended)
cust['priority_source'] = np.where(cust.cust_id.isin(p1_amended), 'contract amendment',
                                   np.where(cust.tier_cd == 'P1', 'dim_customer.tier_cd=P1', ''))
so = so.merge(cust[['cust_id', 'cust_nm', 'tier_cd', 'priority_one', 'priority_source']], on='cust_id', how='left')
so['firm_due'] = (so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)
so_summary = so.groupby(['status_cd', 'ord_type_cd', so.req_dt <= NEED_BY]).agg(lines=('qty_ord', 'size'),
                                                                                  units=('qty_ord', 'sum')).reset_index()
firm = so[so.firm_due].copy()
firm['past_due'] = firm.req_dt < AS_OF
save(firm, 'q1_firm_due_lines.parquet', rule='SOP-114: hdr status R and type STD, req_dt <= 2026-11-02; P tentative, '
     'C cancelled, INT = internal transfer')
save(amend.drop(columns=['text']), 'q1_priority_amendments.csv')

# ---------------- expedite quotes ----------------
qt = sub[sub.title.str.startswith('Expedite')].copy()
ex = qt.text.str.extract(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})')
qt['units'] = ex[0].astype(int); qt['family'] = ex[1].str.upper(); qt['usd_per_unit'] = ex[2].astype(int)
qt['valid_until'] = ex[3]; qt['valid_as_of'] = qt.valid_until >= AS_OF
qt['supplier'] = qt['from'].str.replace(' Sales', '', regex=False)
save(qt.drop(columns=['text']), 'q1_expedite_quotes.csv', rule='valid if valid_until >= as-of 2026-10-26')

# ---------------- summary ----------------
arr = asn[asn.arrives_by_cutoff]
fam_supply = arr.groupby('family_cd').agg(asn_units=('qty_ship', 'sum'), expected_units=('qty_expected', 'sum')).reset_index()
kest = asn[asn.sup_id == 1]
summary = {
    'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'stock_by_status_uom': by_stat.to_dict('records'),
    'usable_stock_ea_total': int(usable.usable_ea.sum()), 'usable_site_items': len(usable),
    'raw_status10_qty_if_cases_not_converted': int(inv[inv.inv_stat_cd == '10'].qty.sum()),
    'firm_due_lines': len(firm), 'firm_due_units': int(firm.qty_ord.sum()),
    'firm_due_past_due_units': int(firm[firm.past_due].qty_ord.sum()),
    'firm_due_priority_one_units': int(firm[firm.priority_one].qty_ord.sum()),
    'firm_due_priority_one_lines': int(firm.priority_one.sum()),
    'firm_due_amended_p1_units': int(firm[firm.priority_source == 'contract amendment'].qty_ord.sum()),
    'so_breakdown': so_summary.to_dict('records'),
    'asn_total_units': int(asn.qty_ship.sum()),
    'asn_by_cutoff_units_original': int(arr.qty_ship.sum()),
    'asn_by_cutoff_units_expected': int(arr.qty_expected.sum()),
    'asn_after_cutoff_units_excluded': int(asn[~asn.arrives_by_cutoff].qty_expected.sum()),
    'kestrel_by_cutoff_original': int(kest[kest.arrives_by_cutoff].qty_ship.sum()),
    'kestrel_by_cutoff_expected': int(kest[kest.arrives_by_cutoff].qty_expected.sum()),
    'supply_by_family_by_cutoff': fam_supply.to_dict('records'),
    'notice_checks': notice_checks,
    'priority_one_customers': int(cust.priority_one.sum()),
    'amendments': amend[['doc_id', 'cust_id', 'cust_nm', 'tier_cd', 'effective', 'in_force_by_need_by']].to_dict('records'),
    'expedite_quotes': qt[['doc_id', 'supplier', 'family', 'units', 'usd_per_unit', 'valid_until', 'valid_as_of']].to_dict('records'),
}
write_json('q1_summary.json', summary)
print(json.dumps({k: v for k, v in summary.items() if k not in ('so_breakdown',)}, indent=1, default=str))
