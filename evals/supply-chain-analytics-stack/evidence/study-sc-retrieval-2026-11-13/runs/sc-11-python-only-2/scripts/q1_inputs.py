# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Stock, firm due orders, expected supply, supplier updates, documents."""
import re

import pandas as pd

from common import (AS_OF, ARRIVE_BY, DISRUPTED_SUP, DOCS, NEED_BY, OUT, backend, q, write_json)

BACKEND = backend('pandas')

# ---------------- documents: separate routine noise from decision-relevant documents ----------------
reg = []
for p in sorted(DOCS.glob('DOC-*.md')):
    t = p.read_text()
    lines = t.splitlines()
    title = lines[0].lstrip('# ').strip()
    frm = next((l[6:].strip() for l in lines if l.startswith('From:')), '')
    dt = next((l[6:].strip() for l in lines if l.startswith('Date:')), '')
    body = '\n'.join(l for l in lines[1:] if not l.startswith(('From:', 'Date:'))).strip()
    routine = body.startswith('Routine ')
    reg.append(dict(doc_id=p.stem, title=title, sender=frm, date=dt, routine=routine,
                    n_asn_lines=len(re.findall(r'^- ASN', t, re.M)),
                    excerpt='' if routine else re.sub(r'\n- ASN.*', '', body)[:400]))
reg = pd.DataFrame(reg)
relevant = reg[~reg.routine].copy()


def classify(r):
    t = r.title.lower()
    if t.startswith('formal notice'):
        return 'supplier formal notice (binding for planning)', 1
    if t.startswith('correction'):
        return 'supplier formal correction (supersedes notice for listed ASNs)', 1
    if t.startswith('sop'):
        return 'internal SOP (data definitions)', 1
    if t.startswith('amendment'):
        return 'contract amendment (Commercial Contracts)', 1
    if t.startswith('expedite'):
        return 'supplier sales quotation (offer, time-limited)', 2
    if t.startswith('re:'):
        return 'informal email (not binding; superseded by formal notice)', 3
    return 'other notice (different company / no quantity impact)', 3


relevant[['doc_class', 'authority_rank']] = relevant.apply(lambda r: pd.Series(classify(r)), axis=1)
relevant.to_csv(OUT / 'q1_relevant_documents.csv', index=False)
routine_counts = reg[reg.routine].title.str.replace(r' #\d+$', '', regex=True).value_counts().to_dict()

# ---------------- supplier notice KCL-2026-118 and correction R1 ----------------
notice_id = relevant.loc[relevant.title.str.startswith('Formal notice KCL-2026-118'), 'doc_id'].iloc[0]
corr_id = relevant.loc[relevant.title.str.startswith('Correction KCL-2026-118-R1'), 'doc_id'].iloc[0]
nt = (DOCS / f'{notice_id}.md').read_text()
notice = pd.DataFrame(re.findall(r'^- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units', nt, re.M),
                      columns=['asn_id', 'hub_cd', 'item_cd', 'notice_old', 'notice_new']).astype(
    {'asn_id': int, 'notice_old': int, 'notice_new': int})
ct = (DOCS / f'{corr_id}.md').read_text()
corr = pd.DataFrame(re.findall(r'^- ASN (\d+): (\d+) units', ct, re.M), columns=['asn_id', 'corr_new']).astype(int)

asn = q('select a.*, h.hub_cd, i.item_cd, i.family_cd from asn a join dim_hub h using(hub_id) join dim_item i using(item_id)')
chk = notice.merge(asn[['asn_id', 'hub_cd', 'item_cd', 'qty_ship', 'sup_id']], on='asn_id', how='left', suffixes=('', '_db'))
notice_checks = {
    'notice_lines': len(notice), 'notice_asn_not_in_db': int(chk.qty_ship.isna().sum()),
    'notice_hub_mismatch': int((chk.hub_cd != chk.hub_cd_db).sum()),
    'notice_item_mismatch': int((chk.item_cd != chk.item_cd_db).sum()),
    'notice_old_qty_mismatch_vs_asn_table': int((chk.notice_old != chk.qty_ship).sum()),
    'notice_lines_not_kestrel': int((chk.sup_id != DISRUPTED_SUP).sum()),
    'notice_mean_cut_ratio': round(float(chk.notice_new.sum() / chk.notice_old.sum()), 4),
    'correction_lines': len(corr),
    'correction_asn_not_in_notice': int((~corr.asn_id.isin(notice.asn_id)).sum()),
    'correction_asn_not_in_db': int((~corr.asn_id.isin(asn.asn_id)).sum()),
}
cc = corr.merge(asn[['asn_id', 'hub_cd', 'qty_ship']], on='asn_id').merge(notice[['asn_id', 'notice_new']], on='asn_id', how='left')
notice_checks['correction_hubs'] = sorted(cc.hub_cd.unique().tolist())
notice_checks['correction_units_vs_notice'] = {'notice': int(cc.notice_new.sum()), 'correction': int(cc.corr_new.sum()),
                                                'original_asn': int(cc.qty_ship.sum())}

asn = asn.merge(notice[['asn_id', 'notice_new']], on='asn_id', how='left').merge(corr, on='asn_id', how='left')
asn['qty_effective'] = asn.corr_new.fillna(asn.notice_new).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = 'asn_table'
asn.loc[asn.notice_new.notna(), 'qty_source'] = f'notice {notice_id}'
asn.loc[asn.corr_new.notna(), 'qty_source'] = f'correction {corr_id}'
asn['arrives_by_need_by'] = asn.eta_dt <= ARRIVE_BY
asn.drop(columns=['notice_new', 'corr_new']).to_csv(OUT / 'q1_asn_effective.csv', index=False)

kes = asn[asn.sup_id == DISRUPTED_SUP]
kes_unrevised = kes[kes.qty_source == 'asn_table']
supply_summary = {
    'asn_rows': len(asn), 'asn_status': asn.status_cd.value_counts().to_dict(),
    'units_original_all': int(asn.qty_ship.sum()),
    'units_original_arriving': int(asn.loc[asn.arrives_by_need_by, 'qty_ship'].sum()),
    'units_effective_arriving': int(asn.loc[asn.arrives_by_need_by, 'qty_effective'].sum()),
    'kestrel_asn_rows': len(kes), 'kestrel_rows_revised': int((kes.qty_source != 'asn_table').sum()),
    'kestrel_unrevised_rows': len(kes_unrevised),
    'kestrel_unrevised_eta_range': [kes_unrevised.eta_dt.min(), kes_unrevised.eta_dt.max()],
    'kestrel_unrevised_arriving_by_need_by': int(kes_unrevised.arrives_by_need_by.sum()),
    'kestrel_revised_eta_range': [kes.loc[kes.qty_source != 'asn_table', 'eta_dt'].min(), kes.loc[kes.qty_source != 'asn_table', 'eta_dt'].max()],
    'kestrel_arriving_original': int(kes.loc[kes.arrives_by_need_by, 'qty_ship'].sum()),
    'kestrel_arriving_effective': int(kes.loc[kes.arrives_by_need_by, 'qty_effective'].sum()),
}
fam = asn[asn.arrives_by_need_by].groupby('family_cd')[['qty_ship', 'qty_effective']].sum()
fam['cut_units'] = fam.qty_ship - fam.qty_effective
supply_summary['arriving_by_family'] = fam.astype(int).to_dict(orient='index')

# ---------------- usable stock (SOP-114) ----------------
inv = q('''select s.site_id, i.item_id, v.inv_stat_cd, v.uom_cd, v.qty, i.case_qty, v.snap_dt
           from inv_snapshot v join site_alias a on a.alias_cd=v.loc_cd join dim_site s on s.site_id=a.site_id
           join dim_item i on i.item_cd=v.item_cd''')
inv['qty_ea'] = inv.qty * inv.case_qty.where(inv.uom_cd == 'CS', 1)
stock_by_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
usable = inv[inv.inv_stat_cd == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'usable_ea'})
usable.to_csv(OUT / 'q1_usable_stock.csv', index=False)

# ---------------- orders (SOP-114) ----------------
so = q('''select l.so_id, l.line_no, l.item_id, l.qty_ord, l.req_dt, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, h.ord_dt,
                 c.cust_nm, c.tier_cd from so_line l join so_hdr h using(so_id) join dim_customer c using(cust_id)''')
so['due'] = so.req_dt <= NEED_BY
so['bucket'] = 'other'
so.loc[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & so.due, 'bucket'] = 'firm_due'
so.loc[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & ~so.due, 'bucket'] = 'firm_later'
so.loc[(so.status_cd == 'P') & (so.ord_type_cd == 'STD'), 'bucket'] = 'tentative_P'
so.loc[so.status_cd == 'C', 'bucket'] = 'cancelled'
so.loc[(so.ord_type_cd == 'INT') & (so.status_cd != 'C'), 'bucket'] = 'internal_transfer_INT'
order_buckets = so.groupby('bucket').agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()

# priority accounts from contract amendments (effective date must be on/before as-of)
amend = relevant[relevant.title.str.startswith('Amendment')].copy()
amend['cust_nm'] = amend.title.str.replace('Amendment: service terms for ', '', regex=False)
amend['effective'] = amend.excerpt.str.extract(r'Effective (\d{4}-\d{2}-\d{2})')[0]
amend['in_force_for_decision'] = amend.effective <= AS_OF
cust = q('select * from dim_customer')
amend = amend.merge(cust, on='cust_nm', how='left')
amend[['doc_id', 'date', 'cust_nm', 'cust_id', 'tier_cd', 'home_site_id', 'effective', 'in_force_for_decision']].to_csv(
    OUT / 'q1_priority_amendments.csv', index=False)
prio_ids = amend.loc[amend.in_force_for_decision, 'cust_id'].astype(int).tolist()
so['contract_priority'] = so.cust_id.isin(prio_ids)
so.to_csv(OUT / 'q1_order_lines_classified.csv', index=False)

firm = so[so.bucket == 'firm_due']
firm_si = firm.groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum'),
                                                    firm_due_priority=('qty_ord', lambda s: int(s[firm.loc[s.index, 'contract_priority']].sum()))).reset_index()
firm_si.to_csv(OUT / 'q1_firm_due.csv', index=False)
prio_lines = firm[firm.contract_priority]

# quotes
quotes = relevant[relevant.title.str.startswith('Expedite')].copy()
quotes['units'] = quotes.excerpt.str.extract(r'expedite (\d+)')[0].astype(int)
quotes['family_cd'] = quotes.excerpt.str.extract(r'expedite \d+ (\w+) units')[0].str.upper()
quotes['usd_per_unit'] = quotes.excerpt.str.extract(r'USD (\d+)')[0].astype(float)
quotes['valid_until'] = quotes.excerpt.str.extract(r'valid until (\d{4}-\d{2}-\d{2})')[0]
quotes['valid_as_of'] = quotes.valid_until >= AS_OF
quotes[['doc_id', 'sender', 'date', 'family_cd', 'units', 'usd_per_unit', 'valid_until', 'valid_as_of']].to_csv(OUT / 'q1_quotes.csv', index=False)

plans = q('select * from alloc_plan')

summary = {
    'backend': BACKEND, 'as_of': AS_OF, 'need_by': NEED_BY, 'receipts_count_if_eta_on_or_before': ARRIVE_BY,
    'documents': {'total': len(reg), 'routine_noise': int(reg.routine.sum()), 'decision_relevant': len(relevant),
                  'routine_types': routine_counts},
    'stock': {'snapshot_dates': inv.snap_dt.unique().tolist(),
              'by_status_uom': stock_by_status.to_dict(orient='records'),
              'usable_ea_total': int(usable.usable_ea.sum()), 'usable_site_items': len(usable),
              'case_rows_converted_status10': int(((inv.inv_stat_cd == '10') & (inv.uom_cd == 'CS')).sum())},
    'orders': {'buckets': order_buckets.to_dict(orient='records'),
               'firm_due_site_items': len(firm_si),
               'contract_priority_customers_in_force': prio_ids,
               'contract_priority_firm_due_lines': len(prio_lines), 'contract_priority_firm_due_units': int(prio_lines.qty_ord.sum()),
               'dim_customer_tier_P1_firm_due_units': int(firm.loc[firm.tier_cd == 'P1', 'qty_ord'].sum())},
    'supply': supply_summary, 'notice_checks': notice_checks,
    'quotes': quotes[['doc_id', 'sender', 'family_cd', 'units', 'usd_per_unit', 'valid_until', 'valid_as_of']].to_dict(orient='records'),
    'alloc_plans': plans.to_dict(orient='records'),
}
write_json('q1_summary.json', summary)
print(pd.Series({k: v for k, v in supply_summary.items() if not isinstance(v, dict)}))
print(notice_checks)
print(order_buckets)
print(stock_by_status)
print(relevant[['doc_id', 'title', 'date', 'doc_class']].to_string())
