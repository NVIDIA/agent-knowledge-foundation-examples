# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Builds the cleaned, cited input tables used by every later question.

Rules applied come from SOP-114 (DOC-00762, Planning Excellence, the data-definition authority):
  usable stock = inv_stat_cd 10 only, CS converted to EA via dim_item.case_qty, WH- codes mapped via site_alias;
  firm demand = so_hdr status R and type STD with so_line.req_dt <= need-by (P tentative, C cancelled, INT = transfers);
  current plan = highest version with status REL; ASNs are not updated for supplier revisions, formal notices govern.
"""
import re

import numpy as np
import pandas as pd

from common import AS_OF, ARRIVE_BY, DATA, NEED_BY, OUT, backend, q, write_json

DOCS = DATA / 'docs'

# ---------- document scan: every non-routine document in the corpus ----------
ROUTINE = re.compile(r'^Routine ')
docs = []
for p in sorted(DOCS.glob('DOC-*.md')):
    lines = p.read_text().splitlines()
    body = '\n'.join(lines[4:])
    if ROUTINE.match(body.strip()):
        continue
    docs.append({'doc': p.stem, 'title': lines[0].lstrip('# ').strip(), 'from': lines[2].replace('From: ', ''),
                 'date': lines[3].replace('Date: ', ''), 'n_lines': len(lines)})
docs = pd.DataFrame(docs)
n_routine = len(list(DOCS.glob('DOC-*.md'))) - len(docs)

# ---------- usable stock ----------
inv = q("""select i.loc_cd, i.item_cd, i.snap_dt, i.inv_stat_cd, i.qty, i.uom_cd, a.site_id, d.item_id, d.case_qty
           from inv_snapshot i left join site_alias a on a.alias_cd = i.loc_cd
           left join dim_item d on d.item_cd = i.item_cd""")
inv['qty_ea'] = np.where(inv.uom_cd == 'CS', inv.qty * inv.case_qty, inv.qty)
stock_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'),
                                                          qty_ea=('qty_ea', 'sum')).reset_index()
unmapped = {'loc_unmapped_rows': int(inv.site_id.isna().sum()), 'item_unmapped_rows': int(inv.item_id.isna().sum())}
usable = inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum()
usable = usable.rename(columns={'qty_ea': 'usable_ea'}).astype({'site_id': int, 'item_id': int})
usable.to_csv(OUT / 'q1_usable_stock.csv', index=False)
naive_ea_sum = int(inv[inv.inv_stat_cd.astype(str) == '10'].qty.sum())  # what you get if cases are not converted

# ---------- priority customers: master data + contract amendments ----------
cust = q('select cust_id, cust_nm, tier_cd, home_site_id from dim_customer')
amend = []
for d in docs[docs.title.str.startswith('Amendment')].itertuples():
    txt = (DOCS / f'{d.doc}.md').read_text()
    m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one account', txt)
    amend.append({'doc': d.doc, 'doc_date': d.date, 'cust_nm': m.group(2), 'effective': m.group(1),
                  'in_force_at_need_by': m.group(1) <= NEED_BY})
amend = pd.DataFrame(amend).merge(cust, on='cust_nm', how='left')
p1_amended = set(amend.loc[amend.in_force_at_need_by, 'cust_id'])
cust['effective_tier'] = np.where(cust.cust_id.isin(p1_amended), 'P1', cust.tier_cd)
cust['tier_source'] = np.where(cust.cust_id.isin(p1_amended), 'contract amendment', 'dim_customer.tier_cd')

# ---------- firm orders ----------
so = q("""select h.so_id, h.cust_id, h.site_id, h.ord_dt, h.status_cd, h.ord_type_cd, l.line_no, l.item_id, l.qty_ord, l.req_dt
          from so_line l join so_hdr h using(so_id)""")
so_status = so.assign(due=so.req_dt <= NEED_BY).groupby(['status_cd', 'ord_type_cd', 'due']).agg(
    lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].merge(
    cust[['cust_id', 'cust_nm', 'tier_cd', 'effective_tier', 'tier_source']], on='cust_id', how='left')
firm['past_due_at_as_of'] = firm.req_dt < AS_OF
firm.to_csv(OUT / 'q1_firm_orders.csv', index=False)

# ---------- expected supply: ASN + formal supplier notices ----------
asn = q("""select a.asn_id, a.sup_id, s.sup_nm, a.hub_id, h.hub_cd, a.item_id, i.item_cd, i.family_cd, a.qty_ship, a.eta_dt, a.status_cd
           from asn a join dim_item i using(item_id) join dim_hub h using(hub_id) join dim_supplier s using(sup_id)""")
t1 = (DOCS / 'DOC-02102.md').read_text()
n1 = pd.DataFrame(re.findall(r'- ASN (\d+) \((\S+), item (\S+)\): (\d+) -> (\d+) units', t1),
                  columns=['asn_id', 'n1_hub', 'n1_item', 'n1_old', 'notice_qty']).astype(
    {'asn_id': int, 'n1_old': int, 'notice_qty': int})
t2 = (DOCS / 'DOC-02619.md').read_text()
n2 = pd.DataFrame(re.findall(r'- ASN (\d+): (\d+) units', t2), columns=['asn_id', 'r1_qty']).astype(int)
sup = asn.merge(n1, on='asn_id', how='left').merge(n2, on='asn_id', how='left')
notice_checks = {
    'notice_rows': len(n1), 'notice_rows_matched_to_asn': int(sup.notice_qty.notna().sum()),
    'notice_hub_mismatch': int(((sup.n1_hub != sup.hub_cd) & sup.notice_qty.notna()).sum()),
    'notice_item_mismatch': int(((sup.n1_item != sup.item_cd) & sup.notice_qty.notna()).sum()),
    'notice_old_qty_mismatch': int(((sup.n1_old != sup.qty_ship) & sup.notice_qty.notna()).sum()),
    'notice_suppliers': sorted(sup.loc[sup.notice_qty.notna(), 'sup_nm'].unique().tolist()),
    'r1_rows': len(n2), 'r1_rows_matched': int(sup.r1_qty.notna().sum()),
    'r1_rows_not_in_original_notice': int((sup.r1_qty.notna() & sup.notice_qty.isna()).sum()),
    'r1_hubs': sorted(sup.loc[sup.r1_qty.notna(), 'hub_cd'].unique().tolist()),
}
sup['qty_effective'] = sup.r1_qty.fillna(sup.notice_qty).fillna(sup.qty_ship).astype(int)
sup['qty_source'] = np.select([sup.r1_qty.notna(), sup.notice_qty.notna()],
                              ['DOC-02619 KCL-2026-118-R1', 'DOC-02102 KCL-2026-118'], 'asn table (no notice)')
sup['arrives_by_need_by'] = sup.eta_dt <= ARRIVE_BY
sup['kestrel'] = sup.sup_id == 1
sup.drop(columns=['n1_hub', 'n1_item', 'n1_old']).to_csv(OUT / 'q1_supply_asn.csv', index=False)
arr = sup[sup.arrives_by_need_by]
supply_summary = arr.groupby(['kestrel', 'qty_source']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'),
                                                           effective_qty=('qty_effective', 'sum')).reset_index()
supply_by_family = arr.groupby('family_cd').agg(asn_qty=('qty_ship', 'sum'), effective_qty=('qty_effective', 'sum')).reset_index()
late = sup[~sup.arrives_by_need_by].groupby('kestrel').agg(asns=('asn_id', 'size'), qty=('qty_ship', 'sum')).reset_index()

# ---------- sourcing and plans ----------
sourcing = q('select * from sourcing')
src_check = sourcing.groupby(['hub_id', 'family_cd']).share_pct.agg(['size', 'sum'])
plans = q('select * from alloc_plan')
rel = plans[plans.status_cd == 'REL']
current_plan = rel.sort_values('version').iloc[-1].to_dict()

# ---------- expedite quotes ----------
quotes = []
for d in docs[docs.title.str.startswith('Expedite')].itertuples():
    txt = (DOCS / f'{d.doc}.md').read_text()
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})', txt, re.S)
    quotes.append({'doc': d.doc, 'from': d._3, 'quote_date': d.date, 'units': int(m.group(1)),
                   'family_cd': m.group(2).upper(), 'usd_per_unit': int(m.group(3)), 'valid_until': m.group(4),
                   'valid_at_as_of': m.group(4) >= AS_OF})
quotes = pd.DataFrame(quotes)
sup_names = q('select * from dim_supplier')
quotes['sup_nm'] = quotes['from'].str.replace(' Sales', '', regex=False)
quotes = quotes.merge(sup_names, on='sup_nm', how='left')
quotes['in_sourcing_table'] = quotes.sup_id.isin(sourcing.sup_id)
quotes.to_csv(OUT / 'q1_quotes.csv', index=False)

authority = {
    'DOC-00762': 'SOP-114 data definitions (Planning Excellence) - governs how tables are read',
    'DOC-02102': 'Formal supplier notice KCL-2026-118 (Kestrel Supply Planning, 2026-10-24) - binding for planning',
    'DOC-02619': 'Correction KCL-2026-118-R1 (Kestrel Supply Planning, 2026-10-25) - supersedes the notice for HUB-CE-18 only; all other revisions stand',
    'DOC-03750': 'Informal e-mail (j.ortiz, 2026-10-22) - "roughly a third" short on frames and sensors; superseded by the formal notice; not used for quantities',
    'DOC-02910': 'Contract amendment - Lumen Energy 4430 P1 effective 2026-10-24 (in force)',
    'DOC-05638': 'Contract amendment - Cobalt Energy 5442 P1 effective 2026-10-24 (in force)',
    'DOC-05792': 'Contract amendment - Cobalt Retail 2005 P1 effective 2026-10-24 (in force)',
    'DOC-06113': 'Contract amendment - Iris Health 5652 P1 effective 2026-12-02 (NOT in force at need-by)',
    'DOC-01531': 'Expedite quote - Cobalt Supply 2, 517 frame @ USD 40, valid to 2026-11-05',
    'DOC-02167': 'Expedite quote - Ember Manufacturing 4, 660 drive @ USD 24, valid to 2026-11-05',
    'DOC-04007': 'Expedite quote - Delta Industries 3, 641 sensor @ USD 24, EXPIRED 2026-10-25',
    'DOC-06259': 'Carrier fuel surcharge (Kestral Logistics, a carrier not the supplier) - no quantity change',
}
docs['authority_and_use'] = docs.doc.map(authority)
docs.to_csv(OUT / 'q1_document_register.csv', index=False)

firm_by_tier = firm.groupby('effective_tier').agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum'),
                                                  site_items=('item_id', 'size')).reset_index()
write_json('q1_summary.json', {
    'backend': backend(), 'as_of': AS_OF, 'need_by': NEED_BY, 'arrive_by': ARRIVE_BY,
    'documents': {'total': int(n_routine + len(docs)), 'routine_boilerplate': int(n_routine),
                  'decision_relevant': docs.to_dict('records')},
    'stock': {'by_status_uom': stock_status.to_dict('records'), 'mapping': unmapped,
              'usable_ea_total': int(usable.usable_ea.sum()), 'usable_site_items': len(usable),
              'usable_if_cases_not_converted': naive_ea_sum},
    'orders': {'by_status_type_due': so_status.to_dict('records'), 'firm_lines': len(firm),
               'firm_units': int(firm.qty_ord.sum()), 'firm_past_due_units': int(firm.loc[firm.past_due_at_as_of, 'qty_ord'].sum()),
               'firm_by_effective_tier': firm_by_tier.to_dict('records'),
               'firm_site_items': int(firm.groupby(['site_id', 'item_id']).ngroups)},
    'priority_amendments': amend.to_dict('records'),
    'supply': {'notice_checks': notice_checks, 'arriving_by_source': supply_summary.to_dict('records'),
               'arriving_by_family': supply_by_family.to_dict('records'), 'after_need_by_excluded': late.to_dict('records'),
               'arriving_asn_qty': int(arr.qty_ship.sum()), 'arriving_effective_qty': int(arr.qty_effective.sum()),
               'kestrel_arriving_unlisted_asns': int((arr.kestrel & (arr.qty_source == 'asn table (no notice)')).sum()),
               'kestrel_arriving_unlisted_qty': int(arr.loc[arr.kestrel & (arr.qty_source == 'asn table (no notice)'), 'qty_ship'].sum())},
    'sourcing': {'rows': len(sourcing), 'single_sourced_hub_families': int((src_check['size'] == 1).sum()),
                 'kestrel_families': sorted(sourcing[sourcing.sup_id == 1].family_cd.unique().tolist()),
                 'kestrel_hubs': int(sourcing[sourcing.sup_id == 1].hub_id.nunique())},
    'plans': plans.to_dict('records'), 'current_plan': current_plan,
    'quotes': quotes.to_dict('records'),
})
print('q1 done', len(usable), len(firm), len(sup))
