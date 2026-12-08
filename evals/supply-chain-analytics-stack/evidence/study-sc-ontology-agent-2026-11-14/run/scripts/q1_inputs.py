# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what we have to work with -- usable stock, firm due orders, expected supply (ASN + supplier notices),
quotes, contract amendments. Rules from SOP-114 (DOC-00762)."""
import re

import pandas as pd

from common import (AS_OF, DOCS, NEED_BY, RECEIPT_CUTOFF, DISRUPTED_SUPPLIER, backend, load, save_csv, save_json)

BK = backend('cuDF')

# ---------------- documents: index and classify ----------------
ROUTINE = ('Returns Policy Reminder', 'Warehouse Safety Bulletin', 'Cycle Count Results', 'Holiday Staffing Plan',
           'Packaging Spec Change', 'It Maintenance Window', 'Demand Review Minutes', 'Carrier Scorecard',
           'Quarterly Business Review Notes', 'Supplier Onboarding Checklist')
docs = []
for p in sorted(DOCS.glob('*.md')):
    txt = p.read_text()
    title = txt.splitlines()[0].lstrip('# ').strip()
    frm = re.search(r'^From: (.*)$', txt, re.M).group(1).strip()
    dt = re.search(r'^Date: (.*)$', txt, re.M).group(1).strip()
    kind = 'routine' if title.startswith(ROUTINE) else 'decision-relevant'
    docs.append({'doc': p.stem, 'title': title, 'from': frm, 'date': dt, 'kind': kind, 'text': txt})
docs = pd.DataFrame(docs)
relevant = docs[docs.kind == 'decision-relevant'].drop(columns='text')

# ---------------- master data ----------------
site = load('dim_site')
alias = load('site_alias')
hub = load('dim_hub')
item = load('dim_item')
cust = load('dim_customer')
sup = load('dim_supplier')
sourcing = load('sourcing')

# ---------------- usable stock (status 10 only; CS -> EA via case_qty; WH alias -> site) ----------------
inv = load('inv_snapshot')
inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
inv = inv.merge(item[['item_id', 'item_cd', 'case_qty', 'family_cd']], on='item_cd', how='left')
assert inv.site_id.notna().all() and inv.item_id.notna().all()
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
inv_by_stat = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'),
                                                       qty_ea=('qty_ea', 'sum')).reset_index()
stock = inv[inv.inv_stat_cd == 10].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum()
stock = stock.rename(columns={'qty_ea': 'usable_ea'})
save_csv(stock, 'q1_usable_stock_site_item.csv', BK)

# ---------------- firm due orders ----------------
hdr = load('so_hdr')
line = load('so_line')
so = line.merge(hdr, on='so_id')
so_mix = so.assign(due=so.req_dt <= NEED_BY).groupby(['status_cd', 'ord_type_cd', 'due']).qty_ord.agg(['size', 'sum'])

# priority: contract amendments (Commercial Contracts) override the customer master tier when in effect by need-by
amend = []
for _, d in docs[docs.title.str.startswith('Amendment: service terms')].iterrows():
    m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one account', d.text)
    amend.append({'doc': d.doc, 'issued': d.date, 'customer': m.group(2), 'effective': m.group(1),
                  'in_effect_by_need_by': m.group(1) <= NEED_BY})
amend = pd.DataFrame(amend).merge(cust[['cust_id', 'cust_nm', 'tier_cd', 'home_site_id']], left_on='customer',
                                  right_on='cust_nm', how='left')
p1_contract = set(amend.loc[amend.in_effect_by_need_by, 'cust_id'])
cust['priority'] = cust.tier_cd.eq('P1') | cust.cust_id.isin(p1_contract)
cust['priority_src'] = 'none'
cust.loc[cust.tier_cd.eq('P1'), 'priority_src'] = 'master tier P1'
cust.loc[cust.cust_id.isin(p1_contract), 'priority_src'] = 'contract amendment'

firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)]
firm = firm.merge(cust[['cust_id', 'priority', 'priority_src']], on='cust_id', how='left')
firm['past_due'] = firm.req_dt < AS_OF
firm_lines = firm[['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'priority',
                   'priority_src', 'past_due']]
save_csv(firm_lines, 'q1_firm_due_lines.csv', BK)
firm_si = firm.assign(p1=firm.qty_ord.where(firm.priority, 0)).groupby(['site_id', 'item_id'], as_index=False).agg(
    firm_due=('qty_ord', 'sum'), firm_due_p1=('p1', 'sum'))
save_csv(firm_si, 'q1_firm_due_site_item.csv', BK)

# ---------------- expected supply: ASN, revised by formal Kestrel notice + correction ----------------
asn = load('asn')
hubcd = dict(zip(hub.hub_cd, hub.hub_id))
itemcd = dict(zip(item.item_cd, item.item_id))
notice = docs[docs.title.str.startswith('Formal notice KCL-2026-118')].iloc[0]
rev = pd.DataFrame([{'asn_id': int(a), 'n_hub_id': hubcd[h], 'n_item_id': itemcd[i], 'notice_from': int(f),
                     'notice_to': int(t)} for a, h, i, f, t in
                    re.findall(r'- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units',
                               notice.text)])
corr = docs[docs.title.str.startswith('Correction KCL-2026-118-R1')].iloc[0]
r1 = pd.DataFrame([{'asn_id': int(a), 'r1_qty': int(q)} for a, q in re.findall(r'- ASN (\d+): (\d+) units', corr.text)])

a = asn.merge(item[['item_id', 'family_cd']], on='item_id').merge(rev, on='asn_id', how='left').merge(r1, on='asn_id',
                                                                                                      how='left')
checks = {
    'notice_lines': int(len(rev)), 'notice_asn_found': int(rev.asn_id.isin(asn.asn_id).sum()),
    'notice_hub_item_match_asn': int(((a.n_hub_id == a.hub_id) & (a.n_item_id == a.item_id)).sum()),
    'notice_from_equals_asn_qty': int((a.notice_from == a.qty_ship).sum()),
    'notice_asn_all_kestrel': bool((a.loc[a.notice_to.notna(), 'sup_id'] == DISRUPTED_SUPPLIER).all()),
    'r1_lines': int(len(r1)), 'r1_asn_in_notice': int(r1.asn_id.isin(rev.asn_id).sum()),
    'r1_all_hub_ce_18': bool((a.loc[a.r1_qty.notna(), 'hub_id'] == hubcd['HUB-CE-18']).all()),
    'notice_to_gt_from': int((rev.notice_to > rev.notice_from).sum()),
    'r1_gt_original': int((a.r1_qty > a.qty_ship).sum()),
}
a['qty_expected'] = a.r1_qty.fillna(a.notice_to).fillna(a.qty_ship).astype(int)
a['qty_source'] = 'ASN (no revision)'
a.loc[a.notice_to.notna(), 'qty_source'] = 'KCL-2026-118 (DOC-02102)'
a.loc[a.r1_qty.notna(), 'qty_source'] = 'KCL-2026-118-R1 (DOC-02619)'
a['arrives_by_cutoff'] = a.eta_dt <= RECEIPT_CUTOFF
a['kestrel'] = a.sup_id == DISRUPTED_SUPPLIER
supply = a[['asn_id', 'sup_id', 'hub_id', 'item_id', 'family_cd', 'eta_dt', 'arrives_by_cutoff', 'kestrel', 'qty_ship',
            'qty_expected', 'qty_source']]
save_csv(supply, 'q1_supply_asn.csv', BK)

sup_sum = supply.groupby(['kestrel', 'arrives_by_cutoff', 'qty_source']).agg(
    asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), expected_qty=('qty_expected', 'sum')).reset_index()
kfam = supply[supply.kestrel & supply.arrives_by_cutoff].groupby('family_cd')[['qty_ship', 'qty_expected']].sum()
kfam['cut_pct'] = (1 - kfam.qty_expected / kfam.qty_ship) * 100
ce18 = a[a.r1_qty.notna()]
ce18_tot = {'asn_original': int(ce18.qty_ship.sum()), 'notice': int(ce18.notice_to.sum()), 'r1': int(ce18.r1_qty.sum())}

# ---------------- expedite quotes ----------------
quotes = []
for _, d in docs[docs.title.str.startswith('Expedite quotation')].iterrows():
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit, delivered before the need-by date\. '
                  r'This quotation is valid until (\d{4}-\d{2}-\d{2})', d.text)
    quotes.append({'doc': d.doc, 'from': d['from'], 'date': d.date, 'units': int(m.group(1)),
                   'family_cd': m.group(2).upper(), 'usd_per_unit': int(m.group(3)), 'valid_until': m.group(4),
                   'valid_as_of': m.group(4) >= AS_OF})
quotes = pd.DataFrame(quotes)
quotes['supplier_in_master'] = quotes['from'].str.replace(' Sales', '').isin(sup.sup_nm)
save_csv(quotes, 'q1_expedite_quotes.csv', BK)
save_csv(amend, 'q1_priority_amendments.csv', BK)
save_csv(relevant, 'q1_decision_documents.csv', BK)

summary = {
    'backend': BK, 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'documents': {'total': int(len(docs)), 'routine': int((docs.kind == 'routine').sum()),
                  'decision_relevant': relevant.to_dict('records')},
    'inventory_by_status_uom': inv_by_stat.to_dict('records'),
    'usable_stock_ea_total': int(stock.usable_ea.sum()),
    'usable_stock_if_cases_not_converted': int(inv.loc[inv.inv_stat_cd == 10, 'qty'].sum()),
    'zero_qty_rows_status10': int(((inv.inv_stat_cd == 10) & (inv.qty == 0)).sum()),
    'so_mix': {f'{k[0]}/{k[1]}/due={k[2]}': {'lines': int(v['size']), 'units': int(v['sum'])}
               for k, v in so_mix.iterrows()},
    'firm_due': {'lines': int(len(firm)), 'units': int(firm.qty_ord.sum()),
                 'past_due_units': int(firm.loc[firm.past_due, 'qty_ord'].sum()),
                 'priority_units': int(firm.loc[firm.priority, 'qty_ord'].sum()),
                 'priority_units_by_source': firm[firm.priority].groupby('priority_src').qty_ord.sum().astype(int).to_dict(),
                 'site_items': int(len(firm_si))},
    'amendments': amend.drop(columns=[]).to_dict('records'),
    'amended_customers_firm_due': firm[firm.cust_id.isin(amend.cust_id)].groupby('cust_id').agg(
        lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index().to_dict('records'),
    'supply_checks': checks,
    'supply_summary': sup_sum.to_dict('records'),
    'kestrel_by_family_arriving': kfam.reset_index().to_dict('records'),
    'hub_ce_18_totals': ce18_tot,
    'expected_arrivals_by_cutoff': int(supply.loc[supply.arrives_by_cutoff, 'qty_expected'].sum()),
    'asn_arrivals_by_cutoff_unrevised': int(supply.loc[supply.arrives_by_cutoff, 'qty_ship'].sum()),
    'kestrel_sourcing_rows': sourcing[sourcing.sup_id == DISRUPTED_SUPPLIER].groupby('family_cd').hub_id.nunique().to_dict(),
    'quotes': quotes.to_dict('records'),
}
save_json('q1_summary.json', summary)
print(pd.Series({k: v for k, v in summary.items() if not isinstance(v, (list, dict))}))
for k in ['firm_due', 'supply_checks', 'hub_ce_18_totals', 'kestrel_sourcing_rows']:
    print(k, summary[k])
print(sup_sum); print(kfam); print(quotes.drop(columns='from')); print(amend); print(inv_by_stat)
print(so_mix)
