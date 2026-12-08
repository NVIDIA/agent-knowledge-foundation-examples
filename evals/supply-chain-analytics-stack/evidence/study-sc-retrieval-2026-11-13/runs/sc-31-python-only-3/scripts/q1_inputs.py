# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: What do we have to work with? Build the clean input tables per SOP-114 and the supplier notices."""
import re
from pathlib import Path

import pandas as pd

from common import (AS_OF, ARRIVE_BY, DATA, DISRUPTED_SUP, NEED_BY, OUT, backend, parse_header, read_doc, sql,
                    write_json)

BK = backend()

# ---------------- document triage (all 8012 docs) ----------------
ROUTINE = re.compile(r'^Routine .* Mentions [a-z]+ volumes in passing\.$', re.M)
docs = []
for p in sorted((DATA / 'docs').glob('DOC-*.md')):
    t = p.read_text()
    title, frm, dt = parse_header(t)
    docs.append({'doc_id': p.stem, 'title': title, 'from': frm, 'date': dt, 'routine': bool(ROUTINE.search(t))})
docs = pd.DataFrame(docs)
signal = docs[~docs.routine].copy()

AUTH = {  # authority class assigned after reading each signal document
    'SOP-114': ('governing data definitions (Planning Excellence SOP)', 'used'),
    'Formal notice KCL-2026-118': ('binding supplier notice (formal, quantities binding for planning)', 'used, superseded where R1 restates'),
    'Correction KCL-2026-118-R1': ('binding supplier correction, latest dated 2026-10-25', 'used, governs listed ASNs'),
    'Re: next week volumes': ('informal email, "details to follow"', 'context only, superseded by formal notice'),
    'Fuel surcharge update': ('carrier notice from Kestral Logistics (carrier KSTL, not supplier Kestrel)', 'not relevant: no quantity change'),
    'Expedite quotation': ('supplier commercial quote', 'valid only if as-of date <= valid-until'),
    'Amendment: service terms': ('contract amendment (Commercial Contracts)', 'applies only if effective on or before need-by'),
}
def classify(title):
    for k, v in AUTH.items():
        if title.startswith(k):
            return v
    return ('unclassified', 'review')
signal[['authority', 'use']] = signal.title.apply(lambda s: pd.Series(classify(s)))
signal.to_csv(OUT / 'q1_doc_register.csv', index=False)

# ---------------- supplier notices -> effective ASN quantities ----------------
def doc_by_title(prefix):
    ids = signal.loc[signal.title.str.startswith(prefix), 'doc_id'].tolist()
    assert len(ids) == 1, (prefix, ids)
    return ids[0]

notice_id = doc_by_title('Formal notice KCL-2026-118')
corr_id = doc_by_title('Correction KCL-2026-118-R1')
notice = pd.DataFrame(re.findall(r'^- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units',
                                 read_doc(notice_id), re.M),
                      columns=['asn_id', 'hub_cd', 'item_cd', 'notice_old', 'notice_new']).astype(
    {'asn_id': int, 'notice_old': int, 'notice_new': int})
corr = pd.DataFrame(re.findall(r'^- ASN (\d+): (\d+) units', read_doc(corr_id), re.M),
                    columns=['asn_id', 'r1_qty']).astype(int)

asn = sql('select a.*, h.hub_cd, i.item_cd, i.family_cd from asn a join dim_hub h using(hub_id) '
          'join dim_item i using(item_id)')
asn = asn.merge(notice, on='asn_id', how='left', suffixes=('', '_n')).merge(corr, on='asn_id', how='left')
chk = asn[asn.notice_new.notna()]
notice_checks = {
    'notice_lines': len(notice), 'r1_lines': len(corr),
    'notice_asn_not_in_table': int(len(set(notice.asn_id) - set(asn.asn_id))),
    'r1_asn_not_in_notice': int(len(set(corr.asn_id) - set(notice.asn_id))),
    'notice_old_qty_mismatch': int((chk.notice_old != chk.qty_ship).sum()),
    'notice_hub_or_item_mismatch': int(((chk.hub_cd != chk.hub_cd_n) | (chk.item_cd != chk.item_cd_n)).sum()),
    'notice_lines_not_kestrel': int((chk.sup_id != DISRUPTED_SUP).sum()),
    'kestrel_asns_total': int((asn.sup_id == DISRUPTED_SUP).sum()),
    'kestrel_asns_not_in_notice': int(((asn.sup_id == DISRUPTED_SUP) & asn.notice_new.isna()).sum()),
    'r1_qty_above_notice_new': int((asn.r1_qty > asn.notice_new).sum()),
    'r1_qty_above_original': int((asn.r1_qty > asn.qty_ship).sum()),
}
asn['qty_notice_only'] = asn.notice_new.fillna(asn.qty_ship).astype(int)  # worse case: R1 recovery not realised
asn['qty_effective'] = asn.r1_qty.fillna(asn.notice_new).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = 'ASN table (no revision)'
asn.loc[asn.notice_new.notna(), 'qty_source'] = f'{notice_id} KCL-2026-118'
asn.loc[asn.r1_qty.notna(), 'qty_source'] = f'{corr_id} KCL-2026-118-R1'
asn['arrives_by_cutoff'] = asn.eta_dt <= ARRIVE_BY
asn_out = asn[['asn_id', 'sup_id', 'hub_id', 'hub_cd', 'item_id', 'item_cd', 'family_cd', 'eta_dt', 'status_cd',
               'qty_ship', 'qty_notice_only', 'qty_effective', 'qty_source', 'arrives_by_cutoff']]
asn_out.to_parquet(OUT / 'q1_supply_asn.parquet', index=False)

arr = asn_out[asn_out.arrives_by_cutoff]
supply_by_family = arr.groupby(['family_cd']).agg(asn_qty=('qty_ship', 'sum'), notice_only=('qty_notice_only', 'sum'),
                                                  effective=('qty_effective', 'sum')).reset_index()
supply_by_family['cut_units'] = supply_by_family.asn_qty - supply_by_family.effective

# ---------------- usable stock (SOP-114) ----------------
items = sql('select item_id, item_cd, family_cd, case_qty from dim_item')
sites = sql('select site_id, hub_id, region_cd from dim_site')
inv = sql('select loc_cd, item_cd, snap_dt, inv_stat_cd, qty, uom_cd from inv_snapshot')
alias = sql('select alias_cd, site_id from site_alias')
inv = inv.merge(alias, left_on='loc_cd', right_on='alias_cd', how='left').merge(items, on='item_cd', how='left')
assert inv.site_id.notna().all() and inv.item_id.notna().all()
inv['units_ea'] = inv.qty * inv.case_qty.where(inv.uom_cd == 'CS', 1)
inv_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_reported=('qty', 'sum'),
                                                        units_each=('units_ea', 'sum')).reset_index()
stock = (inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id'], as_index=False)
         .units_ea.sum().rename(columns={'units_ea': 'usable_units'}))
stock.to_parquet(OUT / 'q1_stock_usable.parquet', index=False)
naive_wrong = int(inv.qty.sum())  # if all statuses and cases were counted as each

# ---------------- firm due orders (SOP-114) + contract priority ----------------
cust = sql('select cust_id, cust_nm, tier_cd from dim_customer')
amend = signal[signal.title.str.startswith('Amendment: service terms')].copy()
rows = []
for _, d in amend.iterrows():
    t = read_doc(d.doc_id)
    nm = re.search(r'service terms for (.+)$', d.title).group(1)
    eff = re.search(r'Effective (\d{4}-\d{2}-\d{2})', t).group(1)
    rows.append({'doc_id': d.doc_id, 'cust_nm': nm, 'effective': eff, 'doc_date': d.date,
                 'in_force_by_need_by': eff <= NEED_BY})
amend = pd.DataFrame(rows).merge(cust, on='cust_nm', how='left')
amend.to_csv(OUT / 'q1_contract_amendments.csv', index=False)
prio_ids = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(amend.loc[amend.in_force_by_need_by, 'cust_id'])

so = sql('select h.so_id, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, l.line_no, l.item_id, l.qty_ord, l.req_dt '
         'from so_line l join so_hdr h using(so_id)')
so['in_window'] = so.req_dt <= NEED_BY
so['class'] = 'other'
so.loc[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & so.in_window, 'class'] = 'firm_due'
so.loc[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & ~so.in_window, 'class'] = 'firm_later'
so.loc[(so.status_cd == 'P') & (so.ord_type_cd == 'STD'), 'class'] = 'tentative'
so.loc[so.ord_type_cd == 'INT', 'class'] = 'internal_transfer'
so.loc[so.status_cd == 'C', 'class'] = 'cancelled'
so['priority'] = so.cust_id.isin(prio_ids)
so_class = so.groupby(['class', 'priority']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = so[so['class'] == 'firm_due']
firm_si = (firm.assign(prio_units=firm.qty_ord.where(firm.priority, 0))
           .groupby(['site_id', 'item_id'], as_index=False).agg(firm_units=('qty_ord', 'sum'),
                                                                 prio_units=('prio_units', 'sum')))
firm_si.to_parquet(OUT / 'q1_firm_due.parquet', index=False)
firm[['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'priority']].to_parquet(
    OUT / 'q1_firm_due_lines.parquet', index=False)

# ---------------- quotes ----------------
quotes = []
for _, d in signal[signal.title.str.startswith('Expedite quotation')].iterrows():
    t = read_doc(d.doc_id)
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})', t, re.S)
    sup = d['from'].replace(' Sales', '')
    quotes.append({'doc_id': d.doc_id, 'supplier': sup, 'units': int(m.group(1)), 'family_cd': m.group(2).upper(),
                   'usd_per_unit': int(m.group(3)), 'valid_until': m.group(4), 'quote_date': d.date,
                   'valid_as_of': m.group(4) >= AS_OF})
quotes = pd.DataFrame(quotes)
srcs = sql('select s.*, d.sup_nm from sourcing s join dim_supplier d using(sup_id)')
quotes['supplier_in_sourcing_for_family'] = quotes.apply(
    lambda r: bool(((srcs.sup_nm == r.supplier) & (srcs.family_cd == r.family_cd)).any()), axis=1)
quotes['family_disrupted'] = quotes.family_cd.isin(['FRAME', 'SENSOR'])
quotes.to_csv(OUT / 'q1_quotes.csv', index=False)

# ---------------- plans ----------------
plans = sql('select p.*, count(l.site_id) lines, sum(l.qty_alloc) units from alloc_plan p '
            'left join alloc_line l using(plan_id) group by p.plan_id')

summary = {
    'backend': BK, 'as_of': AS_OF, 'need_by': NEED_BY, 'arrive_by': ARRIVE_BY,
    'documents': {'total': len(docs), 'routine_boilerplate': int(docs.routine.sum()), 'signal': len(signal)},
    'notice_checks': notice_checks,
    'supply_arriving_by_family': supply_by_family.to_dict('records'),
    'supply_arriving_totals': {k: int(arr[k].sum()) for k in ['qty_ship', 'qty_notice_only', 'qty_effective']},
    'supply_after_cutoff_units_effective': int(asn_out.loc[~asn_out.arrives_by_cutoff, 'qty_effective'].sum()),
    'inventory_by_status_uom': inv_status.to_dict('records'),
    'usable_stock_units': int(stock.usable_units.sum()), 'usable_site_items': len(stock),
    'naive_sum_all_status_raw_qty': naive_wrong,
    'orders_by_class': so_class.to_dict('records'),
    'firm_due_units': int(firm.qty_ord.sum()), 'firm_due_lines': len(firm),
    'firm_due_priority_units': int(firm.qty_ord[firm.priority].sum()),
    'priority_customers': {'tier_P1_in_dim_customer': int((cust.tier_cd == 'P1').sum()),
                           'added_by_amendments': amend.loc[amend.in_force_by_need_by, 'cust_nm'].tolist(),
                           'amendment_not_yet_in_force': amend.loc[~amend.in_force_by_need_by, 'cust_nm'].tolist()},
    'quotes': quotes.to_dict('records'),
    'plans': plans.to_dict('records'),
    'kestrel_sourcing': srcs[srcs.sup_id == DISRUPTED_SUP].groupby('family_cd').agg(
        hubs=('hub_id', 'nunique'), share_pct=('share_pct', 'mean')).reset_index().to_dict('records'),
}
write_json('q1_summary.json', summary)
print(pd.Series(notice_checks)); print(supply_by_family); print(so_class); print(quotes); print(plans)
