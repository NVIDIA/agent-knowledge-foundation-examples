# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: usable stock, firm due orders, expected supply (ASN + formal supplier notices), document register."""
import re, json
import pandas as pd
from common import sql, OUT, DATA, AS_OF, NEED_BY, RECEIPT_CUTOFF, backend, write_json

checks = {}
# ---------------- documents: find decision-relevant documents ----------------
docs = []
for p in sorted((DATA / 'docs').glob('*.md')):
    t = p.read_text()
    lines = t.splitlines()
    title = lines[0].lstrip('# ').strip()
    frm = next((l[6:].strip() for l in lines if l.startswith('From:')), '')
    dt = next((l[6:].strip() for l in lines if l.startswith('Date:')), '')
    body = '\n'.join(lines[4:]).strip()
    routine = body.startswith('Routine ') and 'volumes in passing' in body
    docs.append(dict(doc_id=p.stem, title=title, sender=frm, date=dt, routine=routine, text=t))
docs = pd.DataFrame(docs)
checks['docs_total'] = len(docs)
checks['docs_routine_boilerplate'] = int(docs.routine.sum())
rel = docs[~docs.routine].copy()

def classify(r):
    t = r.title.lower()
    if t.startswith('sop'): return ('policy/data definitions (Planning Excellence SOP)', 'governs data semantics')
    if t.startswith('formal notice'): return ('formal supplier notice', 'binding for planning quantities')
    if t.startswith('correction'): return ('formal supplier correction (supersedes base notice for HUB-CE-18)', 'binding; newer than KCL-2026-118')
    if t.startswith('re:'): return ('informal e-mail from supplier staff', 'advisory only; superseded by formal notice')
    if t.startswith('amendment'): return ('contract amendment (Commercial Contracts)', 'binding customer terms if effective by as-of date')
    if t.startswith('expedite'): return ('supplier quotation', 'valid only within stated validity date')
    if t.startswith('fuel'): return ('carrier notice (Kestral Logistics - carrier, not supplier Kestrel)', 'no quantity impact')
    return ('other', '')
rel[['doc_type', 'authority']] = rel.apply(lambda r: pd.Series(classify(r)), axis=1)

# ---------------- stock ----------------
inv = sql('select * from inv_snapshot')
alias = sql('select alias_cd, site_id from site_alias')
item = sql('select item_id, item_cd, family_cd, case_qty from dim_item')
site = sql('select site_id, hub_id from dim_site')
assert not alias.alias_cd.duplicated().any()
n0 = len(inv)
inv = inv.merge(alias, left_on='loc_cd', right_on='alias_cd', how='left').merge(item, on='item_cd', how='left')
assert len(inv) == n0
checks['inv_unmapped_loc'] = int(inv.site_id.isna().sum()); checks['inv_unmapped_item'] = int(inv.item_id.isna().sum())
checks['inv_snap_dates'] = sorted(inv.snap_dt.unique().tolist())
inv['qty_ea'] = inv.qty * inv.case_qty.where(inv.uom_cd == 'CS', 1)
checks['inv_rows_in_cases'] = int((inv.uom_cd == 'CS').sum())
stat = inv.groupby('inv_stat_cd').agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = (inv[inv.inv_stat_cd == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum()
         .rename(columns={'qty_ea': 'usable_ea'}))
stock[['site_id', 'item_id']] = stock[['site_id', 'item_id']].astype(int)
naive_ea = int(inv.qty.sum())

# ---------------- firm demand ----------------
so = sql('select h.so_id, l.line_no, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, h.ord_dt, l.item_id, l.qty_ord, l.req_dt '
         'from so_line l join so_hdr h using(so_id)')
cust = sql('select * from dim_customer')
so = so.merge(cust[['cust_id', 'cust_nm', 'tier_cd']], on='cust_id', how='left')
so['firm_due'] = (so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)
# priority from contract amendments effective on/before as-of
amend = []
for _, r in rel[rel.doc_type.str.startswith('contract')].iterrows():
    m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one', r.text)
    nm = m.group(2); eff = m.group(1)
    cid = cust.loc[cust.cust_nm == nm, 'cust_id']
    amend.append(dict(doc_id=r.doc_id, cust_nm=nm, cust_id=int(cid.iloc[0]) if len(cid) == 1 else None,
                      effective=eff, in_force_at_as_of=eff <= AS_OF,
                      master_tier_cd=cust.loc[cust.cust_nm == nm, 'tier_cd'].iloc[0]))
amend = pd.DataFrame(amend)
prio_ids = set(amend.loc[amend.in_force_at_as_of, 'cust_id'])
so['priority_contract'] = so.cust_id.isin(prio_ids)
firm = so[so.firm_due].copy()
firm = firm.merge(site, on='site_id', how='left').merge(item[['item_id', 'family_cd']], on='item_id', how='left')
dem_summary = so.groupby(['status_cd', 'ord_type_cd']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm_tier = firm.groupby('tier_cd').qty_ord.agg(['size', 'sum']).reset_index()

# ---------------- supply ----------------
asn = sql('select * from asn')
hub = sql('select hub_id, hub_cd from dim_hub')
sup = sql('select * from dim_supplier')
asn = asn.merge(hub, on='hub_id').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id').merge(sup, on='sup_id')
base = rel[rel.title.str.startswith('Formal notice KCL-2026-118')].iloc[0]
corr = rel[rel.title.str.startswith('Correction KCL-2026-118-R1')].iloc[0]
rev = pd.DataFrame([dict(asn_id=int(a), hub_cd=h, item_cd=i, notice_from=int(f), notice_qty=int(t))
                    for a, h, i, f, t in re.findall(r'- ASN (\d+) \((\S+), item (\S+)\): (\d+) -> (\d+) units', base.text)])
r1 = pd.DataFrame([dict(asn_id=int(a), r1_qty=int(t)) for a, t in re.findall(r'- ASN (\d+): (\d+) units', corr.text)])
assert not rev.asn_id.duplicated().any() and not r1.asn_id.duplicated().any()
chk = rev.merge(asn[['asn_id', 'hub_cd', 'item_cd', 'qty_ship', 'sup_nm']], on='asn_id', how='left', suffixes=('', '_asn'))
checks['notice_lines'] = len(rev); checks['notice_unmatched_asn'] = int(chk.qty_ship.isna().sum())
checks['notice_hub_item_mismatch'] = int(((chk.hub_cd != chk.hub_cd_asn) | (chk.item_cd != chk.item_cd_asn)).sum())
checks['notice_from_qty_mismatch'] = int((chk.notice_from != chk.qty_ship).sum())
checks['notice_suppliers'] = chk.sup_nm.value_counts().to_dict()
checks['r1_lines'] = len(r1)
checks['r1_not_in_base_notice'] = int((~r1.asn_id.isin(rev.asn_id)).sum())
checks['r1_hubs'] = asn[asn.asn_id.isin(r1.asn_id)].hub_cd.value_counts().to_dict()
kest = asn[asn.sup_nm == 'Kestrel Components Ltd']
checks['kestrel_asns_total'] = len(kest); checks['kestrel_asns_not_in_notice'] = int((~kest.asn_id.isin(rev.asn_id)).sum())
asn = asn.merge(rev[['asn_id', 'notice_qty']], on='asn_id', how='left').merge(r1, on='asn_id', how='left')
asn['qty_expected'] = asn.r1_qty.fillna(asn.notice_qty).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = (asn.r1_qty.notna().map({True: 'DOC-05188 (KCL-2026-118-R1)', False: ''})
                     .where(asn.r1_qty.notna(), asn.notice_qty.notna().map({True: 'DOC-04067 (KCL-2026-118)', False: 'asn table'})))
asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
asn.drop(columns=['notice_qty', 'r1_qty']).to_parquet(OUT / 'q1_asn_expected.parquet', index=False)
sup_sum = asn.groupby(['sup_nm', 'family_cd', 'arrives_by_cutoff']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'),
                                                                         expected_qty=('qty_expected', 'sum')).reset_index()
src = asn.groupby('qty_source').agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), expected=('qty_expected', 'sum')).reset_index()
arr = asn[asn.arrives_by_cutoff]

# ---------------- quotes ----------------
quotes = []
for _, r in rel[rel.doc_type == 'supplier quotation'].iterrows():
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})', r.text, re.S)
    quotes.append(dict(doc_id=r.doc_id, supplier=r.sender.replace(' Sales', ''), family=m.group(2).upper(), units=int(m.group(1)),
                       usd_per_unit=int(m.group(3)), valid_until=m.group(4), quote_date=r.date,
                       valid_at_as_of=m.group(4) >= AS_OF))
quotes = pd.DataFrame(quotes)
srcg = sql('select s.family_cd, d.sup_nm, count(*) hubs from sourcing s join dim_supplier d using(sup_id) group by 1,2')
quotes['supplier_sources_family_in_sourcing'] = quotes.apply(lambda r: bool(((srcg.sup_nm == r.supplier) & (srcg.family_cd == r.family)).any()), axis=1)
quotes['family_disrupted_kestrel'] = quotes.family.isin(['FRAME', 'SENSOR'])

# ---------------- save ----------------
stock.to_parquet(OUT / 'q1_usable_stock_site_item.parquet', index=False)
firm.to_parquet(OUT / 'q1_firm_due_lines.parquet', index=False)
amend.to_csv(OUT / 'q1_priority_amendments.csv', index=False)
quotes.to_csv(OUT / 'q1_expedite_quotes.csv', index=False)
rel.drop(columns=['text', 'routine']).to_csv(OUT / 'q1_doc_register.csv', index=False)
summary = dict(
    backend=backend('cuDF'), as_of=AS_OF, need_by=NEED_BY, receipt_cutoff=RECEIPT_CUTOFF,
    stock=dict(by_status=stat.to_dict('records'), usable_ea_total=int(stock.usable_ea.sum()),
               naive_sum_all_status_raw_units=naive_ea, usable_site_items=len(stock)),
    demand=dict(by_status_type=dem_summary.to_dict('records'), firm_due_lines=len(firm), firm_due_units=int(firm.qty_ord.sum()),
                firm_due_site_items=int(firm[['site_id', 'item_id']].drop_duplicates().shape[0]),
                firm_due_by_master_tier=firm_tier.to_dict('records'),
                contract_priority_lines=int(firm.priority_contract.sum()), contract_priority_units=int(firm.loc[firm.priority_contract, 'qty_ord'].sum()),
                rule='status R & type STD & req_dt <= need-by (SOP-114, DOC-03166)'),
    supply=dict(by_source=src.to_dict('records'), by_supplier_family=sup_sum.to_dict('records'),
                arriving_by_cutoff_asn_qty=int(arr.qty_ship.sum()), arriving_by_cutoff_expected=int(arr.qty_expected.sum()),
                arriving_hub_items=len(arr), kestrel_arriving_asn_qty=int(arr[arr.sup_nm.str.startswith('Kestrel')].qty_ship.sum()),
                kestrel_arriving_expected=int(arr[arr.sup_nm.str.startswith('Kestrel')].qty_expected.sum())),
    priority_amendments=amend.to_dict('records'), quotes=quotes.to_dict('records'), checks=checks)
write_json('q1_summary.json', summary)
print(json.dumps(summary, indent=1, default=str)[:6000])
