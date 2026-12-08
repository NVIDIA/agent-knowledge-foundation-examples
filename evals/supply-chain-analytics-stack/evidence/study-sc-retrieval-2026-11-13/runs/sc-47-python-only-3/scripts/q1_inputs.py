# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Build clean, keyed input tables and a document register.

Definitions follow SOP-114 (DOC-06788): usable = status 10 only; CS -> EA via dim_item.case_qty; WH- codes via
site_alias; firm = so_hdr status R and type STD with req_dt <= need-by; current plan = highest REL version;
ASNs are not updated for supplier revisions -> formal supplier notices govern quantities.
"""
import re
from collections import Counter

import pandas as pd

from common import (AS_OF, DISRUPTED_SUPPLIER, DOCS, NEED_BY, OUT, RECEIPT_CUTOFF, backend, con, parse_notice, q,
                    write_json)

c = con()
site = q('select * from dim_site', c)
hub = q('select * from dim_hub', c)
item = q('select * from dim_item', c)
cust = q('select * from dim_customer', c)
alias = q('select * from site_alias', c)

# ---------------- document register ----------------
docs = []
for p in sorted(DOCS.glob('*.md')):
    lines = p.read_text().splitlines()
    title = lines[0].lstrip('# ').strip()
    frm = next((l[6:] for l in lines if l.startswith('From: ')), None)
    dt = next((l[6:] for l in lines if l.startswith('Date: ')), None)
    body = ' '.join(lines[5:7])
    docs.append(dict(doc=p.stem, title=title, sender=frm, date=dt, routine=body.startswith('Routine'), lines=len(lines)))
docs = pd.DataFrame(docs)
docs['kind'] = docs.title.str.replace(r' #\d+$', '', regex=True)
substantive = docs[~docs.routine].copy()
# authority / validity assessment (manual reading of each substantive document, encoded here)
assess = {
    'Formal notice KCL-2026-118: revised shipment quantities': ('supplier formal notice (binding for planning)', 'USED: governs Kestrel ASN quantities (SOP-114)'),
    'Correction KCL-2026-118-R1': ('supplier formal correction, later date (2026-10-25)', 'USED: supersedes KCL-2026-118 for HUB-CE-18 ASNs listed; other revisions stand'),
    'Re: next week volumes': ('informal email from an individual', 'NOT USED for quantities: "roughly a third", superseded by formal notice'),
    'SOP-114 Replenishment data definitions': ('approved SOP (Planning Excellence)', 'USED: data definitions'),
    'Fuel surcharge update': ('carrier notice (Kestral Logistics, a carrier; not the supplier Kestrel)', 'NOT RELEVANT to quantities (cost only)'),
    'Expedite quotation for sensor units': ('supplier quotation', 'INVALID: expired 2026-10-25 (before as-of 2026-10-26)'),
    'Expedite quotation for frame units': ('supplier quotation', 'VALID until 2026-11-05; supplier not in sourcing table for FRAME (qualification to confirm)'),
    'Expedite quotation for drive units': ('supplier quotation', 'VALID until 2026-11-05; DRIVE is not supplied by the disrupted supplier'),
    'Amendment: service terms for Harbor Health 1313': ('contract amendment', 'NOT YET EFFECTIVE: effective 2026-12-02, after need-by'),
}
def _assess(t):
    if t in assess:
        return assess[t]
    if t.startswith('Amendment: service terms'):
        return ('contract amendment (Commercial Contracts)', 'USED: priority-one effective 2026-10-24 (before need-by)')
    return ('routine', 'not decision-relevant')
substantive[['authority', 'use']] = substantive.title.apply(lambda t: pd.Series(_assess(t)))
substantive.to_csv(OUT / 'q1_doc_register.csv', index=False)
kind_counts = docs[docs.routine].kind.value_counts().to_dict()

# ---------------- usable stock ----------------
inv = q('select * from inv_snapshot', c)
inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
unmapped_inv = int(inv.site_id.isna().sum())
inv = inv.merge(item[['item_id', 'item_cd', 'case_qty', 'family_cd']], on='item_cd', how='left')
unmapped_item = int(inv.item_id.isna().sum())
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
status_ea = inv.assign(s=inv.inv_stat_cd.astype(int)).groupby('s').qty_ea.sum().to_dict()
raw_by_uom = inv.groupby('uom_cd').qty.sum().to_dict()
stock = (inv[inv.inv_stat_cd.astype(int) == 10].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum()
         .rename(columns={'qty_ea': 'usable_ea'}))
stock['site_id'] = stock.site_id.astype(int)
stock.to_parquet(OUT / 'q1_usable_stock.parquet', index=False)
naive_stock = int(inv.qty.sum())  # wrong: all statuses and CS counted as EA, for contrast

# ---------------- priority customers (contracts) ----------------
amend = substantive[substantive.title.str.startswith('Amendment')]
prio_rows = []
for _, d in amend.iterrows():
    text = (DOCS / f'{d.doc}.md').read_text()
    name = re.search(r'service terms for (.+)$', d.title)[1]
    eff = re.search(r'Effective (\d{4}-\d{2}-\d{2})', text)[1]
    cid = cust.loc[cust.cust_nm == name, 'cust_id']
    prio_rows.append(dict(doc=d.doc, cust_nm=name, cust_id=int(cid.iloc[0]) if len(cid) else None, effective=eff,
                          in_effect_by_need_by=eff <= NEED_BY,
                          master_tier=cust.loc[cust.cust_nm == name, 'tier_cd'].iloc[0] if len(cid) else None))
prio = pd.DataFrame(prio_rows)
prio.to_csv(OUT / 'q1_priority_customers.csv', index=False)
prio_ids = set(prio.loc[prio.in_effect_by_need_by, 'cust_id'])

# ---------------- firm demand ----------------
so = q('select l.*, h.cust_id, h.site_id, h.ord_dt, h.status_cd, h.ord_type_cd from so_line l join so_hdr h using(so_id)', c)
so_mix = so.groupby(['status_cd', 'ord_type_cd']).qty_ord.agg(['size', 'sum']).reset_index()
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].copy()
firm['contract_priority'] = firm.cust_id.isin(prio_ids)
firm = firm.merge(cust[['cust_id', 'tier_cd']], on='cust_id', how='left')
firm['past_due'] = firm.req_dt < AS_OF
firm.to_parquet(OUT / 'q1_firm_lines.parquet', index=False)
firm_si = (firm.groupby(['site_id', 'item_id'])
           .agg(firm_ea=('qty_ord', 'sum'),
                firm_prio_ea=('qty_ord', lambda s: s[firm.loc[s.index, 'contract_priority']].sum()))
           .reset_index())
firm_si.to_parquet(OUT / 'q1_firm_due.parquet', index=False)
tentative_due = int(so[(so.status_cd == 'P') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].qty_ord.sum())
later_firm = int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt > NEED_BY)].qty_ord.sum())
home_mismatch = int((so.merge(cust[['cust_id', 'home_site_id']], on='cust_id').eval('site_id != home_site_id')).sum())

# ---------------- expected supply: ASN revised by formal notices ----------------
asn = q('select * from asn', c)
n1 = parse_notice(DOCS / 'DOC-06881.md')
r1 = parse_notice(DOCS / 'DOC-02853.md')
chk = n1.merge(asn, on='asn_id', how='left').merge(hub[['hub_id', 'hub_cd']], on='hub_id', how='left', suffixes=('', '_db'))
chk = chk.merge(item[['item_id', 'item_cd']], on='item_id', how='left', suffixes=('', '_db'))
notice_checks = dict(
    notice_rows=len(n1), notice_unique=int(n1.asn_id.nunique()), r1_rows=len(r1), r1_unique=int(r1.asn_id.nunique()),
    notice_asn_found=int(chk.qty_ship.notna().sum()),
    notice_from_qty_matches_asn=int((chk.qty_from == chk.qty_ship).sum()),
    notice_hub_matches=int((chk.hub_cd == chk.hub_cd_db).sum()),
    notice_item_matches=int((chk.item_cd == chk.item_cd_db).sum()),
    notice_supplier_is_kestrel=int((chk.sup_id == DISRUPTED_SUPPLIER).sum()),
    r1_asn_in_notice=int(r1.asn_id.isin(n1.asn_id).sum()),
    r1_hubs=sorted(asn[asn.asn_id.isin(r1.asn_id)].hub_id.map(hub.set_index('hub_id').hub_cd).unique().tolist()),
    notice_eta_range=[chk.eta_dt.min(), chk.eta_dt.max()],
)
asn = asn.merge(n1[['asn_id', 'qty_to']].rename(columns={'qty_to': 'qty_notice'}), on='asn_id', how='left')
asn = asn.merge(r1[['asn_id', 'qty_to']].rename(columns={'qty_to': 'qty_r1'}), on='asn_id', how='left')
asn['qty_rev'] = asn.qty_r1.fillna(asn.qty_notice).fillna(asn.qty_ship).astype(int)
asn['rev_source'] = (asn.qty_r1.notna().map({True: 'KCL-2026-118-R1 (DOC-02853)', False: ''})
                     .where(asn.qty_r1.notna(), asn.qty_notice.notna().map({True: 'KCL-2026-118 (DOC-06881)', False: 'asn table'})))
asn['by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
asn = asn.merge(item[['item_id', 'family_cd']], on='item_id')
asn.to_parquet(OUT / 'q1_supply_asn.parquet', index=False)
kes = asn[asn.sup_id == DISRUPTED_SUPPLIER]
kes_unrevised = kes[kes.rev_source == 'asn table']
supply_summary = (asn.groupby(['by_cutoff', 'family_cd']).agg(asn_ea=('qty_ship', 'sum'), revised_ea=('qty_rev', 'sum'))
                  .reset_index())
supply_summary['cut_ea'] = supply_summary.asn_ea - supply_summary.revised_ea
supply_summary.to_csv(OUT / 'q1_supply_by_family.csv', index=False)

# forecast (advisory) and plans
fc = q("select wk_start, model_cd, count(*) n, sum(qty_fcst) q from fcst_weekly group by 1,2", c)
plans = q('select * from alloc_plan', c)
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]

summary = dict(
    backend=backend(),
    as_of=AS_OF, need_by=NEED_BY, receipt_cutoff=RECEIPT_CUTOFF,
    documents=dict(total=len(docs), routine=int(docs.routine.sum()), routine_kinds=kind_counts,
                   substantive=substantive[['doc', 'title', 'sender', 'date', 'authority', 'use']].to_dict('records')),
    stock=dict(snapshot_dates=inv.snap_dt.unique().tolist(), raw_qty_by_uom=raw_by_uom, ea_by_status=status_ea,
               usable_ea=int(stock.usable_ea.sum()), naive_sum_all_status_mixed_uom=naive_stock,
               unmapped_locations=unmapped_inv, unmapped_items=unmapped_item, usable_site_items=len(stock)),
    demand=dict(order_mix=so_mix.to_dict('records'), firm_due_lines=len(firm), firm_due_ea=int(firm.qty_ord.sum()),
                firm_due_past_due_ea=int(firm[firm.past_due].qty_ord.sum()),
                firm_due_contract_priority_ea=int(firm[firm.contract_priority].qty_ord.sum()),
                firm_due_contract_priority_lines=int(firm.contract_priority.sum()),
                firm_due_master_tier_P1_ea=int(firm[firm.tier_cd == 'P1'].qty_ord.sum()),
                tentative_P_due_ea_excluded=tentative_due, firm_after_need_by_ea=later_firm,
                order_site_differs_from_customer_home_site=home_mismatch),
    priority_customers=prio.to_dict('records'),
    supply=dict(asn_rows=len(asn), asn_ea=int(asn.qty_ship.sum()),
                by_cutoff_asn_ea=int(asn[asn.by_cutoff].qty_ship.sum()), by_cutoff_revised_ea=int(asn[asn.by_cutoff].qty_rev.sum()),
                kestrel_by_cutoff_asn_ea=int(kes[kes.by_cutoff].qty_ship.sum()),
                kestrel_by_cutoff_revised_ea=int(kes[kes.by_cutoff].qty_rev.sum()),
                kestrel_asn_rows=len(kes), kestrel_unrevised_rows=len(kes_unrevised),
                kestrel_unrevised_by_cutoff_rows=int(kes_unrevised.by_cutoff.sum()),
                kestrel_unrevised_eta_range=[kes_unrevised.eta_dt.min(), kes_unrevised.eta_dt.max()],
                kestrel_unrevised_hubs=int(kes_unrevised.hub_id.nunique()),
                asn_statuses=asn.status_cd.unique().tolist(), notice_checks=notice_checks),
    forecast=dict(rows=fc.to_dict('records'), note='advisory BASE model; no backtest history of this model in the source'),
    plans=plans.to_dict('records'), current_plan=dict(plan_id=int(cur.plan_id), version=int(cur.version)),
)
write_json('q1_summary.json', summary)
print(pd.Series({k: v for k, v in summary['supply'].items() if not isinstance(v, (dict, list))}))
print(notice_checks)
print(summary['stock'])
print({k: v for k, v in summary['demand'].items() if k != 'order_mix'})
print(prio)
print(supply_summary)
