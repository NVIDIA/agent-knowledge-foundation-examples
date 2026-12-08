# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Usable stock, firm due orders, expected supply, supplier updates.
Rules come from SOP-114 (DOC-03166). Supplier quantities from formal notice KCL-2026-118 (DOC-04067) and its
correction KCL-2026-118-R1 (DOC-05188). Contract priority from Commercial Contracts amendments."""
import re
import pandas as pd
from common import *

BK = backend('df')
docs_used = {}

# ---------- documents: classify the non-routine corpus ----------
routine = re.compile(r'^Routine .* Mentions \w+ volumes in passing\.$')
doc_index = []
for p in sorted(DOCS.glob('*.md')):
    lines = p.read_text().splitlines()
    title = lines[0].lstrip('# ').strip()
    frm = lines[2].replace('From:', '').strip()
    dt = lines[3].replace('Date:', '').strip()
    body = '\n'.join(lines[5:])
    is_routine = bool(routine.match(body.strip()))
    doc_index.append(dict(doc=p.stem, title=title, sender=frm, date=dt, routine=is_routine, n_lines=len(lines)))
doc_index = pd.DataFrame(doc_index)
relevant = doc_index[~doc_index.routine].copy()
print(relevant[['doc', 'title', 'sender', 'date']].to_string())

# ---------- master data ----------
site = read('dim_site'); hub = read('dim_hub'); item = read('dim_item'); alias = read('site_alias')
cust = read('dim_customer'); sup = read('dim_supplier'); src = read('sourcing')

# ---------- usable stock (SOP-114: status 10 only; CS -> EA via case_qty; WH- code -> site via site_alias) ----------
inv = read('inv_snapshot')
assert inv.snap_dt.nunique() == 1 and inv.snap_dt.iloc[0] == AS_OF
inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
unmapped_loc = int(inv.site_id.isna().sum())
inv = inv.merge(item[['item_id', 'item_cd', 'case_qty']], on='item_cd', how='left')
unmapped_item = int(inv.item_id.isna().sum())
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
inv_summary = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = inv[inv.inv_stat_cd == 10].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'usable_ea'})
stock[['site_id', 'item_id']] = stock[['site_id', 'item_id']].astype(int)
naive_usable = int(inv[inv.inv_stat_cd == 10].qty.sum())  # wrong: ignores case conversion
naive_all = int(inv.qty.sum())

# ---------- contract priority (amendments) ----------
amend = []
for d in relevant[relevant.title.str.startswith('Amendment')].doc:
    txt = (DOCS / f'{d}.md').read_text()
    m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one account', txt)
    amend.append(dict(doc=d, effective=m.group(1), cust_nm=m.group(2), doc_date=re.search(r'Date: (\S+)', txt).group(1)))
amend = pd.DataFrame(amend).merge(cust, on='cust_nm', how='left')
amend['in_force_by_need_by'] = amend.effective <= NEED_BY
p1_amended = set(amend[amend.in_force_by_need_by].cust_id)
cust['priority'] = (cust.tier_cd == 'P1') | cust.cust_id.isin(p1_amended)
cust['priority_source'] = 'none'
cust.loc[cust.tier_cd == 'P1', 'priority_source'] = 'dim_customer.tier_cd=P1'
cust.loc[cust.cust_id.isin(p1_amended), 'priority_source'] = 'contract amendment'

# ---------- firm due orders (SOP-114: hdr status R + type STD, req_dt <= need-by) ----------
hdr = read('so_hdr'); line = read('so_line')
so = line.merge(hdr, on='so_id', how='left').merge(cust[['cust_id', 'priority', 'priority_source', 'tier_cd']], on='cust_id', how='left')
so['due'] = so.req_dt <= NEED_BY
so['class'] = 'other'
so.loc[(so.status_cd == 'R') & (so.ord_type_cd == 'STD'), 'class'] = 'firm'
so.loc[(so.status_cd == 'P') & (so.ord_type_cd == 'STD'), 'class'] = 'tentative'
so.loc[so.ord_type_cd == 'INT', 'class'] = 'internal_transfer'
so.loc[so.status_cd == 'C', 'class'] = 'cancelled'
so_summary = so.groupby(['class', 'due']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = so[(so['class'] == 'firm') & so.due].copy()
firm.assign(backend=BK).to_csv(OUT / 'q1_firm_due_lines.csv', index=False)
firm_si = firm.groupby(['site_id', 'item_id']).apply(
    lambda g: pd.Series({'firm_due': g.qty_ord.sum(), 'firm_due_priority': g.qty_ord[g.priority].sum()}), include_groups=False).reset_index()

# ---------- supply: ASN + formal notice + correction ----------
asn = read('asn')
notice_txt = (DOCS / 'DOC-04067.md').read_text()
rev = pd.DataFrame([dict(asn_id=int(a), hub_cd=h, item_cd=i, notice_orig=int(o), notice_qty=int(n))
                    for a, h, i, o, n in re.findall(r'- ASN (\d+) \((\S+), item (\S+)\): (\d+) -> (\d+) units', notice_txt)])
corr_txt = (DOCS / 'DOC-05188.md').read_text()
corr = pd.DataFrame([dict(asn_id=int(a), corr_qty=int(n)) for a, n in re.findall(r'- ASN (\d+): (\d+) units', corr_txt)])
a = asn.merge(hub, on='hub_id').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id')
a = a.merge(rev, on='asn_id', how='left', suffixes=('', '_n')).merge(corr, on='asn_id', how='left')
checks = {
    'notice_rows': len(rev), 'correction_rows': len(corr),
    'notice_asn_not_in_table': int((~rev.asn_id.isin(asn.asn_id)).sum()),
    'correction_asn_not_in_notice': int((~corr.asn_id.isin(rev.asn_id)).sum()),
    'notice_hub_item_mismatch': int(((a.hub_cd_n.notna()) & ((a.hub_cd_n != a.hub_cd) | (a.item_cd_n != a.item_cd))).sum()),
    'notice_orig_qty_mismatch': int(((a.notice_orig.notna()) & (a.notice_orig != a.qty_ship)).sum()),
    'notice_rows_not_kestrel': int((a.notice_qty.notna() & (a.sup_id != 1)).sum()),
    'correction_hubs': sorted(a[a.corr_qty.notna()].hub_cd.unique().tolist()),
}
a['qty_expected'] = a.corr_qty.fillna(a.notice_qty).fillna(a.qty_ship).astype(int)
a['qty_source'] = 'asn'
a.loc[a.notice_qty.notna(), 'qty_source'] = 'KCL-2026-118 (DOC-04067)'
a.loc[a.corr_qty.notna(), 'qty_source'] = 'KCL-2026-118-R1 (DOC-05188)'
a['arrives_in_window'] = a.eta_dt <= RECEIPT_CUTOFF
kestrel_unlisted = a[(a.sup_id == 1) & a.notice_qty.isna()]
checks['kestrel_asn_not_in_notice'] = len(kestrel_unlisted)
checks['kestrel_asn_not_in_notice_eta_range'] = [kestrel_unlisted.eta_dt.min(), kestrel_unlisted.eta_dt.max()] if len(kestrel_unlisted) else None
checks['kestrel_asn_not_in_notice_in_window'] = int(kestrel_unlisted.arrives_in_window.sum())
checks['notice_rows_in_window'] = int((a.notice_qty.notna() & a.arrives_in_window).sum())
a['cut_ratio'] = a.qty_expected / a.qty_ship
a.drop(columns=['hub_cd_n', 'item_cd_n']).assign(backend=BK).to_csv(OUT / 'q1_asn_expected.csv', index=False)

win = a[a.arrives_in_window]
supply = win.groupby(['hub_id', 'item_id'], as_index=False).agg(asn_qty=('qty_ship', 'sum'), expected_qty=('qty_expected', 'sum'))
supply.assign(backend=BK).to_csv(OUT / 'q1_supply_hub_item.csv', index=False)
sup_fam = win.groupby(['family_cd', 'sup_id', 'qty_source']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), expected_qty=('qty_expected', 'sum')).reset_index()
corr_hub = a[(a.hub_cd == 'HUB-CE-18') & a.arrives_in_window & (a.sup_id == 1)]
corr_effect = dict(asn_qty=int(corr_hub.qty_ship.sum()), notice_qty=int(corr_hub.notice_qty.sum()), expected_after_correction=int(corr_hub.qty_expected.sum()))

# ---------- expedite quotes ----------
quotes = []
for d in relevant[relevant.title.str.startswith('Expedite')].doc:
    txt = (DOCS / f'{d}.md').read_text()
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})', txt)
    q = dict(doc=d, sender=re.search(r'From: (.+)', txt).group(1).replace(' Sales', ''), quote_date=re.search(r'Date: (\S+)', txt).group(1),
             units=int(m.group(1)), family=m.group(2).upper(), usd_per_unit=int(m.group(3)), valid_until=m.group(4))
    q['valid_as_of'] = q['valid_until'] >= AS_OF
    quotes.append(q)
quotes = pd.DataFrame(quotes)

# ---------- master site/item frame of everything ----------
base = stock.merge(firm_si, on=['site_id', 'item_id'], how='outer').fillna(0)
base = base.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
base.assign(backend=BK).to_csv(OUT / 'q1_site_item_position.csv', index=False)
cust[['cust_id', 'cust_nm', 'tier_cd', 'priority', 'priority_source']].assign(backend=BK).to_csv(OUT / 'q1_customer_priority.csv', index=False)

res = dict(
    backend=BK,
    as_of=AS_OF, receipt_cutoff=RECEIPT_CUTOFF, need_by=NEED_BY,
    source_hashes={'warehouse.sqlite': sha(DATA / 'warehouse.sqlite')},
    nonroutine_docs=relevant[['doc', 'title', 'sender', 'date']].to_dict('records'),
    routine_docs=int(doc_index.routine.sum()),
    inventory=dict(rows=len(inv), unmapped_loc=unmapped_loc, unmapped_item=unmapped_item, by_status_uom=inv_summary.to_dict('records'),
                   usable_ea=int(stock.usable_ea.sum()), usable_site_items=len(stock),
                   naive_status10_without_case_conversion=naive_usable, naive_all_status_raw=naive_all),
    orders=dict(by_class=so_summary.to_dict('records'), firm_due_lines=len(firm), firm_due_units=int(firm.qty_ord.sum()),
                firm_due_priority_units=int(firm.qty_ord[firm.priority].sum()),
                firm_due_priority_by_source=firm[firm.priority].groupby('priority_source').qty_ord.sum().to_dict(),
                firm_due_amended_customers=firm[firm.cust_id.isin(p1_amended)].groupby('cust_id').qty_ord.sum().to_dict(),
                firm_due_site_items=len(firm_si), past_due_lines=int((firm.req_dt < AS_OF).sum())),
    contract_amendments=amend.to_dict('records'),
    supply=dict(asn_rows=len(asn), asn_in_window=int(a.arrives_in_window.sum()), asn_qty_in_window=int(win.qty_ship.sum()),
                expected_qty_in_window=int(win.qty_expected.sum()), asn_qty_after_window=int(a[~a.arrives_in_window].qty_ship.sum()),
                by_family_supplier_source=sup_fam.to_dict('records'), hub_ce18_kestrel=corr_effect, checks=checks,
                kestrel_cut_ratio_in_window=float(win[win.sup_id == 1].qty_expected.sum() / win[win.sup_id == 1].qty_ship.sum())),
    sourcing=dict(rows=len(src), kestrel_families=sorted(src[src.sup_id == 1].family_cd.unique().tolist()),
                  kestrel_hubs=int(src[src.sup_id == 1].hub_id.nunique()), all_shares_100=bool((src.share_pct == 100).all())),
    quotes=quotes.to_dict('records'),
    forecast_note='fcst_weekly model_cd=BASE weeks 2026-11-02..2026-11-23: advisory only, not firm demand',
)
dump(res, 'q1_inputs.json')
print(json.dumps({k: v for k, v in res.items() if k not in ('nonroutine_docs',)}, indent=1, default=str)[:6000])
