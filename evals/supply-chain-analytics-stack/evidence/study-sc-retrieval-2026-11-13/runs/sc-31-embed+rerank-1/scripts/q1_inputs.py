# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with?

Builds the governed inputs, applying SOP-114 (DOC-07120) definitions and the supplier documents found by
q1_doc_retrieval.py:
  * usable stock  = inv_snapshot status 10 only, CS converted to EA via dim_item.case_qty, WH- codes mapped
                    to sites via site_alias
  * firm due      = so_line on so_hdr status R and type STD with req_dt <= need-by 2026-11-02
  * expected supply = ASN with eta <= 2026-11-01; quantity from correction KCL-2026-118-R1 (DOC-01483) where
                    present, else formal notice KCL-2026-118 (DOC-05691), else the ASN record
  * priority accounts = dim_customer tier P1 plus contract amendments effective on/before need-by
  * expedite quotes   = parsed with validity checked against as-of 2026-10-26
"""
import re

import pandas as pd

from common import (OUT, AS_OF, ARRIVE_BY, DISRUPTED_SUP, DOCS, NEED_BY, pandas_backend, read, write_csv,
                    write_json)

BACKEND = pandas_backend()
WORDS = {'sensor': 'SENSOR', 'frame': 'FRAME', 'drive': 'DRIVE'}


def doc(name):
    return (DOCS / f'{name}.md').read_text()


def header(t):
    return {'title': t.splitlines()[0].lstrip('# '),
            'from': re.search(r'From: (.*)', t).group(1), 'date': re.search(r'Date: (.*)', t).group(1)}


def main():
    site, item, hub, cust = read('dim_site'), read('dim_item'), read('dim_hub'), read('dim_customer')
    sup = read('dim_supplier')
    checks = {}

    # ---------------- documents ----------------
    notice_t, corr_t = doc('DOC-05691'), doc('DOC-01483')
    notice = pd.DataFrame(re.findall(r'ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+)', notice_t),
                          columns=['asn_id', 'hub_cd', 'item_cd', 'notice_old', 'notice_new'])
    notice = notice.astype({'asn_id': int, 'notice_old': int, 'notice_new': int})
    corr = pd.DataFrame(re.findall(r'ASN (\d+): (\d+) units', corr_t), columns=['asn_id', 'corr_qty']).astype(int)
    checks['notice_rows'] = len(notice)
    checks['correction_rows'] = len(corr)

    quotes = []
    for d in ['DOC-00109', 'DOC-02556', 'DOC-05578']:
        t = doc(d)
        m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})', t)
        h = header(t)
        quotes.append({'doc': d, 'supplier': h['from'].replace(' Sales', ''), 'quote_date': h['date'],
                       'family_cd': WORDS[m.group(2)], 'units': int(m.group(1)), 'usd_per_unit': int(m.group(3)),
                       'valid_until': m.group(4), 'valid_as_of': m.group(4) >= AS_OF})
    quotes = pd.DataFrame(quotes)
    quotes['supplier_in_master'] = quotes.supplier.isin(sup.sup_nm)

    amend = []
    for d in ['DOC-03383', 'DOC-03824', 'DOC-07345', 'DOC-06057']:
        t = doc(d)
        h = header(t)
        name = re.search(r'service terms for (.*)', h['title']).group(1)
        eff = re.search(r'Effective (\d{4}-\d{2}-\d{2})', t).group(1)
        amend.append({'doc': d, 'cust_nm': name, 'signed': h['date'], 'effective': eff,
                      'applies_by_need_by': eff <= NEED_BY})
    amend = pd.DataFrame(amend).merge(cust[['cust_id', 'cust_nm', 'tier_cd']], how='left')
    amend = amend.rename(columns={'tier_cd': 'master_tier_cd'})

    # ---------------- supply ----------------
    asn = read('asn')
    asn = asn.merge(notice[['asn_id', 'hub_cd', 'item_cd', 'notice_old', 'notice_new']], how='left')
    asn = asn.merge(corr, how='left')
    # verify notice rows agree with ASN keys and quantities
    nv = asn[asn.notice_new.notna()].merge(hub[['hub_id', 'hub_cd']], on='hub_cd', suffixes=('', '_n'))
    nv = nv.merge(item[['item_id', 'item_cd']], on='item_cd', suffixes=('', '_n'))
    checks['notice_key_mismatch'] = int(((nv.hub_id != nv.hub_id_n) | (nv.item_id != nv.item_id_n)).sum())
    checks['notice_old_qty_mismatch'] = int((nv.notice_old != nv.qty_ship).sum())
    checks['notice_asn_not_in_table'] = int(len(set(notice.asn_id) - set(asn.asn_id)))
    checks['correction_asn_not_in_notice'] = int(len(set(corr.asn_id) - set(notice.asn_id)))
    checks['notice_supplier_ids'] = sorted(asn.loc[asn.notice_new.notna(), 'sup_id'].unique().tolist())
    asn['qty_expected'] = asn.corr_qty.fillna(asn.notice_new).fillna(asn.qty_ship).astype(int)
    asn['qty_source'] = 'ASN record'
    asn.loc[asn.notice_new.notna(), 'qty_source'] = 'KCL-2026-118 (DOC-05691)'
    asn.loc[asn.corr_qty.notna(), 'qty_source'] = 'KCL-2026-118-R1 (DOC-01483)'
    asn['arrives_in_time'] = asn.eta_dt <= ARRIVE_BY
    asn = asn.merge(item[['item_id', 'family_cd']], how='left')
    write_csv(asn[['asn_id', 'sup_id', 'hub_id', 'item_id', 'family_cd', 'eta_dt', 'arrives_in_time', 'qty_ship',
                   'notice_new', 'corr_qty', 'qty_expected', 'qty_source']], 'q1_asn_expected.csv', BACKEND)
    supply = asn[asn.arrives_in_time].groupby(['hub_id', 'item_id'], as_index=False).agg(
        supply_asn=('qty_ship', 'sum'), supply_expected=('qty_expected', 'sum'),
        kestrel=('sup_id', lambda s: bool((s == DISRUPTED_SUP).any())))

    # ---------------- stock ----------------
    inv = read('inv_snapshot')
    alias = read('site_alias')
    checks['inv_rows'] = len(inv)
    checks['inv_snap_dates'] = sorted(inv.snap_dt.unique().tolist())
    checks['inv_status_counts'] = {int(k): int(v) for k, v in inv.inv_stat_cd.value_counts().items()}
    checks['inv_uom_counts'] = inv.uom_cd.value_counts().to_dict()
    inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
    inv = inv.merge(item[['item_id', 'item_cd', 'case_qty']], how='left')
    checks['inv_unmapped_loc'] = int(inv.site_id.isna().sum())
    checks['inv_unmapped_item'] = int(inv.item_id.isna().sum())
    checks['inv_negative_qty'] = int((inv.qty < 0).sum())
    inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
    held = inv[inv.inv_stat_cd != 10].groupby('inv_stat_cd').qty_ea.sum()
    checks['non_usable_units_by_status_ea'] = {int(k): int(v) for k, v in held.items()}
    usable = inv[(inv.inv_stat_cd == 10) & inv.site_id.notna()]
    checks['usable_units_ea'] = int(usable.qty_ea.sum())
    checks['usable_units_if_cases_misread_as_each'] = int(usable.qty.sum())
    stock = usable.groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'stock'})
    stock = stock.astype({'site_id': int, 'item_id': int})

    # ---------------- firm orders ----------------
    hdr, line = read('so_hdr'), read('so_line')
    so = line.merge(hdr, on='so_id', how='left')
    checks['so_line_orphans'] = int(so.cust_id.isna().sum())
    g = so.groupby(['status_cd', 'ord_type_cd']).qty_ord.sum().astype(int)
    checks['so_units_by_status_type'] = {f'{a}/{b}': int(v) for (a, b), v in g.items()}
    p1 = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(amend.loc[amend.applies_by_need_by, 'cust_id'])
    so['priority'] = so.cust_id.isin(p1)
    firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].copy()
    checks['firm_lines'] = len(firm)
    checks['firm_units'] = int(firm.qty_ord.sum())
    checks['firm_past_due_lines(req_dt<as_of)'] = int((firm.req_dt < AS_OF).sum())
    checks['excluded_units'] = {
        'tentative_P': int(so[(so.status_cd == 'P') & (so.req_dt <= NEED_BY)].qty_ord.sum()),
        'cancelled_C': int(so[(so.status_cd == 'C') & (so.req_dt <= NEED_BY)].qty_ord.sum()),
        'internal_INT_R': int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'INT') & (so.req_dt <= NEED_BY)].qty_ord.sum()),
        'R_STD_after_need_by': int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt > NEED_BY)].qty_ord.sum()),
    }
    firm['qty_priority'] = firm.qty_ord.where(firm.priority, 0)
    fd = firm.groupby(['site_id', 'item_id'], as_index=False).agg(firm_due=('qty_ord', 'sum'),
                                                                 firm_due_priority=('qty_priority', 'sum'))
    pc = firm[firm.priority].groupby('cust_id').qty_ord.sum()
    named = amend[amend.applies_by_need_by].cust_id.tolist()
    checks['amended_accounts_firm_due_units'] = {int(c): int(pc.get(c, 0)) for c in named}
    harbor = amend[~amend.applies_by_need_by].cust_id.tolist()
    checks['not_yet_effective_accounts_firm_due_units'] = {
        int(c): int(firm[firm.cust_id == c].qty_ord.sum()) for c in harbor}
    write_csv(firm[['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'priority']],
              'q1_firm_lines.csv', BACKEND)

    # ---------------- position table (site x item) ----------------
    pos = fd.merge(stock, how='outer').fillna({'firm_due': 0, 'firm_due_priority': 0, 'stock': 0})
    pos = pos.merge(site[['site_id', 'hub_id']], how='left').merge(item[['item_id', 'family_cd']], how='left')
    pos = pos.astype({'firm_due': int, 'firm_due_priority': int, 'stock': int})
    pos['net_need'] = (pos.firm_due - pos.stock).clip(lower=0)
    write_csv(pos, 'q1_site_item_position.csv', BACKEND)
    write_csv(supply, 'q1_hub_item_supply.csv', BACKEND)
    write_csv(quotes, 'q1_expedite_quotes.csv', BACKEND)
    write_csv(amend, 'q1_priority_amendments.csv', BACKEND)

    a = asn[asn.arrives_in_time]
    fam = a.groupby('family_cd').agg(asn=('qty_ship', 'sum'), expected=('qty_expected', 'sum'))
    ks = a[a.sup_id == DISRUPTED_SUP]
    summary = {
        'backend': BACKEND,
        'as_of': AS_OF, 'need_by': NEED_BY, 'arrive_by': ARRIVE_BY,
        'documents_relied_on': {
            'DOC-07120': header(doc('DOC-07120')) | {'role': 'definitions (SOP-114): usable stock, firm demand, current plan, ASN vs notice authority'},
            'DOC-05691': header(notice_t) | {'role': 'binding formal supplier notice, 13,500 ASN revisions'},
            'DOC-01483': header(corr_t) | {'role': 'later correction (supersedes notice for 750 HUB-CE-18 ASNs)'},
            'DOC-04076': header(doc('DOC-04076')) | {'role': 'informal heads-up email; superseded by formal notice, not used for quantities'},
            'DOC-03093': header(doc('DOC-03093')) | {'role': 'carrier (Kestral Logistics) surcharge, not supplier Kestrel; no quantity impact'},
        },
        'checks': checks,
        'stock_usable_units': int(pos.stock.sum()),
        'firm_due_units': int(pos.firm_due.sum()),
        'firm_due_priority_units': int(pos.firm_due_priority.sum()),
        'net_need_units(firm minus stock, per site-item, floor 0)': int(pos.net_need.sum()),
        'supply_in_time': {'asn_record_units': int(a.qty_ship.sum()), 'expected_units_after_notices': int(a.qty_expected.sum()),
                           'asn_count': int(len(a)), 'asn_after_arrive_by_excluded': int((~asn.arrives_in_time).sum()),
                           'excluded_late_units': int(asn.loc[~asn.arrives_in_time, 'qty_ship'].sum())},
        'kestrel_in_time': {'asn_count': int(len(ks)), 'asn_units': int(ks.qty_ship.sum()), 'expected_units': int(ks.qty_expected.sum()),
                            'revised_asns': int(ks.notice_new.notna().sum()),
                            'unrevised_asns(hubs 19-30, no notice line)': int(ks.notice_new.isna().sum()),
                            'by_source': ks.groupby('qty_source').agg(n=('asn_id', 'size'), asn=('qty_ship', 'sum'), expected=('qty_expected', 'sum')).astype(int).to_dict('index')},
        'supply_by_family': fam.astype(int).to_dict('index'),
        'expedite_quotes': quotes.to_dict('records'),
        'priority_amendments': amend.to_dict('records'),
        'priority_customers_total': len(p1),
    }
    write_json('q1_inputs_summary.json', summary)
    print({k: summary[k] for k in ['stock_usable_units', 'firm_due_units', 'firm_due_priority_units', 'supply_in_time', 'kestrel_in_time']})
    print(checks)


if __name__ == '__main__':
    main()
