# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Usable stock, firm due orders, expected supply (ASN + supplier notices),
priority contracts. Definitions follow SOP-114 (DOC-06788)."""
import re

import pandas as pd

from common import (AS_OF, DISRUPTED_SUP, DOCS, NEED_BY, OUT, RECEIPT_CUTOFF, backend, read, write_json)


def parse_notices():
    n = DOCS.joinpath('DOC-06881.md').read_text()
    rows = re.findall(r'^- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units$', n, re.M)
    notice = pd.DataFrame(rows, columns=['asn_id', 'hub_cd', 'item_cd', 'qty_from', 'qty_notice'])
    for c in ['asn_id', 'qty_from', 'qty_notice']:
        notice[c] = notice[c].astype('int64')
    c = DOCS.joinpath('DOC-02853.md').read_text()
    corr = pd.DataFrame(re.findall(r'^- ASN (\d+): (\d+) units$', c, re.M), columns=['asn_id', 'qty_correction']).astype('int64')
    n_lines = len(re.findall(r'^- ASN', n, re.M)); c_lines = len(re.findall(r'^- ASN', c, re.M))
    assert n_lines == len(notice) and c_lines == len(corr), 'unparsed notice lines'
    return notice, corr


def main():
    site, alias, item, hub = read('dim_site'), read('site_alias'), read('dim_item'), read('dim_hub')
    cust, sup = read('dim_customer'), read('dim_supplier')
    rep = {'backend': backend(), 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
           'definitions_source': 'DOC-06788 SOP-114 (Planning Excellence, 2026-04-09)'}

    # ---------- usable stock ----------
    inv = read('inv_snapshot')
    inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
    inv = inv.merge(item[['item_id', 'item_cd', 'case_qty', 'family_cd']], on='item_cd', how='left')
    assert inv.site_id.notna().all() and inv.item_id.notna().all()
    inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
    by_stat = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum'))
    rep['inventory'] = {'snapshot_dates': sorted(inv.snap_dt.unique().tolist()),
                        'by_status_uom': {f'{s}/{u}': {k: int(v) for k, v in r.items()} for (s, u), r in by_stat.iterrows()},
                        'usable_ea_total': int(inv.loc[inv.inv_stat_cd == 10, 'qty_ea'].sum()),
                        'naive_status10_sum_without_case_conversion': int(inv.loc[inv.inv_stat_cd == 10, 'qty'].sum()),
                        'naive_all_status_sum': int(inv.qty.sum())}
    stock = (inv[inv.inv_stat_cd == 10].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum()
             .rename(columns={'qty_ea': 'usable_ea'}))
    stock.to_parquet(OUT / 'q1_usable_stock.parquet', index=False)

    # ---------- firm demand ----------
    hdr, lin = read('so_hdr'), read('so_line')
    so = lin.merge(hdr, on='so_id', how='left')
    assert so.status_cd.notna().all()
    amend = pd.DataFrame([  # contract amendments (Commercial Contracts) retrieved in q1_retrieve_docs
        (137, 'Harbor Retail 137', '2026-10-24', 'DOC-01407'), (2445, 'Ember Retail 2445', '2026-10-24', 'DOC-01685'),
        (1640, 'Ember Labs 1640', '2026-10-24', 'DOC-04571'), (1313, 'Harbor Health 1313', '2026-12-02', 'DOC-02553')],
        columns=['cust_id', 'cust_nm_doc', 'effective', 'doc'])
    amend = amend.merge(cust, on='cust_id', how='left')
    assert (amend.cust_nm == amend.cust_nm_doc).all()
    amend['in_force_by_need_by'] = amend.effective <= NEED_BY
    contract_p1 = set(amend.loc[amend.in_force_by_need_by, 'cust_id'])
    master_p1 = set(cust.loc[cust.tier_cd == 'P1', 'cust_id'])
    so['due'] = so.req_dt <= NEED_BY
    so['past_due'] = so.req_dt < AS_OF
    so['contract_priority'] = so.cust_id.isin(contract_p1)
    so['master_p1'] = so.cust_id.isin(master_p1)
    so['priority'] = so.contract_priority | so.master_p1
    mix = so.groupby(['status_cd', 'ord_type_cd', 'due']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
    rep['orders'] = {'by_status_type_due': mix.to_dict('records')}
    firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & so.due]
    firm.to_parquet(OUT / 'q1_firm_lines.parquet', index=False)
    fd = firm.groupby(['site_id', 'item_id']).agg(
        firm_due=('qty_ord', 'sum'),
        firm_due_priority=('qty_ord', lambda s: int(s[firm.loc[s.index, 'priority']].sum())),
        firm_due_contract=('qty_ord', lambda s: int(s[firm.loc[s.index, 'contract_priority']].sum())),
        firm_past_due=('qty_ord', lambda s: int(s[firm.loc[s.index, 'past_due']].sum()))).reset_index()
    fd.to_parquet(OUT / 'q1_firm_due.parquet', index=False)
    tent = so[(so.status_cd == 'P') & (so.ord_type_cd == 'STD') & so.due]
    rep['firm_demand'] = {'lines': len(firm), 'units': int(firm.qty_ord.sum()), 'site_items': len(fd),
                          'sites': int(fd.site_id.nunique()), 'past_due_units_included': int(firm[firm.past_due].qty_ord.sum()),
                          'priority_units_master_or_contract': int(firm[firm.priority].qty_ord.sum()),
                          'contract_amendment_units': int(firm[firm.contract_priority].qty_ord.sum()),
                          'tentative_P_STD_due_units_excluded': int(tent.qty_ord.sum()),
                          'internal_INT_R_due_units_excluded': int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'INT') & so.due].qty_ord.sum()),
                          'order_site_differs_from_customer_home_site_lines': int((firm.site_id != firm.merge(cust, on='cust_id', how='left').home_site_id.values).sum())}
    rep['priority_customers'] = {
        'contract_amendments': amend[['cust_id', 'cust_nm', 'tier_cd', 'effective', 'doc', 'in_force_by_need_by']].to_dict('records'),
        'master_tier_P1_customers': len(master_p1),
        'contract_customers_firm_due': firm[firm.contract_priority].groupby(['cust_id', 'site_id', 'item_id']).qty_ord.sum().reset_index().to_dict('records')}

    # ---------- expected supply ----------
    asn = read('asn').merge(hub, on='hub_id').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id')
    notice, corr = parse_notices()
    chk = notice.merge(asn[['asn_id', 'hub_cd', 'item_cd', 'qty_ship', 'sup_id', 'eta_dt']], on='asn_id', how='left',
                       suffixes=('', '_asn'))
    rep['notice_reconciliation'] = {
        'notice_lines': len(notice), 'correction_lines': len(corr),
        'notice_asn_found': int(chk.qty_ship.notna().sum()),
        'notice_hub_item_match': int(((chk.hub_cd == chk.hub_cd_asn) & (chk.item_cd == chk.item_cd_asn)).sum()),
        'notice_from_qty_equals_asn_qty': int((chk.qty_from == chk.qty_ship).sum()),
        'notice_all_supplier_kestrel': bool((chk.sup_id == DISRUPTED_SUP).all()),
        'correction_asns_in_notice': int(corr.asn_id.isin(notice.asn_id).sum()),
        'correction_hubs': sorted(asn[asn.asn_id.isin(corr.asn_id)].hub_cd.unique().tolist()),
        'notice_hubs': sorted(chk.hub_cd.unique().tolist()),
        'notice_cut_ratio': round(float(notice.qty_notice.sum() / notice.qty_from.sum()), 4)}
    asn = asn.merge(notice[['asn_id', 'qty_notice']], on='asn_id', how='left').merge(corr, on='asn_id', how='left')
    asn['qty_expected'] = asn.qty_correction.fillna(asn.qty_notice).fillna(asn.qty_ship).astype('int64')
    asn['qty_source'] = 'ASN table (no supplier revision)'
    asn.loc[asn.qty_notice.notna(), 'qty_source'] = 'DOC-06881 formal notice KCL-2026-118'
    asn.loc[asn.qty_correction.notna(), 'qty_source'] = 'DOC-02853 correction KCL-2026-118-R1'
    asn['arrives_in_window'] = asn.eta_dt <= RECEIPT_CUTOFF
    asn['kestrel_unrevised'] = (asn.sup_id == DISRUPTED_SUP) & asn.qty_notice.isna()
    asn.to_parquet(OUT / 'q1_supply_asn.parquet', index=False)
    s = asn.groupby(['arrives_in_window', 'sup_id', 'qty_source']).agg(asns=('asn_id', 'size'), qty_asn=('qty_ship', 'sum'),
                                                                         qty_expected=('qty_expected', 'sum')).reset_index()
    w = asn[asn.arrives_in_window]
    rep['supply'] = {
        'by_window_supplier_source': s.merge(sup, on='sup_id').to_dict('records'),
        'in_window_asn_units': int(w.qty_ship.sum()), 'in_window_expected_units': int(w.qty_expected.sum()),
        'in_window_kestrel_asn_units': int(w[w.sup_id == 1].qty_ship.sum()),
        'in_window_kestrel_expected_units': int(w[w.sup_id == 1].qty_expected.sum()),
        'in_window_kestrel_unrevised_hubs_19_30_units': int(w[w.kestrel_unrevised].qty_expected.sum()),
        'after_window_units_excluded': int(asn[~asn.arrives_in_window].qty_ship.sum()),
        'by_family_in_window': w.groupby('family_cd')[['qty_ship', 'qty_expected']].sum().astype(int).to_dict('index')}
    rep['documents_used'] = {
        'DOC-06881': 'Kestrel formal notice KCL-2026-118, 2026-10-24: binding revised quantities, 13,500 ASNs at hubs 1-18',
        'DOC-02853': 'Kestrel correction KCL-2026-118-R1, 2026-10-25: supersedes notice for 750 HUB-CE-18 ASNs; others stand',
        'DOC-05746': 'informal email from a Kestrel employee, 2026-10-22: "short roughly a third on frames and sensors"; not binding, superseded in detail by the formal notice; used only for the downside scenario',
        'DOC-06788': 'SOP-114 data definitions (stock status 10, CS->EA, alias map, firm demand R+STD, REL plan, notices govern ASNs)',
        'DOC-01407/01685/04571': 'contract amendments: priority-one in force 2026-10-24',
        'DOC-02553': 'contract amendment for Harbor Health 1313: effective 2026-12-02, after need-by -> not applied',
        'DOC-07509/05942/01889': 'expedite quotes (see Q5)',
        'DOC-00815': 'Kestral Logistics (carrier, not the supplier Kestrel) fuel surcharge; no quantity change'}
    write_json('q1_inputs.json', rep)
    print(pd.Series({k: v for k, v in rep['supply'].items() if isinstance(v, int)}))
    print(rep['firm_demand']); print(rep['notice_reconciliation']); print(rep['inventory']['usable_ea_total'])


if __name__ == '__main__':
    main()
