# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Usable stock, firm due orders, expected supply, supplier updates."""
from common import *

# ---- dimensions
site = q('select site_id, site_cd, region_cd, hub_id from dim_site')
hub = q('select hub_id, hub_cd from dim_hub')
item = q('select item_id, item_cd, family_cd, case_qty from dim_item')
alias = q('select alias_cd, site_id, system_cd from site_alias')

# ---- stock (SOP-114: status 10 only; CS -> EA via case_qty; WH loc -> site via site_alias)
inv = q('select loc_cd, item_cd, snap_dt, inv_stat_cd, qty, uom_cd from inv_snapshot')
inv['inv_stat_cd'] = inv.inv_stat_cd.astype(str).str.strip()
inv = inv.merge(alias, left_on='loc_cd', right_on='alias_cd', how='left').merge(item, on='item_cd', how='left')
unmapped_loc = int(inv.site_id.isna().sum()); unmapped_item = int(inv.item_id.isna().sum())
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
inv_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = (inv[inv.inv_stat_cd == '10'].groupby(['site_id', 'item_id']).qty_ea.sum().rename('usable_ea').reset_index())
stock[['site_id', 'item_id']] = stock[['site_id', 'item_id']].astype(int)
stock.to_csv(OUT / 'q1_usable_stock.csv', index=False)

# ---- firm demand (R + STD, req_dt <= need-by); keep P/INT/C separately
so = q('select h.so_id, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, l.line_no, l.item_id, l.qty_ord, l.req_dt '
       'from so_hdr h join so_line l using(so_id)')
so['in_window'] = so.req_dt <= NEED_BY
so['class'] = 'other'
so.loc[(so.status_cd == 'R') & (so.ord_type_cd == 'STD'), 'class'] = 'firm'
so.loc[(so.status_cd == 'P') & (so.ord_type_cd == 'STD'), 'class'] = 'tentative'
so.loc[so.ord_type_cd == 'INT', 'class'] = 'internal_transfer'
so.loc[so.status_cd == 'C', 'class'] = 'cancelled'
so['past_due'] = so.req_dt < AS_OF
so_summary = so.groupby(['class', 'in_window']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = so[(so['class'] == 'firm') & so.in_window].copy()

# ---- priority contracts (Commercial Contracts amendments; effective date must be <= need-by)
pri_docs = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    if t.startswith('# Amendment: service terms'):
        m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one account', t)
        nm = m.group(2); eff = m.group(1)
        d = re.search(r'Date: (\S+)', t).group(1)
        pri_docs.append({'doc': f.name, 'customer': nm, 'cust_id': int(nm.split()[-1]), 'doc_date': d, 'effective': eff,
                         'in_force_by_need_by': eff <= NEED_BY, 'in_force_as_of': eff <= AS_OF})
pri = pd.DataFrame(pri_docs)
cust = q('select cust_id, cust_nm, tier_cd from dim_customer')
pri = pri.merge(cust, on='cust_id', how='left')
pri_ids = set(pri.loc[pri.in_force_as_of, 'cust_id'])
firm['priority_contract'] = firm.cust_id.isin(pri_ids)
firm = firm.merge(cust[['cust_id', 'tier_cd']], on='cust_id', how='left')
firm.to_csv(OUT / 'q1_firm_due_lines.csv', index=False)
firm_si = firm.groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum')).reset_index()
pri_si = firm[firm.priority_contract].groupby(['site_id', 'item_id']).agg(priority_due=('qty_ord', 'sum')).reset_index()
firm_si = firm_si.merge(pri_si, how='left', on=['site_id', 'item_id']).fillna({'priority_due': 0})
firm_si.to_csv(OUT / 'q1_firm_due_site_item.csv', index=False)
pri_lines = so[so.cust_id.isin(pri.cust_id)].merge(item[['item_id', 'family_cd']], on='item_id')

# ---- expected supply: ASN as recorded, then binding Kestrel notice, then R1 correction
asn = q('select * from asn').merge(hub, on='hub_id').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id')
notice = parse_kestrel_notices()
chk = notice.merge(asn[['asn_id', 'hub_cd', 'item_cd', 'qty_ship', 'sup_id', 'eta_dt']], on='asn_id', how='left', suffixes=('', '_asn'))
validation = {
    'notice_rows': int((notice.src != 'right_only').sum()),
    'correction_rows': int(notice.qty_r1.notna().sum()),
    'correction_rows_not_in_notice': int((notice.src == 'right_only').sum()),
    'notice_asn_missing_from_table': int(chk.qty_ship.isna().sum()),
    'notice_hub_mismatch': int(((chk.hub_cd != chk.hub_cd_asn) & chk.hub_cd.notna()).sum()),
    'notice_item_mismatch': int(((chk.item_cd != chk.item_cd_asn) & chk.item_cd.notna()).sum()),
    'notice_old_qty_mismatch': int(((chk.qty_old != chk.qty_ship) & chk.qty_old.notna()).sum()),
    'notice_non_kestrel_asn': int((chk.sup_id != DISRUPTED_SUP).sum()),
    'correction_hubs': sorted(chk.loc[chk.qty_r1.notna(), 'hub_cd_asn'].unique().tolist()),
    'correction_increases_vs_notice': int((chk.qty_r1 > chk.qty_notice).sum()),
    'correction_above_original': int((chk.qty_r1 > chk.qty_ship).sum()),
}
asn = asn.merge(notice[['asn_id', 'qty_notice', 'qty_r1']], on='asn_id', how='left')
asn['qty_expected'] = asn.qty_r1.fillna(asn.qty_notice).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = 'asn_table'
asn.loc[asn.qty_notice.notna(), 'qty_source'] = 'DOC-04067 KCL-2026-118'
asn.loc[asn.qty_r1.notna(), 'qty_source'] = 'DOC-05188 KCL-2026-118-R1'
asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
asn.to_csv(OUT / 'q1_asn_expected.csv', index=False)
kest = asn[asn.sup_id == DISRUPTED_SUP]
supply_by_sup = asn.groupby(['sup_id', 'family_cd', 'arrives_by_cutoff']).agg(asns=('asn_id', 'size'), qty_asn=('qty_ship', 'sum'), qty_expected=('qty_expected', 'sum')).reset_index()
kest_unrevised = kest[kest.qty_notice.isna()]

# ---- expedite quotes (validity vs as-of date)
quotes = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    if t.startswith('# Expedite quotation'):
        m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})', t)
        quotes.append({'doc': f.name, 'from': re.search(r'From: (.+)', t).group(1), 'date': re.search(r'Date: (\S+)', t).group(1),
                       'units': int(m.group(1)), 'family': m.group(2).upper(), 'usd_per_unit': int(m.group(3)),
                       'valid_until': m.group(4), 'valid_as_of': m.group(4) >= AS_OF})
quotes = pd.DataFrame(quotes)
quotes.to_csv(OUT / 'q1_quotes.csv', index=False)

plans = q('select * from alloc_plan')
summary = {
    'backend': backend(),
    'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'stock': {'snapshot_dates': sorted(inv.snap_dt.unique().tolist()), 'unmapped_locations': unmapped_loc, 'unmapped_items': unmapped_item,
              'by_status_uom': inv_status.to_dict('records'),
              'usable_ea_total': int(stock.usable_ea.sum()), 'usable_site_items': int(len(stock))},
    'orders': {'by_class_window': so_summary.to_dict('records'),
               'firm_due_lines': int(len(firm)), 'firm_due_units': int(firm.qty_ord.sum()),
               'firm_due_past_due_units': int(firm[firm.past_due].qty_ord.sum()),
               'firm_due_priority_units': int(firm[firm.priority_contract].qty_ord.sum())},
    'priority_contracts': pri.to_dict('records'),
    'priority_customer_order_lines': pri_lines.to_dict('records'),
    'supply': {'by_supplier_family': supply_by_sup.to_dict('records'),
               'arriving_by_cutoff_asn_units': int(asn[asn.arrives_by_cutoff].qty_ship.sum()),
               'arriving_by_cutoff_expected_units': int(asn[asn.arrives_by_cutoff].qty_expected.sum()),
               'kestrel_arriving_asn_units': int(kest[kest.arrives_by_cutoff].qty_ship.sum()),
               'kestrel_arriving_expected_units': int(kest[kest.arrives_by_cutoff].qty_expected.sum()),
               'kestrel_asns_not_in_notice': int(len(kest_unrevised)),
               'kestrel_asns_not_in_notice_eta': kest_unrevised.eta_dt.value_counts().sort_index().to_dict(),
               'notice_validation': validation},
    'quotes': quotes.to_dict('records'),
    'alloc_plans': plans.to_dict('records'),
}
write_json('q1_summary.json', summary)
print(json.dumps({k: summary[k] for k in ['stock', 'orders']}, indent=1, default=str)[:4000])
print(json.dumps(summary['supply'], indent=1, default=str))
print(quotes); print(pri)
