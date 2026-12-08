# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: build the governed input tables (usable stock, firm due orders, arriving supply after supplier notices)."""
import json
import pandas as pd
from common import q, dump, backend, OUT, AS_OF, NEED_BY, ARRIVE_BY

item = q('select item_id, item_cd, family_cd, case_qty from dim_item')
site = q('select site_id, site_cd, hub_id from dim_site')
hub = q('select hub_id, hub_cd from dim_hub')
alias = q('select alias_cd, site_id from site_alias')

# ---- usable stock (SOP-114): status 10 only, CS -> EA via case_qty, WH- codes -> site via site_alias
inv = q('select * from inv_snapshot')
inv = inv.merge(alias, left_on='loc_cd', right_on='alias_cd', how='left').merge(item, on='item_cd', how='left')
assert inv.site_id.notna().all() and inv.item_id.notna().all()
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
inv_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
usable = inv[inv.inv_stat_cd == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'usable'})
naive_usable = int(inv.qty.sum())  # what a naive sum (all statuses, mixed UOM) would claim

# ---- firm due orders: header R + STD, req_dt <= need-by
so = q('select h.so_id, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, l.item_id, l.qty_ord, l.req_dt from so_line l join so_hdr h using(so_id)')
so['firm_due'] = (so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)
so_mix = so.assign(due=so.req_dt <= NEED_BY).groupby(['status_cd', 'ord_type_cd', 'due']).qty_ord.agg(['size', 'sum']).reset_index()
firm = so[so.firm_due].copy()
firm[['so_id', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt']].to_csv(OUT / 'firm_due_lines.csv', index=False)
firm_si = firm.groupby(['site_id', 'item_id'], as_index=False).qty_ord.sum().rename(columns={'qty_ord': 'firm_due'})

# ---- arriving supply: ASN with eta <= 2026-11-01, quantities overridden by formal notice then correction
facts = json.load(open(OUT / 'doc_facts.json'))
asn = q('select * from asn').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id').merge(hub, on='hub_id')
rev = pd.DataFrame(facts['revisions'])
chk = rev.merge(asn, on='asn_id', how='left')
rev_check = {'notice_rows': len(rev), 'asn_found': int(chk.qty_ship.notna().sum()),
             'hub_item_match': int(((chk.hub_cd_x == chk.hub_cd_y) & (chk.item_cd_x == chk.item_cd_y)).sum()),
             'old_qty_matches_asn': int((chk.old == chk.qty_ship).sum()),
             'all_supplier_1': bool((chk.sup_id == 1).all()),
             'families': chk.family_cd.value_counts().to_dict(),
             'eta_le_arrive_by': int((chk.eta_dt <= ARRIVE_BY).sum()),
             'mean_cut_pct': float(1 - chk.new.sum() / chk.old.sum())}
cor = pd.DataFrame(facts['corrections'])
cchk = cor.merge(asn, on='asn_id', how='left').merge(rev[['asn_id', 'new']].rename(columns={'new': 'notice_new'}), on='asn_id', how='left')
cor_check = {'rows': len(cor), 'asn_found': int(cchk.qty_ship.notna().sum()), 'hubs': cchk.hub_cd.value_counts().to_dict(),
             'in_original_notice': int(cchk.notice_new.notna().sum()),
             'notice_qty': int(cchk.notice_new.sum()), 'corrected_qty': int(cchk.new.sum()), 'original_qty': int(cchk.qty_ship.sum())}
asn['qty_notice'] = asn.asn_id.map(rev.set_index('asn_id').new)
asn['qty_corr'] = asn.asn_id.map(cor.set_index('asn_id').new)
asn['qty_expected'] = asn.qty_corr.fillna(asn.qty_notice).fillna(asn.qty_ship).astype(int)
asn['source_of_qty'] = (asn.qty_corr.notna().map({True: 'DOC-05188 correction', False: ''})
                        .where(asn.qty_corr.notna(), asn.qty_notice.notna().map({True: 'DOC-04067 notice', False: 'ASN table'})))
asn['arrives_in_window'] = asn.eta_dt <= ARRIVE_BY
asn.to_csv(OUT / 'asn_expected.csv', index=False)
arr = asn[asn.arrives_in_window]
arr_hi = arr.groupby(['hub_id', 'item_id'], as_index=False).agg(arr_asn=('qty_ship', 'sum'), arr_expected=('qty_expected', 'sum'))
arr_hi.to_csv(OUT / 'arrivals_hub_item.csv', index=False)

# ---- site-item base table
base = (firm_si.merge(usable, on=['site_id', 'item_id'], how='outer').fillna(0)
        .merge(site, on='site_id').merge(item[['item_id', 'family_cd']], on='item_id'))
base['net_need'] = (base.firm_due - base.usable).clip(lower=0)
base.to_csv(OUT / 'site_item_base.csv', index=False)

fc = q(f"select wk_start, model_cd, count(*) n, sum(qty_fcst) qty from fcst_weekly group by 1,2")

sup = asn.groupby(['sup_id', 'arrives_in_window']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), expected=('qty_expected', 'sum')).reset_index()
fam = (arr.groupby('family_cd').agg(asn_qty=('qty_ship', 'sum'), expected=('qty_expected', 'sum')).reset_index()
       .merge(base.groupby('family_cd').agg(firm_due=('firm_due', 'sum'), usable=('usable', 'sum'), net_need=('net_need', 'sum')).reset_index(), on='family_cd'))
summary = {
    'backend': backend(), 'as_of': AS_OF, 'need_by': NEED_BY, 'arrive_by': ARRIVE_BY,
    'inventory_by_status_uom': inv_status.to_dict('records'),
    'usable_stock_ea': int(usable.usable.sum()), 'naive_all_status_mixed_uom_sum': naive_usable,
    'sales_order_mix': so_mix.to_dict('records'),
    'firm_due_lines': int(len(firm)), 'firm_due_units': int(firm.qty_ord.sum()),
    'firm_due_past_due_units(req_dt<as_of)': int(firm[firm.req_dt < AS_OF].qty_ord.sum()),
    'notice_check': rev_check, 'correction_check': cor_check,
    'asn_by_supplier_window': sup.to_dict('records'),
    'arrivals_in_window': {'asn_qty': int(arr.qty_ship.sum()), 'expected_qty': int(arr.qty_expected.sum()),
                           'kestrel_asn_qty': int(arr[arr.sup_id == 1].qty_ship.sum()), 'kestrel_expected': int(arr[arr.sup_id == 1].qty_expected.sum())},
    'family_balance': fam.to_dict('records'),
    'forecast_weeks': fc.to_dict('records'),
    'site_item_rows': len(base), 'site_items_with_net_need': int((base.net_need > 0).sum()), 'net_need_units': int(base.net_need.sum()),
}
dump('q1_summary.json', summary)
print(json.dumps({k: v for k, v in summary.items() if k not in ('inventory_by_status_uom', 'sales_order_mix', 'asn_by_supplier_window')}, indent=1, default=str))
print(inv_status); print(so_mix); print(sup)
