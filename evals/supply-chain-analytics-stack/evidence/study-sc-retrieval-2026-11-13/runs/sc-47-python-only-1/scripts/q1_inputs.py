# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: usable stock, firm due orders, expected supply (ASN revised by formal supplier notices), document register."""
import pandas as pd
from common import (AS_OF, NEED_BY, RECEIPT_CUTOFF, DISRUPTED_SUP, OUT, backend, sql, write_json,
                    parse_supplier_notices, usable_stock, firm_demand)

BK = backend('cuDF')

# ---- stock -------------------------------------------------------------------------------------------
inv = usable_stock()
by_stat = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = inv[inv['inv_stat_cd'] == '10'].groupby(['site_id', 'item_id'], as_index=False)['qty_ea'].sum().rename(columns={'qty_ea': 'usable_ea'})
stock.to_csv(OUT / 'q1_usable_stock.csv', index=False)
naive_ea_all_status = int(inv['qty'].sum())

# ---- firm demand -------------------------------------------------------------------------------------
dem = firm_demand()
dem['past_due'] = dem['req_dt'] < AS_OF
firm = dem.groupby(['site_id', 'item_id'], as_index=False)['qty_ord'].sum().rename(columns={'qty_ord': 'firm_due'})
firm.to_csv(OUT / 'q1_firm_due.csv', index=False)
dem.to_csv(OUT / 'q1_firm_due_lines.csv', index=False)
hdr_mix = sql("""select h.status_cd, h.ord_type_cd, count(*) lines, sum(l.qty_ord) qty,
                 sum(l.req_dt <= ?) lines_due, sum(case when l.req_dt <= ? then l.qty_ord else 0 end) qty_due
                 from so_hdr h join so_line l using(so_id) group by 1,2""", params=(NEED_BY, NEED_BY))

# ---- supply: ASN revised by formal notices -------------------------------------------------------------
asn = sql("""select a.asn_id, a.sup_id, a.hub_id, h.hub_cd, a.item_id, d.item_cd, d.family_cd, a.qty_ship, a.eta_dt, a.status_cd
             from asn a join dim_hub h using(hub_id) join dim_item d using(item_id)""")
notice, correction = parse_supplier_notices()
chk = notice.merge(asn, on='asn_id', how='left', indicator=True)
validation = {
    'notice_rows': int(len(notice)), 'notice_unique_asn': int(notice['asn_id'].nunique()),
    'notice_asn_not_in_table': int((chk['_merge'] == 'left_only').sum()),
    'notice_hub_mismatch': int((chk['notice_hub_cd'] != chk['hub_cd']).sum()),
    'notice_item_mismatch': int((chk['notice_item_cd'] != chk['item_cd']).sum()),
    'notice_orig_qty_mismatch': int((chk['notice_orig_qty'] != chk['qty_ship']).sum()),
    'notice_supplier_not_kestrel': int((chk['sup_id'] != DISRUPTED_SUP).sum()),
    'correction_rows': int(len(correction)),
    'correction_asn_not_in_notice': int((~correction['asn_id'].isin(notice['asn_id'])).sum()),
}
corr_hubs = asn[asn['asn_id'].isin(correction['asn_id'])]['hub_cd'].unique().tolist()
validation['correction_hubs'] = corr_hubs
validation['correction_increases_vs_notice'] = int((correction.merge(notice, on='asn_id')
                                                      .eval('correction_qty > notice_qty')).sum())
validation['correction_le_original'] = bool((correction.merge(asn, on='asn_id').eval('correction_qty <= qty_ship')).all())

sup = asn.merge(notice[['asn_id', 'notice_qty']], on='asn_id', how='left').merge(correction, on='asn_id', how='left')
sup['qty_planning'] = sup['correction_qty'].fillna(sup['notice_qty']).fillna(sup['qty_ship']).astype(int)
sup['qty_source'] = 'ASN table (no supplier revision)'
sup.loc[sup['notice_qty'].notna(), 'qty_source'] = 'DOC-06881 KCL-2026-118'
sup.loc[sup['correction_qty'].notna(), 'qty_source'] = 'DOC-02853 KCL-2026-118-R1'
sup['arrives_by_cutoff'] = sup['eta_dt'] <= RECEIPT_CUTOFF
sup.to_csv(OUT / 'q1_asn_planning.csv', index=False)

arr = sup[sup['arrives_by_cutoff']]
supply_hub_item = arr.groupby(['hub_id', 'item_id'], as_index=False).agg(asn_original=('qty_ship', 'sum'), arriving=('qty_planning', 'sum'))
supply_hub_item.to_csv(OUT / 'q1_supply_hub_item.csv', index=False)

sup_summary = sup.groupby(['sup_id', 'family_cd', 'arrives_by_cutoff', 'qty_source']).agg(
    asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), planning_qty=('qty_planning', 'sum')).reset_index()

# ---- advisory forecast (counted only) ------------------------------------------------------------------
fc = sql("select wk_start, model_cd, count(*) n, sum(qty_fcst) q from fcst_weekly group by 1,2")

summary = {
    'backend': BK, 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'stock': {
        'rule': 'SOP-114 (DOC-06788): status 10 only; CS converted to EA with dim_item.case_qty; WH- loc via site_alias',
        'usable_ea_total': int(stock['usable_ea'].sum()), 'site_items_with_stock': int((stock['usable_ea'] > 0).sum()),
        'by_status_uom': by_stat.to_dict('records'),
        'naive_sum_all_status_no_conversion': naive_ea_all_status,
    },
    'firm_demand': {
        'rule': 'SOP-114: so_hdr status R and type STD, so_line.req_dt <= 2026-11-02',
        'lines': int(len(dem)), 'units': int(dem['qty_ord'].sum()), 'site_items': int(len(firm)),
        'past_due_lines(req_dt<as_of)': int(dem['past_due'].sum()), 'past_due_units': int(dem.loc[dem['past_due'], 'qty_ord'].sum()),
        'header_mix_all_lines': hdr_mix.to_dict('records'),
    },
    'supply': {
        'rule': 'ASN quantities superseded by formal notice DOC-06881, then correction DOC-02853 for listed ASNs; count ETA <= 2026-11-01',
        'notice_validation': validation,
        'asn_total_all_eta': int(sup['qty_ship'].sum()),
        'asn_original_arriving': int(arr['qty_ship'].sum()),
        'planning_arriving': int(arr['qty_planning'].sum()),
        'kestrel_original_arriving': int(arr.loc[arr['sup_id'] == DISRUPTED_SUP, 'qty_ship'].sum()),
        'kestrel_planning_arriving': int(arr.loc[arr['sup_id'] == DISRUPTED_SUP, 'qty_planning'].sum()),
        'after_cutoff_planning_qty': int(sup.loc[~sup['arrives_by_cutoff'], 'qty_planning'].sum()),
        'by_supplier_family': sup_summary.to_dict('records'),
    },
    'forecast_advisory': fc.to_dict('records'),
}
write_json('q1_summary.json', summary)
print(pd.Series({k: v for k, v in summary['supply'].items() if not isinstance(v, (list, dict))}))
print(validation)
print(summary['stock']['usable_ea_total'], summary['firm_demand']['units'])
