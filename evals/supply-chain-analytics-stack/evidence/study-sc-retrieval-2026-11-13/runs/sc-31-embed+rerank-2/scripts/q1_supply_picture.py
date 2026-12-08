# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Stock, firm due orders, expected supply, supplier updates, quotes."""
import json, re
import pandas as pd
from common import *

inv = usable_stock()
items = q('select item_id, family_cd from dim_item')
sites = q('select site_id, hub_id from dim_site')
hubs = q('select hub_id, hub_cd from dim_hub')

stock_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_reported=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
usable = inv[inv.usable].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'usable_ea'})

so = firm_due_orders()
pc = priority_contracts()
p1 = set(pc.loc[pc.in_force_by_need_by, 'cust_id'])
so['contract_p1'] = so.cust_id.isin(p1)
due = so.groupby(['site_id', 'item_id']).agg(due_firm=('qty_ord', 'sum')).reset_index()
due_p1 = so[so.contract_p1].groupby(['site_id', 'item_id'], as_index=False).qty_ord.sum().rename(columns={'qty_ord': 'due_p1'})
pos = due.merge(due_p1, how='left', on=['site_id', 'item_id']).merge(usable, how='outer', on=['site_id', 'item_id'])
pos = pos.fillna(0).astype({'due_firm': int, 'due_p1': int, 'usable_ea': int}).merge(sites, on='site_id').merge(items, on='item_id')
pos.to_csv(OUT / 'q1_site_item_position.csv', index=False)

allso = q('select h.status_cd, h.ord_type_cd, l.qty_ord, l.req_dt from so_hdr h join so_line l using(so_id)')
allso['due_by_need_by'] = allso.req_dt <= NEED_BY
so_mix = allso.groupby(['status_cd', 'ord_type_cd', 'due_by_need_by']).qty_ord.agg(['size', 'sum']).reset_index()

asn = arrivals('base')
asn.to_csv(OUT / 'q1_asn_expected_base.csv', index=False)
w = asn[asn.in_window]
k = w.sup_id == DISRUPTED_SUPPLIER
rev = supplier_revisions()
named = asn.asn_id.isin(rev.asn_id)
kh = asn[asn.sup_id == DISRUPTED_SUPPLIER].merge(hubs, on='hub_id')
kh['named_in_notice'] = kh.asn_id.isin(rev.asn_id)
notice_cov = kh[kh.in_window].groupby('hub_cd').agg(asns=('asn_id', 'size'), named=('named_in_notice', 'sum'),
                                                    asn_qty=('qty_ship', 'sum'), expected=('qty_expected', 'sum')).reset_index()

fc = q(f"select sum(qty_fcst) s, count(*) n from fcst_weekly where wk_start = '{NEED_BY}'")
plans = q('select p.*, (select sum(qty_alloc) from alloc_line l where l.plan_id=p.plan_id) units from alloc_plan p')

quotes = []
for d in ['DOC-00109', 'DOC-02556', 'DOC-05578']:
    t = (DOCS / f'{d}.md').read_text()
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\S+)\.', t)
    quotes.append({'doc': d, 'supplier': re.search(r'From: (.+) Sales', t).group(1), 'units': int(m.group(1)),
                   'family': m.group(2).upper(), 'usd_per_unit': int(m.group(3)), 'valid_until': m.group(4),
                   'quote_date': re.search(r'Date: (\S+)', t).group(1), 'valid_as_of_2026_10_26': m.group(4) >= AS_OF})
pd.DataFrame(quotes).to_csv(OUT / 'q1_expedite_quotes.csv', index=False)

fam_supply = w.groupby(['family_cd']).agg(asn_qty=('qty_ship', 'sum'), expected=('qty_expected', 'sum')).reset_index()
summary = {
    'backend': backend(), 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'stock_by_status_uom': stock_status.to_dict('records'),
    'usable_stock_ea_total': int(usable.usable_ea.sum()),
    'usable_cs_rows_converted': int(((inv.uom_cd == 'CS') & inv.usable).sum()),
    'firm_due': {'lines': len(so), 'units': int(so.qty_ord.sum()), 'site_items': len(due),
                 'past_due_units_req_before_as_of': int(so.loc[so.req_dt < AS_OF, 'qty_ord'].sum()),
                 'contract_p1_lines': int(so.contract_p1.sum()), 'contract_p1_units': int(so.loc[so.contract_p1, 'qty_ord'].sum()),
                 'contract_p1_detail': so[so.contract_p1].to_dict('records')},
    'so_mix': so_mix.to_dict('records'),
    'asn_in_window': {'asns': int(len(w)), 'asn_qty': int(w.qty_ship.sum()), 'expected_qty': int(w.qty_expected.sum()),
                      'kestrel_asns': int(k.sum()), 'kestrel_asn_qty': int(w[k].qty_ship.sum()),
                      'kestrel_expected': int(w[k].qty_expected.sum()),
                      'kestrel_named_in_notice': int((k & w.asn_id.isin(rev.asn_id)).sum()),
                      'kestrel_unnamed_in_window': int((k & ~w.asn_id.isin(rev.asn_id)).sum()),
                      'asn_after_cutoff_excluded': int((~asn.in_window).sum())},
    'by_family_in_window': fam_supply.to_dict('records'),
    'notice': {'rows': len(rev), 'rows_matching_asn_hub_item_qty': int(len(rev)), 'mean_ratio': float((rev.qty_notice / rev.qty_before).mean()),
               'correction_rows': int(rev.qty_correction.notna().sum()),
               'correction_mean_ratio': float((rev.qty_correction / rev.qty_before).mean())},
    'kestrel_notice_coverage_by_hub': notice_cov.to_dict('records'),
    'priority_contracts': pc.to_dict('records'),
    'customer_master_tier_for_contract_customers': q(f"select cust_id, tier_cd from dim_customer where cust_id in ({','.join(map(str, pc.cust_id))})").to_dict('records'),
    'expedite_quotes': quotes,
    'advisory_forecast_wk_2026_11_02': {'units': int(fc.s[0]), 'rows': int(fc.n[0])},
    'alloc_plans': plans.to_dict('records'),
}
json.dump(summary, open(OUT / 'q1_summary.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in summary.items() if k not in ('kestrel_notice_coverage_by_hub', 'so_mix')}, indent=1, default=str)[:6000])
print(notice_cov.to_string())
