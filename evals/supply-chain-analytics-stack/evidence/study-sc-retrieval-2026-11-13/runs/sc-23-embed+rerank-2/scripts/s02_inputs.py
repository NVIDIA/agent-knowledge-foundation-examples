# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: usable stock, firm due orders, expected supply (ASN revised by formal notices), advisory forecast.
Definitions from SOP-114 (DOC-03166)."""
import json
import numpy as np
import pandas as pd
from common import read, OUT, backend, write_json, NEED_BY, RECEIPT_CUTOFF, AS_OF

item = read('dim_item'); site = read('dim_site'); hub = read('dim_hub'); sup = read('dim_supplier')
alias = read('site_alias'); cust = read('dim_customer')

# ---- usable stock ----
inv = read('inv_snapshot')
inv = inv.merge(item[['item_id', 'item_cd', 'family_cd', 'case_qty']], on='item_cd', how='left')
inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
unmapped_loc = int(inv.site_id.isna().sum()); unmapped_item = int(inv.item_id.isna().sum())
inv['qty_ea'] = np.where(inv.uom_cd == 'CS', inv.qty * inv.case_qty, inv.qty)
stat = inv.groupby('inv_stat_cd').agg(rows=('qty', 'size'), qty_ea=('qty_ea', 'sum')).reset_index()
use = inv[inv.inv_stat_cd == 10]
stock = use.groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'usable_ea'})
stock[['site_id', 'item_id']] = stock[['site_id', 'item_id']].astype(int)
naive_stock_all_status_raw = int(inv.qty.sum())
naive_usable_no_case_conv = int(use.qty.sum())

# ---- firm due orders ----
h = read('so_hdr'); l = read('so_line').merge(h, on='so_id')
l['firm'] = (l.status_cd == 'R') & (l.ord_type_cd == 'STD') & (l.req_dt <= NEED_BY)
excl = {
    'tentative_P': int(l[(l.status_cd == 'P')].qty_ord.sum()),
    'cancelled_C': int(l[(l.status_cd == 'C')].qty_ord.sum()),
    'internal_INT_R': int(l[(l.ord_type_cd == 'INT') & (l.status_cd == 'R')].qty_ord.sum()),
    'R_STD_after_need_by': int(l[(l.status_cd == 'R') & (l.ord_type_cd == 'STD') & (l.req_dt > NEED_BY)].qty_ord.sum()),
}
prio = pd.read_csv(OUT / 'priority_accounts.csv')
prio_ids = prio[prio.in_force_by_need_by].cust_id.tolist()
f = l[l.firm].copy()
f['priority'] = f.cust_id.isin(prio_ids)
f['past_due'] = f.req_dt < AS_OF
f.to_csv(OUT / 'q1_firm_lines.csv', index=False)
firm = f.groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum'),
                                              firm_prio=('qty_ord', lambda s: int(s[f.loc[s.index, 'priority']].sum())),
                                              lines=('qty_ord', 'size')).reset_index()

# ---- expected supply: ASN, revised by formal notices, receipts by cutoff ----
asn = read('asn')
rv = pd.read_csv(OUT / 'supplier_revisions.csv')[['asn_id', 'final_qty', 'rev_118', 'final_src']]
asn = asn.merge(rv, on='asn_id', how='left')
asn['qty_rev'] = asn.final_qty.fillna(asn.qty_ship).astype(int)
asn['revised'] = asn.final_qty.notna()
asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
asn = asn.merge(item[['item_id', 'family_cd']], on='item_id').merge(hub[['hub_id', 'hub_cd']], on='hub_id')
asn.to_csv(OUT / 'q1_asn_revised.csv', index=False)
sup_by = asn.groupby(['sup_id', 'family_cd', 'arrives_by_cutoff']).agg(asns=('asn_id', 'size'), qty_asn=('qty_ship', 'sum'),
                                                                      qty_revised=('qty_rev', 'sum'), revised=('revised', 'sum')).reset_index()
sup_by['sup_nm'] = sup_by.sup_id.map(sup.set_index('sup_id').sup_nm)

# site-item panel: every site-item with a forecast (the planning population)
fc = read('fcst_weekly')
f1 = fc[fc.wk_start == NEED_BY][['site_id', 'item_id', 'qty_fcst']].rename(columns={'qty_fcst': 'fcst_base_wk1'})
panel = f1.merge(stock, on=['site_id', 'item_id'], how='outer').merge(firm, on=['site_id', 'item_id'], how='left')
panel = panel.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
for c in ['usable_ea', 'firm_due', 'firm_prio', 'lines', 'fcst_base_wk1']:
    panel[c] = panel[c].fillna(0).astype(int)
panel['firm_net_need'] = (panel.firm_due - panel.usable_ea).clip(lower=0)
panel.to_csv(OUT / 'q1_site_item_panel.csv', index=False)

hub_sup = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id', 'family_cd', 'sup_id'], as_index=False).agg(
    qty_asn=('qty_ship', 'sum'), qty_revised=('qty_rev', 'sum'))
hub_sup.to_csv(OUT / 'q1_supply_hub_item.csv', index=False)

# checks
firm_without_panel = int(len(firm.merge(panel[['site_id', 'item_id']], how='left', indicator=True).query('_merge=="left_only"')))
summary = dict(
    backend=backend(), as_of=AS_OF, need_by=NEED_BY, receipt_cutoff=RECEIPT_CUTOFF,
    sources=dict(definitions='DOC-03166 (SOP-114)', revisions='DOC-04067 KCL-2026-118 + DOC-05188 KCL-2026-118-R1',
                 tables=['inv_snapshot', 'site_alias', 'dim_item', 'so_hdr', 'so_line', 'asn', 'fcst_weekly']),
    stock=dict(snapshot_dt=sorted(inv.snap_dt.unique().tolist()), by_status=stat.to_dict('records'),
               usable_ea=int(stock.usable_ea.sum()), usable_site_items=len(stock),
               case_rows_converted=int((use.uom_cd == 'CS').sum()),
               naive_usable_without_case_conversion=naive_usable_no_case_conv,
               unmapped_loc_rows=unmapped_loc, unmapped_item_rows=unmapped_item),
    firm=dict(lines=int(len(f)), units=int(f.qty_ord.sum()), site_items=len(firm),
              past_due_units=int(f[f.past_due].qty_ord.sum()), priority_units=int(f[f.priority].qty_ord.sum()),
              priority_lines=f[f.priority][['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt']].to_dict('records'),
              excluded_units=excl, firm_net_need_after_stock=int(panel.firm_net_need.sum()),
              site_items_with_net_need=int((panel.firm_net_need > 0).sum()), firm_site_items_outside_panel=firm_without_panel),
    supply=dict(by_supplier_family=sup_by.to_dict('records'),
                arrive_by_cutoff_asn_units=int(asn[asn.arrives_by_cutoff].qty_ship.sum()),
                arrive_by_cutoff_revised_units=int(asn[asn.arrives_by_cutoff].qty_rev.sum()),
                after_cutoff_units=int(asn[~asn.arrives_by_cutoff].qty_rev.sum()),
                asn_status=asn.status_cd.value_counts().to_dict(),
                kestrel_hubs_revised=sorted(asn[asn.revised].hub_cd.unique().tolist()),
                kestrel_hubs_not_in_notice=sorted(set(asn[asn.sup_id == 1].hub_cd) - set(asn[asn.revised].hub_cd)),
                hub_items_arriving=int(len(hub_sup))),
    forecast_base=dict(model_cd=fc.model_cd.unique().tolist(), weeks=sorted(fc.wk_start.unique().tolist()),
                       wk1_units=int(f1.fcst_base_wk1.sum()), site_items=len(f1)),
)
write_json('q1_summary.json', summary)
print(json.dumps({k: v for k, v in summary.items() if k != 'firm'}, indent=1, default=str)[:6000])
print(json.dumps({k: v for k, v in summary['firm'].items() if k != 'priority_lines'}, indent=1))
print(summary['firm']['priority_lines'])
