# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what we have to work with. Applies SOP-114 (DOC-00762) definitions and the Kestrel notices
(DOC-02102 formal notice KCL-2026-118, DOC-02619 correction R1). CPU control for cuDF (pandas)."""
import re
import numpy as np, pandas as pd
from common import q, DATA, OUT, AS_OF, NEED_BY, RECEIPT_CUTOFF, write_json, backend

site = q('select * from dim_site')
item = q('select * from dim_item')
hub = q('select * from dim_hub')

# ---- usable stock (status 10 only; CS -> EA via case_qty; WH alias -> site)
inv = q('select i.*, a.site_id, d.item_id, d.family_cd, d.case_qty from inv_snapshot i '
        'join site_alias a on a.alias_cd=i.loc_cd join dim_item d on d.item_cd=i.item_cd')
inv['qty_ea'] = np.where(inv.uom_cd == 'CS', inv.qty * inv.case_qty, inv.qty)
inv_by_stat = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
usable = inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'usable_ea'})
naive_usable = int(inv.qty.sum())  # the wrong number: all statuses, cases counted as each

# ---- firm due orders (R + STD, req_dt <= need-by)
so = q('select h.so_id, h.cust_id, h.site_id, h.ord_dt, h.status_cd, h.ord_type_cd, l.line_no, l.item_id, l.qty_ord, l.req_dt, '
       'c.cust_nm, c.tier_cd from so_line l join so_hdr h using(so_id) join dim_customer c using(cust_id)')
so_mix = so.groupby(['status_cd', 'ord_type_cd']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].copy()
# contract priority: documents govern over dim_customer.tier_cd (which still shows STD for these accounts)
CONTRACT_P1 = {'Cobalt Energy 5442': ('DOC-05638', '2026-10-24'), 'Lumen Energy 4430': ('DOC-02910', '2026-10-24'),
               'Cobalt Retail 2005': ('DOC-05792', '2026-10-24'), 'Iris Health 5652': ('DOC-06113', '2026-12-02')}
active_contract = {n for n, (_, eff) in CONTRACT_P1.items() if eff <= AS_OF}
firm['contract_p1'] = firm.cust_nm.isin(active_contract)
firm['tier_p1'] = firm.tier_cd.eq('P1')
firm.to_csv(OUT / 'q1_firm_lines.csv', index=False)
firm_si = firm.groupby(['site_id', 'item_id'], as_index=False).agg(
    firm_due=('qty_ord', 'sum'),
    firm_contract_p1=('qty_ord', lambda s: int(s[firm.loc[s.index, 'contract_p1']].sum())),
    firm_tier_p1=('qty_ord', lambda s: int(s[firm.loc[s.index, 'tier_p1']].sum())))

# ---- expected supply: ASN, revised by formal notice + correction; receipts must arrive by cutoff
asn = q('select a.*, h.hub_cd, d.item_cd, d.family_cd from asn a join dim_hub h using(hub_id) join dim_item d using(item_id)')
notice = (DATA / 'docs/DOC-02102.md').read_text()
corr = (DATA / 'docs/DOC-02619.md').read_text()
rev = pd.DataFrame([dict(asn_id=int(a), n_hub=h, n_item=i, n_old=int(o), n_new=int(n)) for a, h, i, o, n in
                    re.findall(r'ASN (\d+) \((HUB-[\w-]+), item (IT-[\w-]+)\): (\d+) -> (\d+) units', notice)])
cor = pd.DataFrame([dict(asn_id=int(a), c_new=int(n)) for a, n in re.findall(r'ASN (\d+): (\d+) units', corr)])
assert rev.asn_id.is_unique and cor.asn_id.is_unique
a = asn.merge(rev, on='asn_id', how='left').merge(cor, on='asn_id', how='left')
chk = a[a.n_old.notna()]
notice_checks = {
    'notice_lines': len(rev), 'correction_lines': len(cor),
    'notice_asn_not_in_table': int((~rev.asn_id.isin(asn.asn_id)).sum()),
    'correction_asn_not_in_notice': int((~cor.asn_id.isin(rev.asn_id)).sum()),
    'notice_old_qty_mismatch': int((chk.n_old != chk.qty_ship).sum()),
    'notice_hub_or_item_mismatch': int(((chk.n_hub != chk.hub_cd) | (chk.n_item != chk.item_cd)).sum()),
    'notice_lines_non_kestrel': int((chk.sup_id != 1).sum()),
    'kestrel_asn_not_in_notice': int(((a.sup_id == 1) & a.n_old.isna()).sum()),
    'correction_hubs': sorted(a[a.c_new.notna()].hub_cd.unique().tolist()),
    'correction_above_original': int((a.c_new > a.qty_ship).sum()),
}
a['qty_expected'] = a.c_new.fillna(a.n_new).fillna(a.qty_ship)
a['qty_source'] = np.where(a.c_new.notna(), 'DOC-02619 correction', np.where(a.n_new.notna(), 'DOC-02102 notice', 'asn table'))
a['arrives_by_cutoff'] = a.eta_dt <= RECEIPT_CUTOFF
a.to_csv(OUT / 'q1_supply_asn.csv', index=False)
supply_summary = a.groupby(['arrives_by_cutoff', 'qty_source']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), expected=('qty_expected', 'sum')).reset_index()

# ---- forecast (advisory; BASE model, weeks from need-by)
fc = q('select site_id, item_id, wk_start, qty_fcst from fcst_weekly')
fc_wk = fc.groupby('wk_start').qty_fcst.sum()

# ---- site x item panel
panel = site[['site_id', 'hub_id']].merge(fc[fc.wk_start == NEED_BY][['site_id', 'item_id', 'qty_fcst']], on='site_id')
panel = panel.merge(usable, on=['site_id', 'item_id'], how='outer').merge(firm_si, on=['site_id', 'item_id'], how='outer')
panel['hub_id'] = panel.site_id.map(site.set_index('site_id').hub_id)
panel = panel.merge(item[['item_id', 'family_cd']], on='item_id').fillna({'usable_ea': 0, 'firm_due': 0, 'firm_contract_p1': 0, 'firm_tier_p1': 0})
panel.rename(columns={'qty_fcst': 'fcst_wk_2026_11_02'}).to_csv(OUT / 'q1_site_item_panel.csv', index=False)

ontime = a[a.arrives_by_cutoff]
by_fam = pd.DataFrame({
    'usable_ea': panel.groupby('family_cd').usable_ea.sum(),
    'firm_due': panel.groupby('family_cd').firm_due.sum(),
    'asn_qty_ontime_original': ontime.groupby('family_cd').qty_ship.sum(),
    'expected_ontime_revised': ontime.groupby('family_cd').qty_expected.sum(),
    'asn_qty_late': a[~a.arrives_by_cutoff].groupby('family_cd').qty_ship.sum()}).reset_index()
by_fam.to_csv(OUT / 'q1_by_family.csv', index=False)

res = {
    'backend': backend(), 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'inventory_by_status_uom': inv_by_stat.to_dict('records'),
    'usable_stock_ea_total': int(usable.usable_ea.sum()), 'naive_sum_all_status_raw_qty': naive_usable,
    'site_items_with_usable_stock': int((usable.usable_ea > 0).sum()),
    'sales_orders_by_status_type': so_mix.to_dict('records'),
    'firm_due': {'lines': len(firm), 'units': int(firm.qty_ord.sum()), 'site_items': len(firm_si),
                 'past_due_req_before_as_of_units': int(firm[firm.req_dt < AS_OF].qty_ord.sum()),
                 'contract_p1_units': int(firm[firm.contract_p1].qty_ord.sum()),
                 'contract_p1_lines': firm[firm.contract_p1][['so_id', 'line_no', 'cust_nm', 'site_id', 'item_id', 'qty_ord', 'req_dt']].to_dict('records'),
                 'tier_p1_units': int(firm.tier_p1.sum() and firm[firm.tier_p1].qty_ord.sum())},
    'contract_priority_docs': {k: {'doc': d, 'effective': e, 'active_on_as_of': k in active_contract} for k, (d, e) in CONTRACT_P1.items()},
    'notice_checks': notice_checks,
    'supply_summary': supply_summary.to_dict('records'),
    'kestrel_ontime': {'asn_qty': int(ontime[ontime.sup_id == 1].qty_ship.sum()), 'expected': int(ontime[ontime.sup_id == 1].qty_expected.sum())},
    'forecast_weekly_totals_advisory': fc_wk.to_dict(),
    'by_family': by_fam.to_dict('records'),
}
write_json('q1_inputs.json', res)
print(pd.DataFrame(res['inventory_by_status_uom'])); print(so_mix); print(supply_summary); print(notice_checks); print(by_fam)
print({k: v for k, v in res['firm_due'].items() if k != 'contract_p1_lines'}); print(fc_wk)
