# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: build the governed planning base (stock, firm due orders, expected supply after supplier notices).
Definitions follow SOP-114 (DOC-05444). Outputs:
  outputs/q1_site_item.parquet   site x item: usable stock (EA), firm due orders (all / priority-contract), forecast wk 11-02
  outputs/q1_asn_revised.csv     every ASN with original, notice, correction and governing quantity + in-window flag
  outputs/q1_hub_item_supply.parquet  hub x item arriving units by 2026-11-01 (original vs governing)
  outputs/q1_summary.json
"""
import re

import pandas as pd

from common import AS_OF, DOCS, NEED_BY, OUT, RECEIPT_CUTOFF, backend, read, write_json

qc = {}
site = read('dim_site'); item = read('dim_item'); hub = read('dim_hub'); alias = read('site_alias')
cust = read('dim_customer'); sup = read('dim_supplier'); src = read('sourcing')

# ---------------- inventory (SOP-114: status 10 only; CS -> EA by case_qty; WH alias -> site) ----------------
inv = read('inv_snapshot')
qc['inv_rows'] = len(inv); qc['inv_snap_dates'] = sorted(inv.snap_dt.unique().tolist())
inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
qc['inv_unmapped_locations'] = int(inv.site_id.isna().sum())
inv = inv.merge(item[['item_id', 'item_cd', 'case_qty']], on='item_cd', how='left')
qc['inv_unmapped_items'] = int(inv.item_id.isna().sum())
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
qc['inv_negative_qty_rows'] = int((inv.qty < 0).sum())
qc['inv_ea_by_status'] = {str(k): int(v) for k, v in inv.groupby('inv_stat_cd').qty_ea.sum().items()}
qc['inv_case_rows_converted'] = int((inv.uom_cd == 'CS').sum())
qc['usable_if_cases_not_converted_ea'] = int(inv.loc[inv.inv_stat_cd == 10, 'qty'].sum())
usable = inv[inv.inv_stat_cd == 10].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'usable_ea'})
not_usable = inv[inv.inv_stat_cd != 10].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'not_usable_ea'})

# ---------------- contracts: priority-one accounts (Commercial Contracts amendments) ----------------
contracts = []
for p in sorted(DOCS.glob('DOC-*.md')):
    t = p.read_text()
    if not t.startswith('# Amendment: service terms'):
        continue
    m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one account', t)
    contracts.append({'doc': p.stem, 'date': re.search(r'Date: (\S+)', t).group(1), 'effective': m.group(1), 'cust_nm': m.group(2)})
contracts = pd.DataFrame(contracts).merge(cust, on='cust_nm', how='left')
contracts['in_force_by_need_by'] = contracts.effective <= NEED_BY
priority_ids = set(contracts.loc[contracts.in_force_by_need_by, 'cust_id'].astype(int))

# ---------------- firm demand (R + STD, req_dt <= need-by) ----------------
hdr = read('so_hdr'); line = read('so_line')
so = line.merge(hdr, on='so_id', how='left')
qc['so_lines'] = len(so); qc['so_lines_orphan'] = int(so.cust_id.isna().sum())
qc['so_lines_by_status_type'] = {f'{a}/{b}': int(v) for (a, b), v in so.groupby(['status_cd', 'ord_type_cd']).size().items()}
due = so.req_dt <= NEED_BY
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & due].copy()
firm['priority'] = firm.cust_id.isin(priority_ids)
qc['firm_due_lines'] = len(firm); qc['firm_due_units'] = int(firm.qty_ord.sum())
qc['excluded_due_units'] = {'tentative_P': int(so[(so.status_cd == 'P') & due].qty_ord.sum()),
                            'cancelled_C': int(so[(so.status_cd == 'C') & due].qty_ord.sum()),
                            'internal_INT_R': int(so[(so.status_cd == 'R') & (so.ord_type_cd == 'INT') & due].qty_ord.sum())}
qc['firm_due_past_due_lines'] = int((firm.req_dt < AS_OF).sum())
qc['priority_firm_due'] = firm[firm.priority].groupby('cust_id').agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index().to_dict('records')
fd = firm.groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum')).reset_index()
fdp = firm[firm.priority].groupby(['site_id', 'item_id']).agg(firm_due_priority=('qty_ord', 'sum')).reset_index()
firm.to_parquet(OUT / 'q1_firm_lines.parquet', index=False)

# ---------------- supply: ASN + supplier notice KCL-2026-118 (DOC-07593) + correction R1 (DOC-07361) ----------------
asn = read('asn')
pat = re.compile(r'^- ASN (\d+)(?: \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\))?: (?:(\d+) -> )?(\d+) units', re.M)
def parse(doc):
    return pd.DataFrame([dict(asn_id=int(a), hub_cd=h, item_cd=i, old=int(o) if o else None, new=int(n))
                         for a, h, i, o, n in pat.findall((DOCS / f'{doc}.md').read_text())])
notice, corr = parse('DOC-07593'), parse('DOC-07361')
chk = notice.merge(asn, on='asn_id', how='left').merge(hub.rename(columns={'hub_cd': 'hub_cd_tbl'}), on='hub_id', how='left').merge(item[['item_id', 'item_cd']], on='item_id', how='left', suffixes=('', '_tbl'))
qc['notice_lines'] = len(notice); qc['correction_lines'] = len(corr)
qc['notice_asn_not_found'] = int(chk.qty_ship.isna().sum())
qc['notice_hub_mismatch'] = int((chk.hub_cd != chk.hub_cd_tbl).sum())
qc['notice_item_mismatch'] = int((chk.item_cd != chk.item_cd_tbl).sum())
qc['notice_old_qty_mismatch'] = int((chk.old != chk.qty_ship).sum())
qc['notice_supplier_ids'] = sorted(chk.sup_id.dropna().astype(int).unique().tolist())
qc['correction_asn_not_in_notice'] = int((~corr.asn_id.isin(notice.asn_id)).sum())
asn = asn.merge(notice[['asn_id', 'new']].rename(columns={'new': 'qty_notice'}), on='asn_id', how='left')
asn = asn.merge(corr[['asn_id', 'new']].rename(columns={'new': 'qty_correction'}), on='asn_id', how='left')
asn['qty_governing'] = asn.qty_correction.fillna(asn.qty_notice).fillna(asn.qty_ship).astype(int)
asn['governed_by'] = 'ASN table'
asn.loc[asn.qty_notice.notna(), 'governed_by'] = 'DOC-07593 KCL-2026-118'
asn.loc[asn.qty_correction.notna(), 'governed_by'] = 'DOC-07361 KCL-2026-118-R1'
asn['in_window'] = asn.eta_dt <= RECEIPT_CUTOFF
asn = asn.merge(item[['item_id', 'family_cd']], on='item_id').merge(hub[['hub_id', 'hub_cd']], on='hub_id')
asn.to_csv(OUT / 'q1_asn_revised.csv', index=False)
qc['asn_dup_hub_item'] = int(asn.duplicated(['hub_id', 'item_id']).sum())
qc['asn_eta_in_past'] = int((asn.eta_dt < AS_OF).sum())
win = asn[asn.in_window]
supply = win.groupby(['hub_id', 'item_id', 'family_cd', 'sup_id'], as_index=False).agg(
    asn_qty=('qty_ship', 'sum'), arriving=('qty_governing', 'sum'))
supply.to_parquet(OUT / 'q1_hub_item_supply.parquet', index=False)

# ---------------- site x item base ----------------
fc = read('fcst_weekly')
fc1 = fc[fc.wk_start == NEED_BY][['site_id', 'item_id', 'qty_fcst']].rename(columns={'qty_fcst': 'fcst_wk1_base'})
base = (usable.merge(fd, how='outer', on=['site_id', 'item_id']).merge(fdp, how='outer', on=['site_id', 'item_id'])
        .merge(not_usable, how='outer', on=['site_id', 'item_id']).merge(fc1, how='outer', on=['site_id', 'item_id']))
base = base.fillna(0)
base = base.merge(site[['site_id', 'hub_id', 'region_cd']], on='site_id', how='left').merge(item[['item_id', 'family_cd', 'case_qty']], on='item_id', how='left')
for c in ['usable_ea', 'firm_due', 'firm_due_priority', 'not_usable_ea', 'fcst_wk1_base']:
    base[c] = base[c].astype(int)
base['net_firm_need'] = (base.firm_due - base.usable_ea).clip(lower=0)
base['net_priority_need'] = (base.firm_due_priority - base.usable_ea).clip(lower=0)
base.to_parquet(OUT / 'q1_site_item.parquet', index=False)
qc['site_item_rows'] = len(base)
qc['firm_due_site_items'] = int((base.firm_due > 0).sum())

# ---------------- summaries ----------------
fam_sup = win.groupby(['family_cd', 'sup_id']).agg(asn_qty=('qty_ship', 'sum'), arriving=('qty_governing', 'sum')).reset_index()
fam_need = base.groupby('family_cd').agg(usable=('usable_ea', 'sum'), firm_due=('firm_due', 'sum'), net_firm_need=('net_firm_need', 'sum'),
                                         priority_due=('firm_due_priority', 'sum'), fcst_wk1=('fcst_wk1_base', 'sum')).reset_index()
kes = asn[asn.sup_id == 1]
summary = {
    'backend': backend('cuDF'), 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'qc': qc,
    'stock_ea': {'usable_status10': int(base.usable_ea.sum()), 'not_usable_status_20_30_40': int(base.not_usable_ea.sum())},
    'firm_due_units': int(base.firm_due.sum()), 'net_firm_need_after_stock': int(base.net_firm_need.sum()),
    'supply_in_window': {'asn_original': int(win.qty_ship.sum()), 'governing': int(win.qty_governing.sum()),
                         'cut_units': int(win.qty_ship.sum() - win.qty_governing.sum())},
    'supply_out_of_window_governing': int(asn.loc[~asn.in_window, 'qty_governing'].sum()),
    'kestrel': {'asns': len(kes), 'asns_revised': int(kes.qty_notice.notna().sum()),
                'hubs_revised': sorted(kes.loc[kes.qty_notice.notna(), 'hub_cd'].unique().tolist()),
                'hubs_not_mentioned': sorted(kes.loc[kes.qty_notice.isna(), 'hub_cd'].unique().tolist()),
                'in_window_original': int(kes[kes.in_window].qty_ship.sum()), 'in_window_governing': int(kes[kes.in_window].qty_governing.sum()),
                'notice_ratio': round(float(kes.qty_notice.sum() / kes.loc[kes.qty_notice.notna(), 'qty_ship'].sum()), 4),
                'hub18_ratio_after_correction': round(float(kes[kes.hub_id == 18].qty_governing.sum() / kes[kes.hub_id == 18].qty_ship.sum()), 4)},
    'by_family_supplier_in_window': fam_sup.to_dict('records'),
    'by_family_need': fam_need.to_dict('records'),
    'contracts': contracts.to_dict('records'),
}
write_json('q1_summary.json', summary)
print(pd.Series(qc).to_string()[:3000])
print(fam_sup.to_string()); print(fam_need.to_string()); print(summary['kestrel']); print(summary['supply_in_window'])
