# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: build the decision inputs as of 2026-10-26 for need-by 2026-11-02.

Sources: data/csv (same tables as warehouse.sqlite) and the documents retrieved by q0_retrieve_docs.py
(SOP-114 DOC-03166, KCL-2026-118 DOC-04067, KCL-2026-118-R1 DOC-05188, DOC-02499 informal email).
pandas only (CPU control for cuDF; runs unchanged under `python -m cudf.pandas`).
Outputs: outputs/q1_*.csv/json.
"""
import json, re
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
CSV, DOCS, OUT = RUN / 'data' / 'csv', RUN / 'data' / 'docs', RUN / 'outputs'
BACKEND = f'pandas {pd.__version__}, CPU control for cuDF'
AS_OF, NEED_BY, RECEIPT_CUTOFF = '2026-10-26', '2026-11-02', '2026-11-01'

item = pd.read_csv(CSV / 'dim_item.csv')
site = pd.read_csv(CSV / 'dim_site.csv')
hub = pd.read_csv(CSV / 'dim_hub.csv')
alias = pd.read_csv(CSV / 'site_alias.csv')
sup = pd.read_csv(CSV / 'dim_supplier.csv')
src = pd.read_csv(CSV / 'sourcing.csv')

# ---------------- usable stock (SOP-114: status 10 only, CS -> EA via case_qty, WH- codes via site_alias)
inv = pd.read_csv(CSV / 'inv_snapshot.csv')
inv = inv.merge(item[['item_id', 'item_cd', 'case_qty', 'family_cd']], on='item_cd', how='left', validate='m:1')
inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left', validate='m:1')
assert inv.item_id.notna().all() and inv.site_id.notna().all()
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
inv_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
usable = (inv[inv.inv_stat_cd == 10].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum()
          .rename(columns={'qty_ea': 'usable_ea'}))
naive_usable = int(inv.qty.sum())  # what a naive sum (all statuses, no case conversion) would give
usable.to_csv(OUT / 'q1_usable_stock.csv', index=False)

# ---------------- firm due orders (SOP-114: hdr R + STD, req_dt <= need-by)
hdr = pd.read_csv(CSV / 'so_hdr.csv'); line = pd.read_csv(CSV / 'so_line.csv')
so = line.merge(hdr, on='so_id', how='left', validate='m:1')
so['due'] = so.req_dt <= NEED_BY
so_summary = so.groupby(['status_cd', 'ord_type_cd', 'due']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & so.due]
firm[['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'ord_dt']].to_csv(OUT / 'q1_firm_due_lines.csv', index=False)
firm_si = firm.groupby(['site_id', 'item_id'], as_index=False).qty_ord.sum().rename(columns={'qty_ord': 'firm_due'})
firm_si.to_csv(OUT / 'q1_firm_due.csv', index=False)
tentative = so[(so.status_cd == 'P') & (so.ord_type_cd == 'STD') & so.due].qty_ord.sum()

# ---------------- supply: ASN with supplier notice revisions (formal notice governs; correction overrides)
asn = pd.read_csv(CSV / 'asn.csv')
notice = (DOCS / 'DOC-04067.md').read_text()
corr = (DOCS / 'DOC-05188.md').read_text()
rev = pd.DataFrame([dict(asn_id=int(a), hub_cd=h, item_cd=i, notice_old=int(o), notice_new=int(n))
                    for a, h, i, o, n in re.findall(r'ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+)', notice)])
cor = pd.DataFrame([dict(asn_id=int(a), corr_new=int(n)) for a, n in re.findall(r'- ASN (\d+): (\d+) units', corr)])
assert rev.asn_id.is_unique and cor.asn_id.is_unique
a = asn.merge(hub, on='hub_id').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id')
chk = rev.merge(a, on='asn_id', how='left', validate='1:1')
notice_checks = {
    'notice_lines': len(rev), 'notice_asn_not_in_table': int(chk.qty_ship.isna().sum()),
    'notice_hub_or_item_mismatch': int(((chk.hub_cd_x != chk.hub_cd_y) | (chk.item_cd_x != chk.item_cd_y)).sum()),
    'notice_old_qty_mismatch': int((chk.notice_old != chk.qty_ship).sum()),
    'notice_not_kestrel': int((chk.sup_id != 1).sum()),
    'notice_eta_range': [chk.eta_dt.min(), chk.eta_dt.max()],
    'correction_lines': len(cor), 'correction_not_in_notice': int((~cor.asn_id.isin(rev.asn_id)).sum()),
    'correction_hubs': sorted(a[a.asn_id.isin(cor.asn_id)].hub_cd.unique().tolist()),
    'correction_above_original': int((cor.merge(a, on='asn_id').eval('corr_new > qty_ship')).sum()),
}
a = a.merge(rev[['asn_id', 'notice_new']], on='asn_id', how='left').merge(cor, on='asn_id', how='left')
a['qty_expected'] = a.corr_new.fillna(a.notice_new).fillna(a.qty_ship).astype(int)
a['qty_source'] = 'asn_table'
a.loc[a.notice_new.notna(), 'qty_source'] = 'KCL-2026-118 (DOC-04067)'
a.loc[a.corr_new.notna(), 'qty_source'] = 'KCL-2026-118-R1 (DOC-05188)'
a['arrives_by_cutoff'] = a.eta_dt <= RECEIPT_CUTOFF
a['kestrel'] = a.sup_id == 1
k_unrevised = a[a.kestrel & a.notice_new.isna()]
notice_checks['kestrel_asn_unrevised_by_eta'] = k_unrevised.groupby('eta_dt').size().to_dict()
a[['asn_id', 'sup_id', 'hub_id', 'hub_cd', 'item_id', 'family_cd', 'eta_dt', 'qty_ship', 'notice_new', 'corr_new',
   'qty_expected', 'qty_source', 'arrives_by_cutoff']].to_csv(OUT / 'q1_asn_expected.csv', index=False)
arr = a[a.arrives_by_cutoff]
supply_hi = arr.groupby(['hub_id', 'item_id'], as_index=False).agg(asn_original=('qty_ship', 'sum'), arriving=('qty_expected', 'sum'),
                                                                     kestrel_arriving=('qty_expected', lambda s: s[arr.loc[s.index, 'kestrel']].sum()))
supply_hi.to_csv(OUT / 'q1_supply_hub_item.csv', index=False)

# informal email: ~one third short on frames/sensors -> compare to formal cut
k_arr = arr[arr.kestrel]
cut_pct_notice = 1 - k_arr.qty_expected.sum() / k_arr.qty_ship.sum()

# sourcing dependence on Kestrel
dep = src.merge(sup, on='sup_id')
kestrel_fams = sorted(dep[dep.sup_id == 1].family_cd.unique())

# summaries by family
si = site[['site_id', 'hub_id']]
st_f = usable.merge(item[['item_id', 'family_cd']], on='item_id').groupby('family_cd').usable_ea.sum()
fd_f = firm_si.merge(item[['item_id', 'family_cd']], on='item_id').groupby('family_cd').firm_due.sum()
sp = arr.groupby('family_cd').agg(asn_original=('qty_ship', 'sum'), arriving=('qty_expected', 'sum'))
fam = pd.concat([st_f, fd_f, sp], axis=1).fillna(0).astype(int)
fam['cover_ratio'] = ((fam.usable_ea + fam.arriving) / fam.firm_due).round(3)
fam.reset_index().to_csv(OUT / 'q1_family_summary.csv', index=False)

fc = pd.read_csv(CSV / 'fcst_weekly.csv')
summary = {
    'backend': BACKEND, 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'sources': {'rules': 'SOP-114 DOC-03166', 'supplier_cut': 'KCL-2026-118 DOC-04067 (formal, binding)',
                'correction': 'KCL-2026-118-R1 DOC-05188 (formal, later, overrides notice for listed ASNs)',
                'informal': 'DOC-02499 email (advisory only, superseded by formal notice)'},
    'inventory_by_status_uom': inv_status.to_dict('records'),
    'usable_stock_ea': int(usable.usable_ea.sum()), 'naive_all_status_raw_sum': naive_usable,
    'sales_orders_by_status_type_due': so_summary.to_dict('records'),
    'firm_due_units': int(firm_si.firm_due.sum()), 'firm_due_lines': len(firm), 'firm_due_site_items': len(firm_si),
    'tentative_P_STD_due_units_excluded': int(tentative),
    'asn_rows': len(a), 'asn_arriving_rows': len(arr), 'asn_arriving_original_units': int(arr.qty_ship.sum()),
    'asn_arriving_expected_units': int(arr.qty_expected.sum()),
    'kestrel_arriving_original': int(k_arr.qty_ship.sum()), 'kestrel_arriving_expected': int(k_arr.qty_expected.sum()),
    'kestrel_cut_pct_by_cutoff': round(cut_pct_notice, 4), 'informal_email_claim': 'roughly one third short on frames and sensors',
    'kestrel_families': kestrel_fams, 'notice_checks': notice_checks,
    'forecast': {'rows': len(fc), 'weeks': sorted(fc.wk_start.unique().tolist()), 'model_cd': fc.model_cd.unique().tolist(),
                 'note': 'advisory; starts at need-by week 2026-11-02'},
    'family_summary': fam.reset_index().to_dict('records'),
}
json.dump(summary, open(OUT / 'q1_summary.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in summary.items() if k not in ('family_summary', 'inventory_by_status_uom', 'sales_orders_by_status_type_due')}, indent=1, default=str))
print(fam)
