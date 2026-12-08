# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: usable stock, firm due orders, expected supply (ASN + supplier notices), priority contracts, quotes."""
import re
import pandas as pd
from common import *

docs = DATA / 'docs'
# ---------- reference data
site = sql('select site_id, site_cd, hub_id from dim_site')
hub = sql('select hub_id, hub_cd from dim_hub')
item = sql('select item_id, item_cd, family_cd, case_qty from dim_item')
alias = sql('select alias_cd, site_id, system_cd from site_alias')

# ---------- usable stock (SOP-114, DOC-05444): status 10 only, CS -> EA via case_qty, WH- codes via site_alias
inv = sql('select loc_cd, item_cd, snap_dt, inv_stat_cd, qty, uom_cd from inv_snapshot')
inv = inv.merge(alias, left_on='loc_cd', right_on='alias_cd', how='left').merge(item, on='item_cd', how='left')
assert inv.site_id.notna().all() and inv.item_id.notna().all()
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
inv_stat = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id']).qty_ea.sum().rename('usable_stock').reset_index()
naive_stock_all_ea_as_is = int(inv.qty.sum())

# ---------- priority contracts (amendments)
prio_docs = []
for p in sorted(docs.glob('*.md')):
    t = p.read_text()
    if t.startswith('# Amendment: service terms'):
        name = re.search(r'service terms for (.+)', t).group(1).strip()
        date = re.search(r'Date: (\S+)', t).group(1)
        eff = re.search(r'Effective (\d{4}-\d{2}-\d{2})', t).group(1)
        prio_docs.append({'doc': p.stem, 'customer': name, 'doc_date': date, 'effective': eff,
                          'in_force_by_need_by': eff <= NEED_BY})
prio_docs = pd.DataFrame(prio_docs)
cust = sql('select cust_id, cust_nm, tier_cd from dim_customer')
prio_docs = prio_docs.merge(cust, left_on='customer', right_on='cust_nm', how='left')
contract_prio_ids = set(prio_docs.loc[prio_docs.in_force_by_need_by, 'cust_id'].astype(int))

# ---------- firm demand (SOP-114): header R + STD, req_dt <= need-by
so = sql('''select l.so_id, l.line_no, l.item_id, l.qty_ord, l.req_dt, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd
            from so_line l join so_hdr h using(so_id)''')
so_mix = so.assign(in_window=so.req_dt <= NEED_BY).groupby(['status_cd', 'ord_type_cd', 'in_window']).qty_ord.agg(['size', 'sum']).reset_index()
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].copy()
firm = firm.merge(cust[['cust_id', 'tier_cd']], on='cust_id')
firm['contract_priority'] = firm.cust_id.isin(contract_prio_ids)
firm['master_p1'] = firm.tier_cd == 'P1'
firm['priority'] = firm.contract_priority | firm.master_p1
firm['past_due'] = firm.req_dt < AS_OF
write_csv(firm, 'q1_firm_lines.csv')
fd = firm.groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum')).reset_index()
fdp = firm[firm.priority].groupby(['site_id', 'item_id']).qty_ord.sum().rename('firm_due_priority').reset_index()
fdc = firm[firm.contract_priority].groupby(['site_id', 'item_id']).qty_ord.sum().rename('firm_due_contract').reset_index()

# ---------- advisory forecast (BASE), first week 2026-11-02
fc = sql("select site_id, item_id, qty_fcst as fcst_base_wk1 from fcst_weekly where wk_start = ?", (NEED_BY,))

# ---------- supply: ASN + formal notice + correction
asn = sql('select asn_id, sup_id, hub_id, item_id, qty_ship, eta_dt, status_cd from asn')
notice, corr, notice_meta = {}, {}, {}
for p in sorted(docs.glob('*.md')):
    t = p.read_text()
    if t.startswith('# Formal notice KCL-2026-118'):
        notice_meta['notice'] = {'doc': p.stem, 'date': re.search(r'Date: (\S+)', t).group(1)}
        for a, h, it, old, new in re.findall(r'- ASN (\d+) \((\S+), item (\S+)\): (\d+) -> (\d+) units', t):
            notice[int(a)] = (h, it, int(old), int(new))
    elif t.startswith('# Correction KCL-2026-118-R1'):
        notice_meta['correction'] = {'doc': p.stem, 'date': re.search(r'Date: (\S+)', t).group(1)}
        for a, new in re.findall(r'- ASN (\d+): (\d+) units', t):
            corr[int(a)] = int(new)
nt = pd.DataFrame([(k, *v) for k, v in notice.items()], columns=['asn_id', 'n_hub_cd', 'n_item_cd', 'n_old', 'qty_notice'])
ct = pd.DataFrame(list(corr.items()), columns=['asn_id', 'qty_correction'])
asn = asn.merge(nt, on='asn_id', how='left').merge(ct, on='asn_id', how='left').merge(hub, on='hub_id').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id')
# consistency checks of notice vs ASN
m = asn.qty_notice.notna()
checks = {
    'notice_lines': int(len(nt)), 'correction_lines': int(len(ct)),
    'notice_asn_found': int(m.sum()),
    'notice_old_qty_matches_asn': int((asn.loc[m, 'n_old'] == asn.loc[m, 'qty_ship']).sum()),
    'notice_hub_item_matches_asn': int(((asn.loc[m, 'n_hub_cd'] == asn.loc[m, 'hub_cd']) & (asn.loc[m, 'n_item_cd'] == asn.loc[m, 'item_cd'])).sum()),
    'notice_all_kestrel': bool((asn.loc[m, 'sup_id'] == KESTREL_SUP_ID).all()),
    'correction_all_in_notice': bool(ct.asn_id.isin(nt.asn_id).all()),
    'correction_hubs': sorted(asn.loc[asn.qty_correction.notna(), 'hub_cd'].unique().tolist()),
    'kestrel_asn_total': int((asn.sup_id == KESTREL_SUP_ID).sum()),
    'kestrel_asn_not_in_notice': int(((asn.sup_id == KESTREL_SUP_ID) & ~m).sum()),
    'kestrel_asn_not_in_notice_eta_by_cutoff': int(((asn.sup_id == KESTREL_SUP_ID) & ~m & (asn.eta_dt <= RECEIPT_CUTOFF)).sum()),
}
# authority: correction (10-25) > formal notice (10-24, "binding for planning") > ASN (not updated for revisions, SOP-114)
asn['qty_revised'] = asn.qty_correction.fillna(asn.qty_notice).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = 'ASN'
asn.loc[asn.qty_notice.notna(), 'qty_source'] = 'KCL-2026-118 (DOC-07593)'
asn.loc[asn.qty_correction.notna(), 'qty_source'] = 'KCL-2026-118-R1 (DOC-07361)'
asn['qty_notice_only'] = asn.qty_notice.fillna(asn.qty_ship).astype(int)  # used for a downside scenario (correction fails)
asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
write_csv(asn, 'q1_asn_revised.csv')
arr = asn[asn.arrives_by_cutoff]
supply = arr.groupby(['hub_id', 'item_id', 'sup_id']).agg(qty_asn=('qty_ship', 'sum'), qty_revised=('qty_revised', 'sum'), qty_notice_only=('qty_notice_only', 'sum')).reset_index()
write_csv(supply, 'q1_supply_hub_item.csv')

# ---------- site-item base table
keys = pd.concat([stock[['site_id', 'item_id']], fd[['site_id', 'item_id']], fc[['site_id', 'item_id']],
                  sql('select site_id, item_id from alloc_line where plan_id=2')]).drop_duplicates()
base = (keys.merge(site[['site_id', 'hub_id']], on='site_id').merge(item[['item_id', 'family_cd']], on='item_id')
        .merge(stock, how='left').merge(fd, how='left').merge(fdp, how='left').merge(fdc, how='left').merge(fc, how='left'))
for c in ['usable_stock', 'firm_due', 'firm_due_priority', 'firm_due_contract']:
    base[c] = base[c].fillna(0).astype(int)
base['fcst_base_wk1'] = base.fcst_base_wk1.fillna(0).astype(int)
write_csv(base, 'q1_site_item_base.csv')

fam_supply = arr.groupby(['family_cd']).agg(asn=('qty_ship', 'sum'), revised=('qty_revised', 'sum')).reset_index()
fam_supply['cut_pct'] = 1 - fam_supply.revised / fam_supply.asn
quotes = []
for p in sorted(docs.glob('*.md')):
    t = p.read_text()
    if t.startswith('# Expedite quotation'):
        mm = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\S+)\.', t)
        quotes.append({'doc': p.stem, 'from': re.search(r'From: (.+)', t).group(1), 'date': re.search(r'Date: (\S+)', t).group(1),
                       'units': int(mm.group(1)), 'family': mm.group(2), 'usd_per_unit': int(mm.group(3)), 'valid_until': mm.group(4),
                       'valid_as_of': mm.group(4) >= AS_OF})
summary = {
    'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'inventory_by_status_uom': inv_stat.to_dict('records'),
    'usable_stock_ea_total': int(stock.usable_stock.sum()),
    'naive_sum_all_status_raw_qty': naive_stock_all_ea_as_is,
    'sales_orders_by_status_type_window': so_mix.to_dict('records'),
    'firm_due_lines': int(len(firm)), 'firm_due_units': int(firm.qty_ord.sum()),
    'firm_due_past_due_units': int(firm.loc[firm.past_due, 'qty_ord'].sum()),
    'firm_due_priority_units(master P1 + contract)': int(firm.loc[firm.priority, 'qty_ord'].sum()),
    'firm_due_master_p1_units': int(firm.loc[firm.master_p1, 'qty_ord'].sum()),
    'firm_due_contract_priority_units': int(firm.loc[firm.contract_priority, 'qty_ord'].sum()),
    'contract_priority_firm_lines': firm[firm.contract_priority][['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt']].to_dict('records'),
    'priority_amendments': prio_docs.to_dict('records'),
    'forecast_base_wk1_units': int(fc.fcst_base_wk1.sum()),
    'asn_all_units': int(asn.qty_ship.sum()), 'asn_arriving_by_cutoff_units': int(arr.qty_ship.sum()),
    'revised_arriving_by_cutoff_units': int(arr.qty_revised.sum()),
    'notice_only_arriving_by_cutoff_units': int(arr.qty_notice_only.sum()),
    'supply_by_family': fam_supply.to_dict('records'),
    'kestrel_arriving': {'asn': int(arr.loc[arr.sup_id == 1, 'qty_ship'].sum()), 'revised': int(arr.loc[arr.sup_id == 1, 'qty_revised'].sum())},
    'notice_checks': checks, 'notice_docs': notice_meta,
    'expedite_quotes': quotes,
}
write_json('q1_summary.json', summary)
print(json.dumps({k: v for k, v in summary.items() if k not in ('inventory_by_status_uom', 'contract_priority_firm_lines', 'sales_orders_by_status_type_window')}, indent=1, default=str))
print(inv_stat); print(so_mix)
print(firm[firm.contract_priority])
