# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Build the governed input tables (stock, firm due orders, expected supply)
and the document register. Rules from SOP-114 (DOC-07120); supplier quantities from KCL-2026-118 (DOC-05691)
as corrected by KCL-2026-118-R1 (DOC-01483)."""
import re

import pandas as pd

from common import AS_OF, DOCS, NEED_BY, OUT, RECEIPT_CUTOFF, backend, q, write_json

# ---------------- stock (SOP-114: status 10 only; CS -> EA via case_qty; WH- alias -> site) ----------------
inv = q('select * from inv_snapshot')
item = q('select * from dim_item')
alias = q('select * from site_alias')
site = q('select * from dim_site')
inv = inv.merge(item[['item_id', 'item_cd', 'case_qty', 'family_cd']], on='item_cd', how='left')
inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left')
assert inv.item_id.notna().all() and inv.site_id.notna().all()
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
inv_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = (inv[inv.inv_stat_cd == '10'].groupby(['site_id', 'item_id']).qty_ea.sum().rename('usable_ea').reset_index())
naive_stock = int(inv.qty.sum())  # what you'd get ignoring status and UOM
stock.to_parquet(OUT / 'q1_stock_usable.parquet', index=False)

# ---------------- firm due orders ----------------
hdr = q('select * from so_hdr')
line = q('select * from so_line')
cust = q('select * from dim_customer')
so = line.merge(hdr, on='so_id').merge(cust[['cust_id', 'cust_nm', 'tier_cd']], on='cust_id', how='left')

# contract amendments (Commercial Contracts) -> priority-one, if effective by the need-by date
amend = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    if t.startswith('# Amendment: service terms'):
        m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one', t)
        cid = int(m.group(2).split()[-1])
        amend.append({'doc': f.stem, 'cust_nm': m.group(2), 'cust_id': cid, 'effective': m.group(1),
                      'in_force_by_need_by': m.group(1) <= NEED_BY,
                      'table_tier': cust.set_index('cust_id').tier_cd.get(cid)})
amend = pd.DataFrame(amend)
p1_ids = set(cust.loc[cust.tier_cd == 'P1', 'cust_id']) | set(amend.loc[amend.in_force_by_need_by, 'cust_id'])
so['priority1'] = so.cust_id.isin(p1_ids)

so['class'] = 'other'
so.loc[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY), 'class'] = 'firm_due'
so.loc[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt > NEED_BY), 'class'] = 'firm_after_need_by'
so.loc[so.status_cd == 'P', 'class'] = 'tentative_P'
so.loc[so.status_cd == 'C', 'class'] = 'cancelled_C'
so.loc[(so.ord_type_cd == 'INT') & (so.status_cd != 'C'), 'class'] = 'internal_transfer_INT'
order_classes = so.groupby('class').agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()

firm = so[so['class'] == 'firm_due']
dem = (firm.assign(p1_units=firm.qty_ord.where(firm.priority1, 0))
       .groupby(['site_id', 'item_id']).agg(firm_due=('qty_ord', 'sum'), firm_due_p1=('p1_units', 'sum')).reset_index())
dem.to_parquet(OUT / 'q1_firm_due.parquet', index=False)
firm[['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'priority1']].to_parquet(OUT / 'q1_firm_due_lines.parquet', index=False)
amend_orders = firm[firm.cust_id.isin(amend.cust_id)].groupby('cust_id').agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
amend = amend.merge(amend_orders, on='cust_id', how='left').fillna({'lines': 0, 'units': 0})

# ---------------- expected supply (ASN, revised by formal notices) ----------------
asn = q('select a.*, h.hub_cd, i.item_cd, i.family_cd from asn a join dim_hub h using(hub_id) join dim_item i using(item_id)')
pat = r'- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units'
notice = pd.DataFrame(re.findall(pat, (DOCS / 'DOC-05691.md').read_text()),
                      columns=['asn_id', 'n_hub_cd', 'n_item_cd', 'n_old', 'n_new']).astype({'asn_id': int, 'n_old': int, 'n_new': int})
r1 = pd.DataFrame(re.findall(r'- ASN (\d+): (\d+) units', (DOCS / 'DOC-01483.md').read_text()), columns=['asn_id', 'r1_qty']).astype(int)
asn = asn.merge(notice, on='asn_id', how='left').merge(r1, on='asn_id', how='left')
chk = asn[asn.n_new.notna()]
notice_checks = {'notice_lines': len(notice), 'notice_lines_matched_to_asn': int(len(chk)),
                 'hub_mismatch': int((chk.n_hub_cd != chk.hub_cd).sum()), 'item_mismatch': int((chk.n_item_cd != chk.item_cd).sum()),
                 'old_qty_mismatch': int((chk.n_old != chk.qty_ship).sum()), 'non_kestrel': int((chk.sup_id != 1).sum()),
                 'r1_lines': len(r1), 'r1_matched': int(asn.r1_qty.notna().sum()),
                 'r1_outside_HUB-CE-18': int((asn[asn.r1_qty.notna()].hub_cd != 'HUB-CE-18').sum()),
                 'notice_cut_ratio_mean': round(float((chk.n_new / chk.n_old).mean()), 4),
                 'r1_ratio_mean': round(float((asn.r1_qty / asn.qty_ship).dropna().mean()), 4)}
asn['qty_expected'] = asn.r1_qty.fillna(asn.n_new).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = 'ASN table'
asn.loc[asn.n_new.notna(), 'qty_source'] = 'KCL-2026-118 (DOC-05691)'
asn.loc[asn.r1_qty.notna(), 'qty_source'] = 'KCL-2026-118-R1 (DOC-01483)'
asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
asn.to_parquet(OUT / 'q1_asn_revised.parquet', index=False)
supply = asn[asn.arrives_by_cutoff].groupby(['hub_id', 'item_id', 'sup_id', 'family_cd']).agg(
    asn_qty=('qty_ship', 'sum'), expected_qty=('qty_expected', 'sum')).reset_index()
supply.to_parquet(OUT / 'q1_supply_by_cutoff.parquet', index=False)
supply_summary = (asn.groupby(['arrives_by_cutoff', 'qty_source']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'),
                  expected_qty=('qty_expected', 'sum')).reset_index())
kestrel_by_hub = (asn[asn.sup_id == 1].assign(hub_grp=lambda d: d.hub_id.map(lambda h: 'hubs 1-17' if h < 18 else ('hub 18 (CE-18)' if h == 18 else 'hubs 19-30 (no notice)')))
                  .groupby(['hub_grp', 'arrives_by_cutoff']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), expected_qty=('qty_expected', 'sum')).reset_index())

# ---------------- plans, forecast, history coverage ----------------
plans = q('select * from alloc_plan')
fc = q("select wk_start, model_cd, count(*) n, sum(qty_fcst) qty from fcst_weekly group by 1,2")
hist = q('select min(wk_start) first_wk, max(wk_start) last_wk, count(*) n from sales_hist_wk')

# ---------------- document register ----------------
register = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    if '\nRoutine ' in t:
        continue
    title = t.splitlines()[0].lstrip('# ')
    frm = re.search(r'From: (.+)', t).group(1)
    dt = re.search(r'Date: (\S+)', t).group(1)
    register.append({'doc': f.stem, 'title': title, 'from': frm, 'date': dt})
routine = sum(1 for f in DOCS.glob('*.md') if '\nRoutine ' in f.read_text())
quotes = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    m = re.search(r'From: (.+) Sales.*?expedite (\d+) (\w+) units at USD (\d+) per unit.*?valid until (\S+?)\.', t, re.S)
    if m:
        quotes.append({'doc': f.stem, 'supplier': m.group(1), 'units': int(m.group(2)), 'family': m.group(3).upper(),
                       'usd_per_unit': int(m.group(4)), 'valid_until': m.group(5), 'valid_as_of': m.group(5) >= AS_OF})
quotes = pd.DataFrame(quotes)
sup = q('select * from dim_supplier')
src = q('select distinct sup_id from sourcing')
quotes['in_dim_supplier'] = quotes.supplier.isin(sup.sup_nm)
quotes['in_sourcing_table'] = quotes.supplier.map(sup.set_index('sup_nm').sup_id).isin(src.sup_id)
quotes.to_csv(OUT / 'q1_expedite_quotes.csv', index=False)

result = {
    'backend': backend('cuDF'), 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'stock': {'inventory_by_status_uom': inv_status.to_dict('records'),
              'usable_ea_total': int(stock.usable_ea.sum()), 'usable_site_items': len(stock),
              'naive_sum_all_status_mixed_uom': naive_stock},
    'orders': {'classes': order_classes.to_dict('records'), 'firm_due_units': int(dem.firm_due.sum()),
               'firm_due_p1_units': int(dem.firm_due_p1.sum()), 'firm_due_site_items': len(dem),
               'p1_customers_from_table': int((cust.tier_cd == 'P1').sum())},
    'contract_amendments': amend.to_dict('records'),
    'supply': {'summary': supply_summary.to_dict('records'), 'kestrel_by_hub_group': kestrel_by_hub.to_dict('records'),
               'notice_checks': notice_checks,
               'by_cutoff_asn_qty': int(supply.asn_qty.sum()), 'by_cutoff_expected_qty': int(supply.expected_qty.sum())},
    'plans': plans.to_dict('records'), 'forecast_weeks': fc.to_dict('records'), 'sales_history': hist.to_dict('records')[0],
    'expedite_quotes': quotes.to_dict('records'),
    'documents': {'non_routine': register, 'routine_count': routine},
}
write_json('q1_inputs.json', result)
print(pd.DataFrame(register).to_string())
print(order_classes, '\n', supply_summary, '\n', kestrel_by_hub, '\n', amend, '\n', quotes, '\n', notice_checks)
print('usable', stock.usable_ea.sum(), 'firm', dem.firm_due.sum(), dem.firm_due_p1.sum())
