# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: usable stock, firm due orders, expected supply (ASN revised by the governing supplier notices), doc census."""
import re
import pandas as pd
from common import DATA, AS_OF, NEED_BY, ARRIVE_BY, sql, dump, to_csv

items = sql('select item_id, item_cd, family_cd, case_qty from dim_item')
sites = sql('select s.site_id, s.hub_id, h.hub_cd from dim_site s join dim_hub h using(hub_id)')

# --- Stock (SOP-114): status 10 only; CS -> EA via case_qty; WH-codes -> site via site_alias
inv = sql('''select a.site_id, v.item_cd, v.inv_stat_cd, v.uom_cd, v.qty, v.snap_dt
             from inv_snapshot v join site_alias a on a.alias_cd = v.loc_cd''')
n_inv_raw = sql('select count(*) n from inv_snapshot').n[0]
inv = inv.merge(items, on='item_cd', how='left')
assert len(inv) == n_inv_raw and inv.item_id.notna().all()
inv['qty_ea'] = inv.qty * inv.case_qty.where(inv.uom_cd == 'CS', 1)
by_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = inv[inv.inv_stat_cd == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'usable_ea'})
to_csv(stock, 'q1_usable_stock.csv')

# --- Firm due orders (SOP-114): hdr R + STD, req_dt <= need-by
so = sql('''select h.so_id, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, l.line_no, l.item_id, l.qty_ord, l.req_dt
            from so_line l join so_hdr h using(so_id)''')
so['due'] = so.req_dt <= NEED_BY
so_mix = so.groupby(['status_cd', 'ord_type_cd', 'due']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & so.due].copy()
firm['past_due'] = firm.req_dt < AS_OF
to_csv(firm, 'q1_firm_due_lines.csv')

# --- Supply: ASN (stale for revisions) overridden by KCL-2026-118, then by R1 for HUB-CE-18
asn = sql('select * from asn').merge(sql('select hub_id, hub_cd from dim_hub')).merge(items[['item_id', 'item_cd', 'family_cd']])
t118 = (DATA / 'docs/DOC-06881.md').read_text()
n118 = pd.DataFrame(re.findall(r'- ASN (\d+) \((\S+), item (\S+)\): (\d+) -> (\d+) units', t118),
                    columns=['asn_id', 'hub_cd_doc', 'item_cd_doc', 'qty_old_doc', 'qty_118']).astype({'asn_id': int, 'qty_old_doc': int, 'qty_118': int})
tr1 = (DATA / 'docs/DOC-02853.md').read_text()
nr1 = pd.DataFrame(re.findall(r'- ASN (\d+): (\d+) units', tr1), columns=['asn_id', 'qty_r1']).astype(int)
chk = n118.merge(asn, on='asn_id', how='left')
checks = {'notice_lines': len(n118), 'notice_lines_unmatched': int(chk.qty_ship.isna().sum()),
          'notice_hub_mismatch': int((chk.hub_cd_doc != chk.hub_cd).sum()), 'notice_item_mismatch': int((chk.item_cd_doc != chk.item_cd).sum()),
          'notice_old_qty_mismatch': int((chk.qty_old_doc != chk.qty_ship).sum()),
          'r1_lines': len(nr1), 'r1_not_in_notice': int((~nr1.asn_id.isin(n118.asn_id)).sum()),
          'r1_hubs': sorted(asn[asn.asn_id.isin(nr1.asn_id)].hub_cd.unique().tolist())}
sup = asn.merge(n118[['asn_id', 'qty_118']], how='left').merge(nr1, how='left')
sup['qty_expected'] = sup.qty_r1.fillna(sup.qty_118).fillna(sup.qty_ship).astype(int)
sup['qty_source'] = 'ASN (no revision notice)'
sup.loc[sup.qty_118.notna(), 'qty_source'] = 'KCL-2026-118 (DOC-06881)'
sup.loc[sup.qty_r1.notna(), 'qty_source'] = 'KCL-2026-118-R1 (DOC-02853)'
sup['arrives_by'] = sup.eta_dt <= ARRIVE_BY
to_csv(sup[['asn_id', 'sup_id', 'hub_id', 'hub_cd', 'item_id', 'item_cd', 'family_cd', 'eta_dt', 'qty_ship', 'qty_118', 'qty_r1',
            'qty_expected', 'qty_source', 'arrives_by']], 'q1_supply_asn_revised.csv')
s_sum = sup.groupby(['arrives_by', 'qty_source']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), expected=('qty_expected', 'sum')).reset_index()
kes = sup[sup.sup_id == 1]
kes_sum = kes.groupby(['arrives_by', 'family_cd', 'qty_source']).agg(asns=('asn_id', 'size'), asn_qty=('qty_ship', 'sum'), expected=('qty_expected', 'sum')).reset_index()

# --- Document census (lexical, full corpus) to cross-check the embed+rerank retrieval
routine = re.compile(r'^Routine ')
nonroutine = []
for f in sorted((DATA / 'docs').glob('*.md')):
    t = f.read_text().splitlines()
    body = [l for l in t[4:] if l.strip()]
    if not body or not routine.match(body[0]):
        nonroutine.append({'doc': f.stem, 'title': t[0].lstrip('# '), 'from': t[2][6:], 'date': t[3][6:]})

al = sql('select p.plan_id, p.version, p.status_cd, p.created_ts, count(l.site_id) lines, sum(l.qty_alloc) units from alloc_plan p left join alloc_line l using(plan_id) group by 1,2,3,4')
sh = sql("select max(wk_start) last_wk, min(wk_start) first_wk, count(distinct wk_start) weeks from sales_hist_wk")
fc = sql("select model_cd, min(wk_start) w0, max(wk_start) w1, sum(qty_fcst) units, count(*) rows from fcst_weekly group by 1")

dump('q1_inputs_summary.json', {
    'as_of': AS_OF, 'need_by': NEED_BY, 'arrive_by': ARRIVE_BY,
    'inventory_by_status_uom': by_status.to_dict('records'),
    'usable_stock_ea_total': int(stock.usable_ea.sum()), 'usable_site_items': len(stock),
    'inventory_snapshot_dates': sorted(inv.snap_dt.unique().tolist()),
    'cs_reporting_sites': int(inv[inv.uom_cd == 'CS'].site_id.nunique()),
    'sales_order_mix': so_mix.to_dict('records'),
    'firm_due': {'lines': len(firm), 'units': int(firm.qty_ord.sum()), 'site_items': int(firm.groupby(['site_id', 'item_id']).ngroups),
                 'past_due_lines': int(firm.past_due.sum()), 'past_due_units': int(firm.qty_ord[firm.past_due].sum())},
    'supply_summary': s_sum.to_dict('records'), 'kestrel_supply_summary': kes_sum.to_dict('records'), 'notice_checks': checks,
    'alloc_plans': al.to_dict('records'), 'sales_hist': sh.to_dict('records'), 'fcst_weekly': fc.to_dict('records'),
    'nonroutine_docs_lexical_census': nonroutine})
print(by_status, '\n', so_mix, '\n', s_sum, '\n', kes_sum, '\n', checks, '\n', al)
print(len(firm), firm.qty_ord.sum(), firm.past_due.sum())
