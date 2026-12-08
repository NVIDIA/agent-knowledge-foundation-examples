# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: usable stock, firm due orders, expected supply (ASN with binding supplier revisions), quotes, priority contracts.
Documents used are the ones surfaced by scripts/q1_retrieve_docs.py (outputs/q1_retrieval.json); this script parses them.
"""
import re, json
import pandas as pd
from common import *

retr = json.loads((OUT / 'q1_retrieval.json').read_text())
top = {k: [h['doc'] for h in v['hits'][:4]] for k, v in retr['queries'].items()}

# ---------- usable stock (SOP-114 / DOC-00762: status 10 only; CS -> EA via case_qty; WH- codes via site_alias)
inv = sql("""select a.site_id, d.item_id, d.family_cd, i.inv_stat_cd, i.qty, i.uom_cd, d.case_qty
             from inv_snapshot i join site_alias a on a.alias_cd=i.loc_cd join dim_item d on d.item_cd=i.item_cd
             where i.snap_dt=?""", (AS_OF,))
inv['qty_ea'] = inv['qty'] * inv['case_qty'].where(inv['uom_cd'] == 'CS', 1)
inv_status = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
stock = inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id'], as_index=False)['qty_ea'].sum().rename(columns={'qty_ea': 'usable_ea'})
naive_stock = inv[inv.inv_stat_cd.astype(str) == '10']['qty'].sum()
save(stock, 'q1_usable_stock.csv')

# ---------- firm orders due (R + STD, req_dt <= need-by)
so = sql("""select h.so_id, l.line_no, h.cust_id, h.site_id, l.item_id, l.qty_ord, l.req_dt, h.status_cd, h.ord_type_cd, h.ord_dt
            from so_line l join so_hdr h using(so_id)""")
so['due'] = so.req_dt <= NEED_BY
order_mix = so.groupby(['status_cd', 'ord_type_cd', 'due']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & so.due].copy()
firm['past_due'] = firm.req_dt < AS_OF

# ---------- priority contracts (amendments); effective date must be on/before need-by
pri_rows = []
for d in top['contract_priority']:
    t = (DOCS / f'{d}.md').read_text()
    m = re.search(r'Effective (\d{4}-\d\d-\d\d), (.+?) (?:is designated|becomes) a priority-one account', t)
    if m:
        pri_rows.append({'doc': d, 'effective': m.group(1), 'cust_nm': m.group(2),
                         'doc_date': re.search(r'Date: (\S+)', t).group(1),
                         'in_horizon': m.group(1) <= NEED_BY})
pri = pd.DataFrame(pri_rows)
cust = sql('select * from dim_customer')
pri = pri.merge(cust, on='cust_nm', how='left')
assert pri.cust_id.notna().all()
save(pri, 'q1_priority_contracts.csv')
pri_ids = set(pri.loc[pri.in_horizon, 'cust_id'])
firm['priority_contract'] = firm.cust_id.isin(pri_ids)
firm = firm.merge(cust[['cust_id', 'tier_cd']], on='cust_id', how='left')
items = sql('select item_id, item_cd, family_cd, case_qty from dim_item')
sites = sql('select site_id, hub_id from dim_site')
firm = firm.merge(items[['item_id', 'family_cd']], on='item_id').merge(sites, on='site_id')
save(firm, 'q1_firm_due_lines.csv')

# ---------- expected supply: ASN + formal notice + correction
asn = sql('select a.*, h.hub_cd, i.item_cd, i.family_cd from asn a join dim_hub h using(hub_id) join dim_item i using(item_id)')
notice_doc, corr_doc = 'DOC-02102', 'DOC-02619'
assert notice_doc in top['supplier_revision'] and corr_doc in top['supplier_revision'] + top['supplier_correction']
nt = (DOCS / f'{notice_doc}.md').read_text()
rev = pd.DataFrame(re.findall(r'- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units', nt),
                   columns=['asn_id', 'hub_cd', 'item_cd', 'qty_before', 'qty_notice']).astype({'asn_id': int, 'qty_before': int, 'qty_notice': int})
ct = (DOCS / f'{corr_doc}.md').read_text()
cor = pd.DataFrame(re.findall(r'- ASN (\d+): (\d+) units', ct), columns=['asn_id', 'qty_correction']).astype(int)
chk = rev.merge(asn[['asn_id', 'hub_cd', 'item_cd', 'qty_ship', 'sup_id']], on='asn_id', how='left', suffixes=('', '_asn'))
validation = {
    'notice_lines': len(rev), 'notice_asn_found': int(chk.qty_ship.notna().sum()),
    'notice_hub_item_match': int(((chk.hub_cd == chk.hub_cd_asn) & (chk.item_cd == chk.item_cd_asn)).sum()),
    'notice_before_equals_asn_qty': int((chk.qty_before == chk.qty_ship).sum()),
    'notice_all_kestrel': bool((chk.sup_id == KESTREL).all()),
    'correction_lines': len(cor), 'correction_in_notice': int(cor.asn_id.isin(rev.asn_id).sum()),
    'correction_hubs': sorted(rev[rev.asn_id.isin(cor.asn_id)].hub_cd.unique().tolist()),
    'notice_hubs': sorted(rev.hub_cd.unique().tolist()),
}
asn = asn.merge(rev[['asn_id', 'qty_notice']], on='asn_id', how='left').merge(cor, on='asn_id', how='left')
asn['qty_expected'] = asn.qty_correction.fillna(asn.qty_notice).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = 'ASN (unrevised)'
asn.loc[asn.qty_notice.notna(), 'qty_source'] = f'{notice_doc} KCL-2026-118'
asn.loc[asn.qty_correction.notna(), 'qty_source'] = f'{corr_doc} KCL-2026-118-R1'
asn['arrives_in_window'] = asn.eta_dt <= ARRIVE_BY
validation['revised_asn_arriving_in_window'] = int(asn[asn.qty_notice.notna()].arrives_in_window.sum())
save(asn, 'q1_expected_supply_asn.csv')

kes = asn[(asn.sup_id == KESTREL) & asn.arrives_in_window]
supply_by_hub = kes.groupby(['hub_cd', 'family_cd']).agg(asn_units=('qty_ship', 'sum'), expected_units=('qty_expected', 'sum')).reset_index()
supply_by_hub['cut_pct'] = (1 - supply_by_hub.expected_units / supply_by_hub.asn_units).round(4)
save(supply_by_hub, 'q1_kestrel_supply_by_hub_family.csv')

# ---------- expedite quotes (valid if validity date >= as-of date)
quotes = []
for d in top['expedite_quote'][:3]:
    t = (DOCS / f'{d}.md').read_text()
    m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d\d-\d\d)', t, re.S)
    quotes.append({'doc': d, 'from': re.search(r'From: (.+)', t).group(1), 'doc_date': re.search(r'Date: (\S+)', t).group(1),
                   'units': int(m.group(1)), 'family_cd': m.group(2).upper(), 'usd_per_unit': int(m.group(3)),
                   'valid_until': m.group(4), 'valid_as_of': m.group(4) >= AS_OF})
quotes = pd.DataFrame(quotes)
save(quotes, 'q1_expedite_quotes.csv')

# ---------- lexical cross-check of retrieval: titles that are not one of the 10 routine series
routine = re.compile(r'^# (Returns Policy Reminder|Warehouse Safety Bulletin|Cycle Count Results|Holiday Staffing Plan|Packaging Spec Change|It Maintenance Window|Demand Review Minutes|Carrier Scorecard|Quarterly Business Review Notes|Supplier Onboarding Checklist) #\d+$')
nonroutine = sorted(f.stem for f in DOCS.glob('*.md') if not routine.match(f.read_text().splitlines()[0]))
retrieved = sorted({h['doc'] for v in retr['queries'].values() for h in v['hits'][:4] if not routine.match('# ' + h['title'])})
summary = {
    'backend': backend(),
    'as_of': AS_OF, 'arrive_by': ARRIVE_BY, 'need_by': NEED_BY,
    'inventory_by_status_uom': inv_status.to_dict('records'),
    'usable_stock_ea_total': int(stock.usable_ea.sum()), 'naive_status10_sum_without_case_conversion': int(naive_stock),
    'order_mix': order_mix.to_dict('records'),
    'firm_due_lines': len(firm), 'firm_due_units': int(firm.qty_ord.sum()),
    'firm_due_past_due_units': int(firm[firm.past_due].qty_ord.sum()),
    'firm_due_units_kestrel_families': int(firm[firm.family_cd.isin(['FRAME', 'SENSOR'])].qty_ord.sum()),
    'priority_contracts': pri[['doc', 'cust_id', 'cust_nm', 'effective', 'in_horizon', 'tier_cd']].to_dict('records'),
    'priority_firm_due_lines': int(firm.priority_contract.sum()), 'priority_firm_due_units': int(firm[firm.priority_contract].qty_ord.sum()),
    'priority_firm_due_kestrel_lines': firm[firm.priority_contract & firm.family_cd.isin(['FRAME', 'SENSOR'])][['so_id', 'line_no', 'cust_id', 'site_id', 'hub_id', 'item_id', 'family_cd', 'qty_ord', 'req_dt']].to_dict('records'),
    'p1_tier_master_data_firm_due_units': int(firm[firm.tier_cd == 'P1'].qty_ord.sum()),
    'revision_validation': validation,
    'kestrel_in_window': {'asn_units': int(kes.qty_ship.sum()), 'expected_units': int(kes.qty_expected.sum()),
                          'by_source': kes.groupby('qty_source').qty_expected.agg(['size', 'sum']).reset_index().to_dict('records')},
    'kestrel_after_window_asn_units': int(asn[(asn.sup_id == KESTREL) & ~asn.arrives_in_window].qty_ship.sum()),
    'all_supply_in_window_expected_units': int(asn[asn.arrives_in_window].qty_expected.sum()),
    'quotes': quotes.to_dict('records'),
    'retrieval_crosscheck': {'nonroutine_docs_by_title': nonroutine, 'retrieved_nonroutine_top4': retrieved,
                             'missed_by_retrieval': sorted(set(nonroutine) - set(retrieved))},
}
write_json(summary, 'q1_summary.json')
print(json.dumps({k: v for k, v in summary.items() if k not in ('priority_firm_due_kestrel_lines',)}, indent=1, default=str)[:6000])
