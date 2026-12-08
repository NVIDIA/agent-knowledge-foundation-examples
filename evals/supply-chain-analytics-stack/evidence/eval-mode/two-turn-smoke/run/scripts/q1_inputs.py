# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Usable stock, firm due orders, expected supply, supplier updates."""
import re

import pandas as pd

from common import (AS_OF, DATA, NEED_BY, OUT, RECEIPT_CUTOFF, arriving_supply, backend, load, order_lines,
                    priority_customers, source_fingerprint, stock_by_status, usable_stock, write_csv, write_json)

item = load('dim_item')
site = load('dim_site')
sup = load('dim_supplier')

# ---- stock
inv = usable_stock()
st = stock_by_status(inv).merge(site[['site_id', 'hub_id']], on='site_id').merge(
    item[['item_id', 'family_cd']], on='item_id')
write_csv(st, 'q1_stock_by_site_item.csv')
cs_rows = int((inv.uom_cd == 'CS').sum())
naive_usable = int(inv.loc[inv.inv_stat_cd == 10, 'qty'].sum())  # what you'd get ignoring the case conversion

# ---- orders
o = order_lines()
o_status = o.groupby(['status_cd', 'ord_type_cd']).qty_ord.agg(['size', 'sum']).reset_index()
fd = o[o.firm_due].merge(item[['item_id', 'family_cd']], on='item_id').merge(site[['site_id', 'hub_id']], on='site_id')
fd_out = fd[['so_id', 'line_no', 'cust_id', 'site_id', 'hub_id', 'item_id', 'family_cd', 'qty_ord', 'req_dt',
             'contract_priority']]
write_csv(fd_out, 'q1_firm_due_lines.csv')
past_due = fd[fd.req_dt < AS_OF]
firm_later = o[o.firm & ~o.due_by_need_by]

# ---- customers with contract priority vs master data tier
pc = priority_customers()
cust = load('dim_customer')
write_csv(pc, 'q1_priority_contracts.csv')

# ---- supply
a = arriving_supply('base')
a = a.merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id').merge(sup, on='sup_id')
write_csv(a, 'q1_asn_planning_qty.csv')

# ---- document triage: which docs bear on the decision
docs = []
for p in sorted((DATA / 'docs').glob('*.md')):
    t = p.read_text()
    title = t.splitlines()[0].lstrip('# ').strip()
    frm = re.search(r'From: (.*)', t).group(1).strip()
    dt = re.search(r'Date: (\S+)', t).group(1)
    routine = 'Routine ' in t
    docs.append({'doc': p.stem, 'title': title, 'from': frm, 'date': dt, 'routine_no_decision_content': routine})
docs = pd.DataFrame(docs)
write_csv(docs, 'q1_doc_triage.csv')

quotes = []
for d in ['DOC-00006', 'DOC-00038', 'DOC-00044']:
    t = (DATA / 'docs' / f'{d}.md').read_text()
    n, fam, price, valid = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\S+)\.', t,
                                     re.S).groups()
    frm = re.search(r'From: (.*)', t).group(1).strip()
    quotes.append({'doc': d, 'from': frm, 'family': fam.upper(), 'units': int(n), 'usd_per_unit': int(price),
                   'valid_until': valid, 'valid_as_of': valid >= AS_OF})
quotes = pd.DataFrame(quotes)
fam_sup = load('sourcing').merge(sup, on='sup_id').groupby('family_cd').sup_nm.first()
quotes['qualified_source_for_family_in_sourcing'] = quotes.family.map(fam_sup)
write_csv(quotes, 'q1_expedite_quotes.csv')

k = a[a.sup_id == 1]
arr = a[a.arrives_by_cutoff]
summary = {
    'backend': backend(),
    'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'source_parity_csv_vs_sqlite': source_fingerprint(),
    'stock': {
        'snapshot_dates': sorted(inv.snap_dt.unique().tolist()),
        'usable_units_status10_ea': int(st.usable.sum()),
        'naive_usable_if_cases_not_converted': naive_usable,
        'rows_reported_in_cases': cs_rows,
        'not_usable_ea': {'qa_hold_20': int(st.qa_hold.sum()), 'quarantine_30': int(st.quarantine.sum()),
                          'in_transit_40': int(st.in_transit.sum())},
        'usable_by_hub_family': st.groupby(['hub_id', 'family_cd']).usable.sum().unstack().fillna(0).astype(int)
        .to_dict(orient='index'),
    },
    'orders': {
        'by_status_type': o_status.to_dict(orient='records'),
        'firm_due_lines': int(len(fd)), 'firm_due_units': int(fd.qty_ord.sum()),
        'firm_due_units_contract_priority': int(fd.loc[fd.contract_priority, 'qty_ord'].sum()),
        'firm_due_past_due_lines_req_before_as_of': int(len(past_due)),
        'firm_due_past_due_units': int(past_due.qty_ord.sum()),
        'firm_not_yet_due_units_req_after_need_by': int(firm_later.qty_ord.sum()),
        'excluded_units': {'tentative_P': int(o.loc[o.status_cd == 'P', 'qty_ord'].sum()),
                           'cancelled_C': int(o.loc[o.status_cd == 'C', 'qty_ord'].sum()),
                           'internal_transfer_INT_status_R': int(
                               o.loc[(o.status_cd == 'R') & (o.ord_type_cd == 'INT'), 'qty_ord'].sum())},
        'firm_due_by_hub_family': fd.groupby(['hub_id', 'family_cd']).qty_ord.sum().unstack().fillna(0).astype(int)
        .to_dict(orient='index'),
    },
    'priority': {
        'contract_amendments': pc.to_dict(orient='records'),
        'master_data_tier_P1_without_contract_doc': cust.loc[
            (cust.tier_cd == 'P1') & ~cust.cust_id.isin(pc.cust_id), ['cust_id', 'cust_nm']].to_dict(orient='records'),
    },
    'supply': {
        'asn_lines': int(len(a)), 'asn_lines_arriving_by_cutoff': int(a.arrives_by_cutoff.sum()),
        'arriving_units_original_asn': int(arr.qty_asn.sum()),
        'arriving_units_planning_qty': int(arr.qty_plan.sum()),
        'kestrel_lines': int(len(k)),
        'kestrel_arriving_units_original': int(k.loc[k.arrives_by_cutoff, 'qty_asn'].sum()),
        'kestrel_arriving_units_revised': int(k.loc[k.arrives_by_cutoff, 'qty_plan'].sum()),
        'kestrel_by_hub': k.groupby('hub_id').apply(lambda g: {
            'orig_arriving': int(g.loc[g.arrives_by_cutoff, 'qty_asn'].sum()),
            'revised_arriving': int(g.loc[g.arrives_by_cutoff, 'qty_plan'].sum()),
            'lines_after_cutoff': g.loc[~g.arrives_by_cutoff, ['asn_id', 'item_id', 'qty_asn', 'eta_dt']]
            .to_dict(orient='records')}, include_groups=False).to_dict(),
        'arriving_by_hub_family': arr.groupby(['hub_id', 'family_cd']).qty_plan.sum().unstack().fillna(0)
        .astype(int).to_dict(orient='index'),
        'asn_status_values': a.status_cd.unique().tolist(),
    },
    'expedite_quotes': quotes.to_dict(orient='records'),
    'decision_relevant_docs': docs.loc[~docs.routine_no_decision_content].to_dict(orient='records'),
    'routine_docs_count': int(docs.routine_no_decision_content.sum()),
    'forecast': {'model_cd': load('fcst_weekly').model_cd.unique().tolist(),
                 'weeks': sorted(load('fcst_weekly').wk_start.unique().tolist())},
    'sales_history': {'first_week': load('sales_hist_wk').wk_start.min(),
                      'last_week': load('sales_hist_wk').wk_start.max(),
                      'site_items': int(load('sales_hist_wk')[['site_id', 'item_id']].drop_duplicates().shape[0])},
}
write_json(OUT / 'q1_summary.json', summary)
print(pd.Series({k2: v for k2, v in summary['supply'].items() if not isinstance(v, (dict, list))}))
print(summary['stock']['usable_units_status10_ea'], summary['orders']['firm_due_units'])
