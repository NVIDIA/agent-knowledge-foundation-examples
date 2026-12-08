# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: usable stock, firm due orders, expected supply, supplier updates, document triage."""
import re

import pandas as pd

from common import (AS_OF, DATA, DISRUPTED_SUP, NEED_BY, OUT, RECEIPT_CUTOFF, backend, expected_supply,
                    firm_due, parse_notices, sql, usable_stock, write_json)

res = {'backend': backend('cuDF'), 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF}

# ---------- documents: triage the 8012-doc corpus ----------
ROUTINE = re.compile(r'^Routine .+ for .+\. (No action required|See attached schedule|Shipments unaffected)\. '
                     r'Mentions \w+ volumes in passing\.$')
docs = []
for p in sorted((DATA / 'docs').glob('*.md')):
    lines = p.read_text().splitlines()
    title = lines[0].lstrip('# ').strip()
    frm = next((l[6:] for l in lines if l.startswith('From: ')), None)
    dt = next((l[6:] for l in lines if l.startswith('Date: ')), None)
    body = '\n'.join(lines[5:]).strip()
    docs.append({'doc': p.stem, 'title': title, 'from': frm, 'date': dt,
                 'routine': bool(ROUTINE.match(body)), 'chars': len(body)})
docs = pd.DataFrame(docs)
sig = docs[~docs['routine']].copy()
res['docs'] = {'total': len(docs), 'routine_boilerplate': int(docs['routine'].sum()), 'non_routine': len(sig)}
sig.to_csv(OUT / 'q1_signal_docs.csv', index=False)

# ---------- stock ----------
inv = usable_stock()
res['inventory_snapshot_dates'] = sql('select distinct snap_dt from inv_snapshot')['snap_dt'].tolist()
by_stat = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'),
                                                      units_ea=('units', 'sum')).reset_index()
res['inventory_by_status_uom'] = by_stat.to_dict('records')
use = inv[inv['inv_stat_cd'] == 10].groupby(['site_id', 'item_id'], as_index=False)['units'].sum()
use = use.rename(columns={'units': 'usable_units'})
use.to_csv(OUT / 'q1_usable_stock.csv', index=False)
res['usable_stock'] = {'site_items': len(use), 'units_ea': int(use['usable_units'].sum()),
                       'naive_sum_all_status_raw_qty': int(inv['qty'].sum()),
                       'cs_rows_converted': int(((inv['inv_stat_cd'] == 10) & (inv['uom_cd'] == 'CS')).sum())}

# ---------- firm orders ----------
hdr = sql("select status_cd, ord_type_cd, count(*) n from so_hdr group by 1,2")
res['so_hdr_status_type'] = hdr.to_dict('records')
fd = firm_due()
fd.to_csv(OUT / 'q1_firm_due_lines.csv', index=False)
res['firm_due'] = {'lines': len(fd), 'orders': int(fd['so_id'].nunique()), 'units': int(fd['qty_ord'].sum()),
                   'past_due_lines_req_before_as_of': int((fd['req_dt'] < AS_OF).sum()),
                   'past_due_units': int(fd.loc[fd['req_dt'] < AS_OF, 'qty_ord'].sum()),
                   'site_items': int(fd.groupby(['site_id', 'item_id']).ngroups)}
excl = sql(f"select h.status_cd, h.ord_type_cd, sum(l.req_dt<='{NEED_BY}') lines_due, "
           f"sum(case when l.req_dt<='{NEED_BY}' then qty_ord else 0 end) units_due "
           f"from so_hdr h join so_line l using(so_id) group by 1,2")
res['order_lines_due_by_status_type'] = excl.to_dict('records')

# ---------- supply: ASNs and supplier notices ----------
rev, extra = parse_notices()
asn = expected_supply()
chk = rev.merge(asn[['asn_id', 'sup_id', 'hub_id', 'item_id', 'qty_ship', 'eta_dt']], on='asn_id', how='left')
hubs = sql('select hub_id, hub_cd from dim_hub')
res['notice_validation'] = {
    'kcl_118_asns': len(rev), 'r1_corrections': int(rev['qty_corrected_r1'].notna().sum()),
    'r1_asns_not_in_118': len(extra),
    'missing_in_asn_table': int(chk['sup_id'].isna().sum()),
    'not_kestrel': int((chk['sup_id'] != DISRUPTED_SUP).sum()),
    'original_qty_matches_asn': int((chk['qty_original'] == chk['qty_ship']).sum()),
    'hubs_covered': sorted(hubs.set_index('hub_id').loc[chk['hub_id'].unique(), 'hub_cd'].tolist()),
    'kestrel_asns_total': int((asn['sup_id'] == DISRUPTED_SUP).sum()),
    'kestrel_asns_in_window': int(((asn['sup_id'] == DISRUPTED_SUP) & asn['in_window']).sum()),
    'kestrel_asns_in_window_not_in_notice': int(((asn['sup_id'] == DISRUPTED_SUP) & asn['in_window']
                                                 & ~asn['asn_id'].isin(rev['asn_id'])).sum()),
    'cut_pct_118': round(100 * (1 - rev['qty_notice_118'].sum() / rev['qty_original'].sum()), 1),
}
r1 = rev[rev['qty_corrected_r1'].notna()]
kw = asn[(asn['sup_id'] == DISRUPTED_SUP)].assign(in_notice=lambda d: d['asn_id'].isin(rev['asn_id']))
res['kestrel_asn_notice_coverage_by_hub'] = (kw.groupby(['hub_id', 'in_window', 'in_notice']).size()
                                             .rename('asns').reset_index().to_dict('records'))
res['notice_validation']['r1_cut_pct_vs_original'] = round(100 * (1 - r1['qty_corrected_r1'].sum() / r1['qty_original'].sum()), 1)
rev.to_csv(OUT / 'q1_supplier_revisions.csv', index=False)

win = asn[asn['in_window']]
res['expected_supply_in_window'] = {
    'asn_rows': len(win), 'asn_units_as_recorded': int(win['qty_ship'].sum()),
    'units_after_binding_revisions': int(win['qty_expected'].sum()),
    'kestrel_units_recorded': int(win.loc[win['sup_id'] == DISRUPTED_SUP, 'qty_ship'].sum()),
    'kestrel_units_binding': int(win.loc[win['sup_id'] == DISRUPTED_SUP, 'qty_expected'].sum()),
    'asn_after_cutoff_rows': int((~asn['in_window']).sum()),
    'asn_after_cutoff_units': int(asn.loc[~asn['in_window'], 'qty_expected'].sum()),
    'status_values': asn['status_cd'].unique().tolist(),
}
asn.to_csv(OUT / 'q1_expected_supply_asn.csv', index=False)

fam = sql('select item_id, family_cd from dim_item')
w2 = win.merge(fam, on='item_id')
res['expected_supply_by_family'] = (w2.groupby('family_cd')[['qty_ship', 'qty_expected']].sum()
                                    .astype(int).reset_index().to_dict('records'))
res['sourcing_disrupted_supplier'] = sql(f"select family_cd, count(distinct hub_id) hubs, avg(share_pct) share "
                                         f"from sourcing where sup_id={DISRUPTED_SUP} group by 1").to_dict('records')
res['customers_named_in_amendments'] = sql("select * from dim_customer where cust_id in (137,1313,1640,2445)").to_dict('records')
res['dim_customer_tier_counts'] = sql('select tier_cd, count(*) n from dim_customer group by 1').to_dict('records')
res['alloc_plans'] = sql('select * from alloc_plan').to_dict('records')
write_json('q1_inputs.json', res)
print(pd.Series({k: v for k, v in res.items() if not isinstance(v, list)}).to_string())
