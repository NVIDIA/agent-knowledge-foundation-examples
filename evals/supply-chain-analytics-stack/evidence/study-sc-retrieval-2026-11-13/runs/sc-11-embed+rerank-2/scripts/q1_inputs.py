# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: usable stock, firm due orders, expected supply (ASN revised by formal notices), document authority."""
import re
import pandas as pd
from common import q, DATA, OUT, save_json, backend, NEED_BY, RECEIPT_CUTOFF, AS_OF

# ---------- documents: exhaustive non-template scan cross-checks the embed+rerank retrieval ----------
docs = {p.stem: p.read_text() for p in sorted((DATA / 'docs').glob('*.md'))}
nonroutine = {k: v for k, v in docs.items() if not re.search(r'^Routine ', v, re.M)}

def parse_notice(text, with_orig):
    pat = (r'- ASN (\d+) \((HUB-[A-Z]{2}-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units' if with_orig
           else r'- ASN (\d+): (\d+) units')
    return re.findall(pat, text)

n118 = [k for k, v in nonroutine.items() if v.startswith('# Formal notice KCL-2026-118')][0]
r1 = [k for k, v in nonroutine.items() if v.startswith('# Correction KCL-2026-118-R1')][0]
orig = pd.DataFrame(parse_notice(docs[n118], True), columns=['asn_id', 'hub_cd', 'item_cd', 'qty_before', 'qty_118']).astype(
    {'asn_id': int, 'qty_before': int, 'qty_118': int})
corr = pd.DataFrame(parse_notice(docs[r1], False), columns=['asn_id', 'qty_r1']).astype(int)
assert docs[r1].strip().endswith('All other revisions stand.')

asn = q("select a.*, h.hub_cd, i.item_cd, i.family_cd from asn a join dim_hub h using(hub_id) join dim_item i using(item_id)")
chk = orig.merge(asn[['asn_id', 'hub_cd', 'item_cd', 'qty_ship', 'sup_id']], on='asn_id', how='left', suffixes=('', '_asn'))
notice_checks = {
    'notice_lines': len(orig), 'notice_asn_found': int(chk.qty_ship.notna().sum()),
    'notice_hub_item_match': int(((chk.hub_cd == chk.hub_cd_asn) & (chk.item_cd == chk.item_cd_asn)).sum()),
    'notice_before_qty_equals_asn_qty': int((chk.qty_before == chk.qty_ship).sum()),
    'notice_all_supplier_kestrel': bool((chk.sup_id == 1).all()),
    'notice_cut_ratio_overall': round(orig.qty_118.sum() / orig.qty_before.sum(), 4),
    'kestrel_asns_total': int((asn.sup_id == 1).sum()),
    'kestrel_asns_not_in_notice': int(((asn.sup_id == 1) & ~asn.asn_id.isin(orig.asn_id)).sum()),
    'r1_lines': len(corr), 'r1_asns_in_notice': int(corr.asn_id.isin(orig.asn_id).sum()),
    'r1_hubs': sorted(asn[asn.asn_id.isin(corr.asn_id)].hub_cd.unique().tolist()),
    'notice_lines_for_HUB-CE-18': int((orig.hub_cd == 'HUB-CE-18').sum()),
}
print(notice_checks)

# Supply: ASN qty, overridden by notice 118, then by R1 (later, same authority, explicitly a correction)
asn = asn.merge(orig[['asn_id', 'qty_118']], on='asn_id', how='left').merge(corr, on='asn_id', how='left')
asn['qty_expected'] = asn.qty_r1.fillna(asn.qty_118).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = 'ASN'
asn.loc[asn.qty_118.notna(), 'qty_source'] = 'KCL-2026-118 (' + n118 + ')'
asn.loc[asn.qty_r1.notna(), 'qty_source'] = 'KCL-2026-118-R1 (' + r1 + ')'
asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
asn.to_csv(OUT / 'q1_supply_asn_revised.csv', index=False)
arr = asn[asn.arrives_by_cutoff]

# ---------- usable stock (SOP-114): status 10 only, CS -> EA, WH alias -> site ----------
inv = q("""select s.loc_cd, s.item_cd, s.inv_stat_cd, s.qty, s.uom_cd, a.site_id, i.item_id, i.case_qty, i.family_cd
           from inv_snapshot s join site_alias a on a.alias_cd=s.loc_cd join dim_item i on i.item_cd=s.item_cd""")
inv['qty_ea'] = inv.qty * inv.case_qty.where(inv.uom_cd == 'CS', 1)
stock_by_status = inv.groupby('inv_stat_cd').agg(rows=('qty', 'size'), qty_ea=('qty_ea', 'sum')).reset_index()
usable = inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum().rename(columns={'qty_ea': 'usable_ea'})
usable.to_csv(OUT / 'q1_usable_stock.csv', index=False)

# ---------- firm due orders ----------
so = q("""select h.so_id,h.cust_id,h.site_id,h.status_cd,h.ord_type_cd,l.line_no,l.item_id,l.qty_ord,l.req_dt,c.cust_nm,c.tier_cd
          from so_hdr h join so_line l using(so_id) join dim_customer c using(cust_id)""")
so['firm_due'] = (so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)
so.to_csv(OUT / 'q1_so_lines_classified.csv', index=False)
firm = so[so.firm_due].groupby(['site_id', 'item_id'], as_index=False).qty_ord.sum().rename(columns={'qty_ord': 'firm_due'})
firm.to_csv(OUT / 'q1_firm_due.csv', index=False)
so_mix = so.groupby(['status_cd', 'ord_type_cd', so.req_dt <= NEED_BY]).qty_ord.agg(['size', 'sum']).reset_index()
so_mix.columns = ['status_cd', 'ord_type_cd', 'req_on_or_before_need_by', 'lines', 'units']

fam = q("select family_cd, sum(qty_ship) from asn a join dim_item using(item_id) group by 1")
summary = {
    'backend': backend(), 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'docs_nonroutine': {k: v.splitlines()[0] for k, v in nonroutine.items()},
    'notice_checks': notice_checks,
    'stock_by_status_ea': stock_by_status.to_dict('records'),
    'cs_rows_converted': int((inv.uom_cd == 'CS').sum()),
    'usable_ea_total': int(usable.usable_ea.sum()),
    'raw_qty_status10_unconverted': int(inv[inv.inv_stat_cd.astype(str) == '10'].qty.sum()),
    'so_mix': so_mix.to_dict('records'),
    'firm_due_units': int(firm.firm_due.sum()), 'firm_due_lines': int(so.firm_due.sum()),
    'supply': {
        'asn_rows_all': len(asn), 'asn_qty_all': int(asn.qty_ship.sum()),
        'asn_rows_arriving': len(arr), 'asn_qty_arriving_asn_basis': int(arr.qty_ship.sum()),
        'qty_arriving_revised': int(arr.qty_expected.sum()),
        'kestrel_arriving_asn_basis': int(arr[arr.sup_id == 1].qty_ship.sum()),
        'kestrel_arriving_revised': int(arr[arr.sup_id == 1].qty_expected.sum()),
        'kestrel_arriving_by_family': arr[arr.sup_id == 1].groupby('family_cd')[['qty_ship', 'qty_118', 'qty_expected']].sum().astype(int).to_dict('index'),
        'r1_effect_ce18_arriving': {'after_118': int(arr[arr.qty_r1.notna()].qty_118.sum()), 'after_r1': int(arr[arr.qty_r1.notna()].qty_r1.sum()),
                                    'asn': int(arr[arr.qty_r1.notna()].qty_ship.sum())},
        'arriving_after_cutoff_excluded_qty_revised': int(asn[~asn.arrives_by_cutoff].qty_expected.sum()),
        'by_source': arr.groupby('qty_source').qty_expected.agg(['size', 'sum']).astype(int).to_dict('index'),
    },
}
save_json('q1_summary.json', summary)
print(summary)
