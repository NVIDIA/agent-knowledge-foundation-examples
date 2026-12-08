# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: what do we have to work with? Builds clean, keyed input tables from the approved source.

Definitions follow SOP-114 (DOC-00762, Planning Excellence): usable = inv status 10 only; CS -> EA via dim_item.case_qty;
WH- location codes -> site via site_alias; firm demand = so_hdr status R and type STD with req_dt <= need-by;
current plan = highest-version REL plan; formal supplier notices govern ASN quantities.
"""
import re

import pandas as pd

from common import (AS_OF, DOCS, KESTREL_SUP_ID, NEED_BY, RECEIPT_CUTOFF, backend, sql, write_json, OUT)

BK = backend('cuDF')

# ---------------- dimensions
site = sql('select site_id, site_cd, hub_id, region_cd from dim_site')
hub = sql('select hub_id, hub_cd from dim_hub')
item = sql('select item_id, item_cd, family_cd, case_qty from dim_item')
cust = sql('select cust_id, cust_nm, tier_cd, home_site_id from dim_customer')
alias = sql('select alias_cd, site_id from site_alias')

# ---------------- inventory (SOP-114)
inv = sql('select loc_cd, item_cd, snap_dt, inv_stat_cd, qty, uom_cd from inv_snapshot')
inv['inv_stat_cd'] = inv.inv_stat_cd.astype(int)
inv = inv.merge(alias, left_on='loc_cd', right_on='alias_cd', how='left').merge(item, on='item_cd', how='left')
assert inv.site_id.notna().all() and inv.item_id.notna().all(), 'unmapped inventory rows'
inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
inv_by_stat = inv.groupby(['inv_stat_cd', 'uom_cd']).agg(rows=('qty', 'size'), qty_raw=('qty', 'sum'), qty_ea=('qty_ea', 'sum')).reset_index()
usable = (inv[inv.inv_stat_cd == 10].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum()
          .rename(columns={'qty_ea': 'usable_ea'}))
usable.to_parquet(OUT / 'q1_usable_stock.parquet', index=False)
naive_usable = int(inv.loc[inv.inv_stat_cd == 10, 'qty'].sum())  # what you'd get ignoring CS

# ---------------- customers with contractual priority
amend = []
for f in sorted(DOCS.glob('*.md')):
    t = f.read_text()
    if t.startswith('# Amendment: service terms'):
        m = re.search(r'for (.+?)\n.*Date: (\S+).*Effective (\S+), (.+?) (?:is designated|becomes) a priority-one account', t, re.S)
        eff = m.group(3).rstrip(',')
        amend.append({'doc': f.stem, 'cust_nm': m.group(1).strip(), 'doc_date': m.group(2), 'effective': eff,
                      'in_force_by_need_by': eff <= NEED_BY, 'text': t.split('\n\n', 2)[-1].strip()})
amend = pd.DataFrame(amend).merge(cust, on='cust_nm', how='left')
prio_amend_ids = set(amend.loc[amend.in_force_by_need_by, 'cust_id'])
cust['priority'] = (cust.tier_cd == 'P1') | cust.cust_id.isin(prio_amend_ids)
cust['priority_source'] = 'none'
cust.loc[cust.tier_cd == 'P1', 'priority_source'] = 'dim_customer.tier_cd=P1'
cust.loc[cust.cust_id.isin(prio_amend_ids), 'priority_source'] = 'contract amendment (doc)'
cust[['cust_id', 'cust_nm', 'tier_cd', 'priority', 'priority_source']].to_parquet(OUT / 'q1_customer_priority.parquet', index=False)

# ---------------- orders
so = sql('''select l.so_id, l.line_no, l.item_id, l.qty_ord, l.req_dt, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, h.ord_dt
            from so_line l join so_hdr h using(so_id)''')
so['due_by_need'] = so.req_dt <= NEED_BY
order_mix = so.groupby(['status_cd', 'ord_type_cd', 'due_by_need']).agg(lines=('qty_ord', 'size'), units=('qty_ord', 'sum')).reset_index()
firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & so.due_by_need].merge(cust[['cust_id', 'priority', 'priority_source']], on='cust_id')
firm['past_due'] = firm.req_dt < AS_OF
firm.to_parquet(OUT / 'q1_firm_lines.parquet', index=False)
firm_si = (firm.assign(prio_units=firm.qty_ord.where(firm.priority, 0))
           .groupby(['site_id', 'item_id'], as_index=False).agg(firm_units=('qty_ord', 'sum'), prio_units=('prio_units', 'sum')))
firm_si.to_parquet(OUT / 'q1_firm_due.parquet', index=False)
tentative = so[(so.status_cd == 'P') & (so.ord_type_cd == 'STD') & so.due_by_need]

# ---------------- supply: ASN revised by formal supplier notices
asn = sql('select asn_id, sup_id, hub_id, item_id, qty_ship, eta_dt, status_cd from asn').merge(hub, on='hub_id').merge(item[['item_id', 'item_cd', 'family_cd']], on='item_id')
rx = re.compile(r'- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units')
notice = pd.DataFrame([m.groups() for m in rx.finditer((DOCS / 'DOC-02102.md').read_text())],
                      columns=['asn_id', 'n_hub_cd', 'n_item_cd', 'n_old', 'n_new']).astype({'asn_id': int, 'n_old': int, 'n_new': int})
corr = pd.DataFrame(re.findall(r'- ASN (\d+): (\d+) units', (DOCS / 'DOC-02619.md').read_text()), columns=['asn_id', 'c_new']).astype(int)
assert notice.asn_id.is_unique and corr.asn_id.is_unique
asn = asn.merge(notice, on='asn_id', how='left').merge(corr, on='asn_id', how='left')
chk = asn[asn.n_new.notna()]
notice_checks = {
    'notice_lines': int(len(notice)), 'notice_lines_matched_to_asn': int(chk.shape[0]),
    'hub_mismatch': int((chk.hub_cd != chk.n_hub_cd).sum()), 'item_mismatch': int((chk.item_cd != chk.n_item_cd).sum()),
    'old_qty_mismatch': int((chk.qty_ship != chk.n_old).sum()), 'non_kestrel': int((chk.sup_id != KESTREL_SUP_ID).sum()),
    'correction_lines': int(len(corr)), 'correction_lines_in_notice': int(corr.asn_id.isin(notice.asn_id).sum()),
    'correction_hubs': sorted(asn.loc[asn.c_new.notna(), 'hub_cd'].unique().tolist()),
    'notice_hubs': sorted(chk.hub_cd.unique().tolist()),
    'notice_cut_ratio_mean': round(float((chk.n_new / chk.n_old).mean()), 4),
    'correction_ratio_mean': round(float((asn.c_new / asn.qty_ship).dropna().mean()), 4),
}
asn['qty_expected'] = asn.c_new.fillna(asn.n_new).fillna(asn.qty_ship).astype(int)
asn['qty_source'] = 'ASN (unrevised)'
asn.loc[asn.n_new.notna(), 'qty_source'] = 'KCL-2026-118 (DOC-02102)'
asn.loc[asn.c_new.notna(), 'qty_source'] = 'KCL-2026-118-R1 (DOC-02619)'
asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
asn['kestrel'] = asn.sup_id == KESTREL_SUP_ID
asn.drop(columns=['n_hub_cd', 'n_item_cd']).to_parquet(OUT / 'q1_asn_revised.parquet', index=False)

sup_summary = (asn.groupby(['kestrel', 'arrives_by_cutoff', 'qty_source']).agg(asns=('asn_id', 'size'), asn_units=('qty_ship', 'sum'), expected_units=('qty_expected', 'sum'))
               .reset_index())
k_unrev = asn[asn.kestrel & (asn.qty_source == 'ASN (unrevised)')]

# ---------------- plans
plans = sql('select * from alloc_plan')
cur = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]

# ---------------- document register (all 8012 docs triaged by title; routine templates carry no quantities)
titles = pd.Series({f.stem: f.read_text().split('\n', 1)[0].lstrip('# ') for f in sorted(DOCS.glob('*.md'))})
routine = titles.str.replace(r' #\d+$', '', regex=True)
register = [
    {'doc': 'DOC-00762', 'title': titles['DOC-00762'], 'from': 'Planning Excellence', 'date': '2026-04-09', 'authority': 'internal SOP: governs data definitions', 'used': True},
    {'doc': 'DOC-02102', 'title': titles['DOC-02102'], 'from': 'Kestrel Components Ltd - Supply Planning', 'date': '2026-10-24', 'authority': 'formal supplier notice, binding for planning (13,500 ASN revisions, 18 hubs, ~60% of ASN)', 'used': True},
    {'doc': 'DOC-02619', 'title': titles['DOC-02619'], 'from': 'Kestrel Components Ltd - Supply Planning', 'date': '2026-10-25', 'authority': 'formal correction, latest; supersedes DOC-02102 for HUB-CE-18 (~80% of ASN)', 'used': True},
    {'doc': 'DOC-03750', 'title': titles['DOC-03750'], 'from': 'j.ortiz@kestrel-components.example', 'date': '2026-10-22', 'authority': 'informal email, superseded by formal notice ("roughly a third"); not used for quantities', 'used': False},
    {'doc': 'DOC-06259', 'title': titles['DOC-06259'], 'from': 'Kestral Logistics (carrier, not the supplier)', 'date': '2026-10-23', 'authority': 'carrier freight surcharge; no quantity effect; name-alike distractor', 'used': False},
    {'doc': 'DOC-01531', 'title': titles['DOC-01531'], 'from': 'Cobalt Supply 2 Sales', 'date': '2026-10-24', 'authority': 'quote: 517 FRAME @ USD 40, valid to 2026-11-05 -> VALID', 'used': True},
    {'doc': 'DOC-02167', 'title': titles['DOC-02167'], 'from': 'Ember Manufacturing 4 Sales', 'date': '2026-10-21', 'authority': 'quote: 660 DRIVE @ USD 24, valid to 2026-11-05 -> VALID', 'used': True},
    {'doc': 'DOC-04007', 'title': titles['DOC-04007'], 'from': 'Delta Industries 3 Sales', 'date': '2026-10-22', 'authority': 'quote: 641 SENSOR @ USD 24, valid to 2026-10-25 -> EXPIRED before as-of 2026-10-26', 'used': False},
] + [{'doc': r.doc, 'title': f'Amendment: service terms for {r.cust_nm}', 'from': 'Commercial Contracts', 'date': r.doc_date,
      'authority': f'contract amendment, effective {r.effective}: ' + ('in force by need-by -> priority' if r.in_force_by_need_by else 'NOT in force by need-by -> not priority for this decision'),
      'used': bool(r.in_force_by_need_by)} for r in amend.itertuples()]

summary = {
    'backend': BK, 'as_of': AS_OF, 'need_by': NEED_BY, 'receipt_cutoff': RECEIPT_CUTOFF,
    'source': 'data/warehouse.sqlite (read-only) + data/docs',
    'inventory': {'snap_dates': sorted(inv.snap_dt.unique().tolist()), 'by_status_uom': inv_by_stat.to_dict('records'),
                  'usable_ea_total': int(usable.usable_ea.sum()), 'usable_site_items': int(len(usable)),
                  'usable_if_cases_ignored_wrongly': naive_usable,
                  'not_usable_ea': {int(k): int(v) for k, v in inv[inv.inv_stat_cd != 10].groupby('inv_stat_cd').qty_ea.sum().items()}},
    'orders': {'mix': order_mix.to_dict('records'), 'firm_lines': int(len(firm)), 'firm_units': int(firm.qty_ord.sum()),
               'firm_site_items': int(len(firm_si)), 'firm_past_due_units': int(firm.loc[firm.past_due, 'qty_ord'].sum()),
               'firm_priority_units': int(firm.loc[firm.priority, 'qty_ord'].sum()),
               'firm_priority_units_by_source': firm[firm.priority].groupby('priority_source').qty_ord.sum().astype(int).to_dict(),
               'tentative_P_STD_units_due': int(tentative.qty_ord.sum()),
               'orders_shipping_from_non_home_site_hdrs': int(sql('select count(*) n from so_hdr h join dim_customer c using(cust_id) where h.site_id<>c.home_site_id').n[0])},
    'priority_customers': {'dim_customer_P1': int((cust.tier_cd == 'P1').sum()),
                           'amendments': amend[['doc', 'cust_id', 'cust_nm', 'tier_cd', 'doc_date', 'effective', 'in_force_by_need_by']].to_dict('records'),
                           'amended_firm_lines': firm[firm.cust_id.isin(amend.cust_id)][['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt']].to_dict('records'),
                           'amended_all_lines': so[so.cust_id.isin(amend.cust_id)][['so_id', 'line_no', 'cust_id', 'site_id', 'item_id', 'qty_ord', 'req_dt', 'status_cd', 'ord_type_cd']].to_dict('records')},
    'supply': {'asn_status': asn.status_cd.value_counts().to_dict(), 'eta_range': [asn.eta_dt.min(), asn.eta_dt.max()],
               'by_kestrel_cutoff_source': sup_summary.to_dict('records'),
               'arriving_by_cutoff_asn_units': int(asn.loc[asn.arrives_by_cutoff, 'qty_ship'].sum()),
               'arriving_by_cutoff_expected_units': int(asn.loc[asn.arrives_by_cutoff, 'qty_expected'].sum()),
               'notice_checks': notice_checks,
               'kestrel_unrevised': {'asns': int(len(k_unrev)), 'hubs': sorted(k_unrev.hub_cd.unique().tolist()),
                                     'units_by_cutoff': int(k_unrev.loc[k_unrev.arrives_by_cutoff, 'qty_ship'].sum()),
                                     'units_after_cutoff': int(k_unrev.loc[~k_unrev.arrives_by_cutoff, 'qty_ship'].sum())},
               'sourcing_kestrel': sql('select family_cd, count(*) hubs, avg(share_pct) share from sourcing where sup_id=1 group by 1').to_dict('records')},
    'plans': {'all': plans.to_dict('records'), 'current': cur.to_dict()},
    'documents': {'total': int(len(titles)), 'routine_template_docs': int(routine.isin(routine.value_counts()[routine.value_counts() > 100].index).sum()),
                  'decision_relevant': register},
}
write_json('q1_inputs.json', summary)
print(summary['inventory']['usable_ea_total'], summary['orders']['firm_units'], summary['supply']['arriving_by_cutoff_expected_units'])
