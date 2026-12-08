# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders and constants. Plain pandas so the same code runs under `python -m cudf.pandas`."""
import json
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parent.parent
DATA = RUN / 'data'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
DB = DATA / 'warehouse.sqlite'

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'
DISRUPTED_SUP = 1  # Kestrel Components Ltd


def backend(kind='cuDF'):
    if 'cudf' in sys.modules:
        import cudf
        return f'cudf {cudf.__version__} via cudf.pandas (GPU)'
    return f'pandas {pd.__version__}, CPU control for {kind}'


def sql(q):
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query(q, con)


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def usable_stock():
    """SOP-114 (DOC-06788): status 10 only; CS -> EA via case_qty; WH loc -> site via site_alias."""
    inv = sql("select i.loc_cd, i.item_cd, i.inv_stat_cd, i.qty, i.uom_cd, a.site_id, d.item_id, d.case_qty "
              "from inv_snapshot i join site_alias a on a.alias_cd=i.loc_cd join dim_item d on d.item_cd=i.item_cd")
    inv['inv_stat_cd'] = inv['inv_stat_cd'].astype(int)
    inv['units'] = inv['qty'] * inv['case_qty'].where(inv['uom_cd'] == 'CS', 1)
    return inv


def firm_due():
    """SOP-114: so_hdr status R and type STD, req_dt <= need-by."""
    return sql(f"select h.so_id, h.cust_id, h.site_id, l.line_no, l.item_id, l.qty_ord, l.req_dt "
               f"from so_hdr h join so_line l using(so_id) "
               f"where h.status_cd='R' and h.ord_type_cd='STD' and l.req_dt <= '{NEED_BY}'")


def parse_notices():
    """Formal notice KCL-2026-118 (DOC-06881) then correction R1 (DOC-02853, later, overrides for HUB-CE-18)."""
    base = (DATA / 'docs' / 'DOC-06881.md').read_text()
    rev = {int(a): (int(o), int(n)) for a, o, n in
           re.findall(r'ASN (\d+) \([^)]*\): (\d+) -> (\d+) units', base)}
    corr = (DATA / 'docs' / 'DOC-02853.md').read_text()
    cor = {int(a): int(n) for a, n in re.findall(r'ASN (\d+): (\d+) units', corr)}
    rows = []
    for a, (o, n) in rev.items():
        rows.append({'asn_id': a, 'qty_original': o, 'qty_notice_118': n,
                     'qty_corrected_r1': cor.get(a), 'qty_binding': cor.get(a, n),
                     'source_doc': 'DOC-02853 (R1)' if a in cor else 'DOC-06881 (KCL-2026-118)'})
    extra = set(cor) - set(rev)
    return pd.DataFrame(rows), extra


def expected_supply():
    """ASN rows arriving by the receipt cutoff with Kestrel revisions applied."""
    asn = sql("select * from asn")
    rev, _ = parse_notices()
    asn = asn.merge(rev[['asn_id', 'qty_binding', 'source_doc']], on='asn_id', how='left')
    asn['qty_expected'] = asn['qty_binding'].fillna(asn['qty_ship']).astype('int64')
    asn['source_doc'] = asn['source_doc'].fillna('asn table')
    asn['in_window'] = asn['eta_dt'] <= RECEIPT_CUTOFF
    return asn


def site_items():
    """Site-item carry set (fcst_weekly keys; identical to sales_hist_wk and inventory key sets) with hub and family."""
    return sql("select distinct f.site_id, f.item_id, s.hub_id, d.family_cd from fcst_weekly f "
               "join dim_site s using(site_id) join dim_item d using(item_id) where f.wk_start='2026-11-02'")


def hub_item_supply(asn, col='qty_expected'):
    w = asn[asn['in_window']]
    return w.groupby(['hub_id', 'item_id'], as_index=False)[col].sum().rename(columns={col: 'supply'})


def largest_remainder(df, share_col, total_col, keys=('hub_id', 'item_id')):
    """Integerise df[share_col] (fractional units) so each group sums to its integer total."""
    import numpy as np
    df = df.copy()
    base = np.floor(df[share_col] + 1e-9)
    df['_base'] = base
    df['_rem'] = df[share_col] - base
    left = (df.groupby(list(keys))[total_col].transform('first') - df.groupby(list(keys))['_base'].transform('sum'))
    df['_rank'] = df.sort_values(['_rem', 'site_id'], ascending=[False, True]).groupby(list(keys)).cumcount()
    df['units'] = (df['_base'] + (df['_rank'] < left.round()).astype(int)).astype('int64')
    return df.drop(columns=['_base', '_rem', '_rank'])


def equal_split(supply, carry):
    """Current-rule analog (plan v3 REL): hub-item supply split equally across carrying sites."""
    d = carry.merge(supply, on=['hub_id', 'item_id'], how='inner')
    d['n'] = d.groupby(['hub_id', 'item_id'])['site_id'].transform('size')
    d['share'] = d['supply'] / d['n']
    return largest_remainder(d, 'share', 'supply')[['site_id', 'item_id', 'hub_id', 'family_cd', 'units']]


def priority_customers():
    """Contract amendments effective on/before need-by (DOC-01407, DOC-01685, DOC-04571).
    DOC-02553 (Harbor Health 1313) is effective 2026-12-02, after the need-by date: excluded."""
    return {137: 'DOC-01407', 2445: 'DOC-01685', 1640: 'DOC-04571'}


def need_table():
    """Per site-item: usable stock, firm due (split P1-contract / other), net firm shortfall before arrivals."""
    inv = usable_stock()
    use = inv[inv['inv_stat_cd'] == 10].groupby(['site_id', 'item_id'], as_index=False)['units'].sum() \
        .rename(columns={'units': 'stock'})
    fd = firm_due()
    pc = priority_customers()
    fd['p1'] = fd['cust_id'].isin(list(pc))
    g = fd.groupby(['site_id', 'item_id'])
    due = g['qty_ord'].sum().rename('firm_due').to_frame()
    due['firm_due_p1'] = fd[fd['p1']].groupby(['site_id', 'item_id'])['qty_ord'].sum()
    due = due.fillna(0).reset_index()
    t = site_items().merge(use, on=['site_id', 'item_id'], how='left').merge(due, on=['site_id', 'item_id'], how='left')
    t[['stock', 'firm_due', 'firm_due_p1']] = t[['stock', 'firm_due', 'firm_due_p1']].fillna(0).astype('int64')
    # stock serves P1 contract orders first, then other firm orders
    t['net_p1'] = (t['firm_due_p1'] - t['stock']).clip(lower=0)
    t['net_firm'] = (t['firm_due'] - t['stock']).clip(lower=0)
    t['net_other'] = t['net_firm'] - t['net_p1']
    return t
