# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders. Business definitions follow SOP-114 (DOC-07120), the governing data-definition document.

Written against the pandas API so the same code runs under `python -m cudf.pandas` on a GPU.
"""
import re
import sqlite3
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DB = RUN / 'data' / 'warehouse.sqlite'
DOCS = RUN / 'data' / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'
DISRUPTED_SUPPLIER = 1  # Kestrel Components Ltd


def backend():
    import sys
    if 'cudf' in sys.modules or 'cudf.pandas' in sys.modules:
        return f'cudf.pandas {pd.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def q(sql):
    with sqlite3.connect(DB) as con:
        return pd.read_sql(sql, con)


def usable_stock():
    """Status 10 only; CS converted to EA with dim_item.case_qty; WH loc -> site via site_alias."""
    inv = q("select loc_cd, item_cd, inv_stat_cd, qty, uom_cd from inv_snapshot where snap_dt = '2026-10-26'")
    items = q('select item_id, item_cd, family_cd, case_qty from dim_item')
    alias = q('select alias_cd as loc_cd, site_id from site_alias')
    inv = inv.merge(items, on='item_cd', how='left').merge(alias, on='loc_cd', how='left')
    assert inv.item_id.notna().all() and inv.site_id.notna().all()
    inv['qty_ea'] = inv.qty.where(inv.uom_cd == 'EA', inv.qty * inv.case_qty)
    inv['inv_stat_cd'] = inv.inv_stat_cd.astype(int)
    inv['usable'] = inv.inv_stat_cd == 10
    return inv


def firm_due_orders():
    """SO lines on headers status R & type STD with req_dt <= need-by (includes past-due)."""
    so = q(f"""select h.so_id, h.cust_id, h.site_id, l.line_no, l.item_id, l.qty_ord, l.req_dt
               from so_hdr h join so_line l using(so_id)
               where h.status_cd = 'R' and h.ord_type_cd = 'STD' and l.req_dt <= '{NEED_BY}'""")
    return so


def priority_contracts():
    """Contract amendments (Commercial Contracts) -> priority-one accounts in force on the need-by date."""
    rows = []
    for f in sorted(DOCS.glob('*.md')):
        t = f.read_text()
        if not t.startswith('# Amendment: service terms'):
            continue
        m = re.search(r'Effective (\d{4}-\d{2}-\d{2}), (.+?) (\d+) (?:is designated|becomes) a priority-one account', t)
        date = re.search(r'Date: (\S+)', t).group(1)
        rows.append({'doc': f.stem, 'cust_id': int(m.group(3)), 'cust_nm': f'{m.group(2)} {m.group(3)}',
                     'effective': m.group(1), 'doc_date': date,
                     'in_force_by_need_by': m.group(1) <= NEED_BY})
    return pd.DataFrame(rows)


def supplier_revisions():
    """KCL-2026-118 (DOC-05691) revised quantities, then KCL-2026-118-R1 (DOC-01483) for HUB-CE-18."""
    pat = re.compile(r'- ASN (\d+) \((\S+), item (\S+)\): (\d+) -> (\d+) units')
    n = pd.DataFrame([pat.match(l).groups() for l in open(DOCS / 'DOC-05691.md') if l.startswith('- ASN')],
                     columns=['asn_id', 'hub_cd', 'item_cd', 'qty_before', 'qty_notice'])
    n = n.astype({'asn_id': int, 'qty_before': int, 'qty_notice': int})
    c = pd.DataFrame([re.match(r'- ASN (\d+): (\d+) units', l).groups() for l in open(DOCS / 'DOC-01483.md')
                      if l.startswith('- ASN')], columns=['asn_id', 'qty_correction']).astype(int)
    return n.merge(c, on='asn_id', how='left')


def arrivals(scenario='base'):
    """Hub-item units arriving by the receipt cutoff.

    base:   ASN qty, overridden by KCL-2026-118, overridden by R1 for HUB-CE-18 (formal notices govern, SOP-114).
    worse:  base, plus (a) R1 partial recovery fails (CE-18 back to KCL-118 60%) and (b) Kestrel ASNs not named in
            the notice (hubs 19-30) are cut by the same 40%. Hypothetical stress, not a supplier statement.
    """
    asn = q('select a.asn_id, a.sup_id, a.hub_id, a.item_id, a.qty_ship, a.eta_dt, i.family_cd '
            'from asn a join dim_item i using(item_id)')
    rev = supplier_revisions()
    asn = asn.merge(rev[['asn_id', 'qty_notice', 'qty_correction']], on='asn_id', how='left')
    asn['qty_expected'] = asn.qty_correction.fillna(asn.qty_notice).fillna(asn.qty_ship)
    if scenario == 'worse':
        asn['qty_expected'] = asn.qty_notice.fillna(asn.qty_ship)
        unnamed = (asn.sup_id == DISRUPTED_SUPPLIER) & asn.qty_notice.isna()
        asn.loc[unnamed, 'qty_expected'] = (asn.loc[unnamed, 'qty_ship'] * 0.6).round()
    elif scenario == 'severe':  # hypothetical stress: every Kestrel ASN delivers only 30% of the original ASN
        k = asn.sup_id == DISRUPTED_SUPPLIER
        asn.loc[k, 'qty_expected'] = (asn.loc[k, 'qty_ship'] * 0.3).round()
    elif scenario == 'asn_unrevised':
        asn['qty_expected'] = asn.qty_ship
    asn['qty_expected'] = asn.qty_expected.astype(int)
    asn['in_window'] = asn.eta_dt <= RECEIPT_CUTOFF
    return asn
