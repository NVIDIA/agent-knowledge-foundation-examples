# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. Plain pandas so each script runs unchanged under `python -m cudf.pandas`."""
import json
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parent.parent
DATA = RUN / 'data'
DB = DATA / 'warehouse.sqlite'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'
DISRUPTED_SUP = 1  # Kestrel Components Ltd


def backend(what='cuDF'):
    """Return the backend label for the dataframe library that actually ran."""
    if 'cudf' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for {what}'


def sql(query, params=None):
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query(query, con, params=params)


def write_json(name, obj):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


def parse_supplier_notices():
    """Parse KCL-2026-118 (DOC-06881) and its correction R1 (DOC-02853).

    Returns DataFrame asn_id, notice_hub_cd, notice_item_cd, notice_orig_qty, notice_qty, correction_qty, source.
    """
    base = (DOCS / 'DOC-06881.md').read_text()
    rows = []
    for m in re.finditer(r'- ASN (\d+) \(([^,]+), item ([^)]+)\): (\d+) -> (\d+) units', base):
        rows.append((int(m.group(1)), m.group(2), m.group(3), int(m.group(4)), int(m.group(5))))
    notice = pd.DataFrame(rows, columns=['asn_id', 'notice_hub_cd', 'notice_item_cd', 'notice_orig_qty', 'notice_qty'])
    corr = (DOCS / 'DOC-02853.md').read_text()
    crow = [(int(m.group(1)), int(m.group(2))) for m in re.finditer(r'- ASN (\d+): (\d+) units', corr)]
    correction = pd.DataFrame(crow, columns=['asn_id', 'correction_qty'])
    return notice, correction


def usable_stock():
    """SOP-114: status 10 only; CS -> EA via dim_item.case_qty; WH- codes -> site via site_alias."""
    inv = sql("""select i.loc_cd, i.item_cd, i.inv_stat_cd, i.qty, i.uom_cd, a.site_id, d.item_id, d.case_qty, d.family_cd
                 from inv_snapshot i join site_alias a on a.alias_cd = i.loc_cd
                 join dim_item d on d.item_cd = i.item_cd""")
    inv['inv_stat_cd'] = inv['inv_stat_cd'].astype(str).str.strip()
    inv['qty_ea'] = inv['qty'] * inv['case_qty'].where(inv['uom_cd'] == 'CS', 1)
    return inv


def firm_demand():
    """SOP-114: so_hdr status R, type STD, req_dt <= need-by."""
    return sql("""select h.so_id, l.line_no, h.cust_id, h.site_id, l.item_id, l.qty_ord, l.req_dt, h.ord_dt
                  from so_hdr h join so_line l using(so_id)
                  where h.status_cd = 'R' and h.ord_type_cd = 'STD' and l.req_dt <= ?""", params=(NEED_BY,))
