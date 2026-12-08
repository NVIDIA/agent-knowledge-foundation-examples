# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders. Written against the pandas API so it runs unchanged under `python -m cudf.pandas`."""
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
DB = DATA / 'warehouse.sqlite'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'
DISRUPTED_SUP = 1  # Kestrel Components Ltd


def backend(lib='pandas', role='cuDF'):
    """Report what actually ran. cudf.pandas sets a module flag when it is the active proxy."""
    accel = 'cudf.pandas' in sys.modules
    if lib == 'pandas':
        if accel:
            return f'cudf.pandas (GPU) proxy over pandas {pd.__version__}'
        return f'pandas {pd.__version__}, CPU control for {role}'
    return f'{lib}, CPU control for {role}'


def q(sql, params=None):
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query(sql, con, params=params)


def write_json(name, obj):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


def parse_kestrel_notices():
    """Return per-ASN revised quantities from the formal notice and its correction (correction wins)."""
    base = (DOCS / 'DOC-04067.md').read_text()
    corr = (DOCS / 'DOC-05188.md').read_text()
    rx = re.compile(r'^- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units$', re.M)
    n = pd.DataFrame(rx.findall(base), columns=['asn_id', 'hub_cd', 'item_cd', 'qty_old', 'qty_notice'])
    for c in ['asn_id', 'qty_old', 'qty_notice']:
        n[c] = n[c].astype(int)
    rc = re.compile(r'^- ASN (\d+): (\d+) units$', re.M)
    c = pd.DataFrame(rc.findall(corr), columns=['asn_id', 'qty_r1']).astype(int)
    n = n.merge(c, on='asn_id', how='outer', indicator='src')
    return n
