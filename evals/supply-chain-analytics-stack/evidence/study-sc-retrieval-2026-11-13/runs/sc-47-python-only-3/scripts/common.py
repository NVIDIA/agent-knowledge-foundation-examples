# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers: paths, constants from data/SOURCE.md and SOP-114 (DOC-06788), backend labels."""
import json
import re
import sqlite3
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parent.parent
DATA = RUN / 'data'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'          # receipts count if they arrive by this date (SOURCE.md)
DISRUPTED_SUPPLIER = 1                 # Kestrel Components Ltd (dim_supplier)

BACKEND = {
    'dataframe': f'pandas {pd.__version__}, CPU control for cuDF',
}


def backend(**extra):
    b = dict(BACKEND)
    b.update(extra)
    return b


def con():
    return sqlite3.connect(DATA / 'warehouse.sqlite')


def q(sql, c=None):
    c = c or con()
    return pd.read_sql(sql, c)


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def parse_notice(path):
    """Parse ASN revision lines from a Kestrel notice. Returns DataFrame asn_id, hub_cd, item_cd, qty_from, qty_to."""
    rows = []
    full = re.compile(r'^- ASN (\d+) \(([^,]+), item ([^)]+)\): (\d+) -> (\d+) units')
    short = re.compile(r'^- ASN (\d+): (\d+) units')
    for line in Path(path).read_text().splitlines():
        m = full.match(line)
        if m:
            rows.append(dict(asn_id=int(m[1]), hub_cd=m[2], item_cd=m[3], qty_from=int(m[4]), qty_to=int(m[5])))
            continue
        m = short.match(line)
        if m:
            rows.append(dict(asn_id=int(m[1]), hub_cd=None, item_cd=None, qty_from=None, qty_to=int(m[2])))
    return pd.DataFrame(rows)
