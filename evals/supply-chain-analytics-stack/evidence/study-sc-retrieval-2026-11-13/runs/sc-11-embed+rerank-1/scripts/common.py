# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. Written against the pandas API so the same code runs under `python -m cudf.pandas`."""
import json
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
ARRIVE_BY = '2026-11-01'
KESTREL_SUP_ID = 1


def backend():
    """Describe the dataframe backend that actually ran (cudf.pandas proxies pandas when active)."""
    if 'cudf.pandas' in sys.modules or 'cudf' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def con():
    return sqlite3.connect(f'file:{DATA / "warehouse.sqlite"}?mode=ro', uri=True)


def sql(q, params=()):
    with con() as c:
        return pd.read_sql_query(q, c, params=params)


def write_json(name, obj):
    obj = {'backend': backend(), **obj}
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def write_csv(name, df, note_backend=True):
    df.to_csv(OUT / name, index=False)
    if note_backend:
        (OUT / (name + '.meta.json')).write_text(json.dumps({'backend': backend(), 'rows': int(len(df))}, indent=2))


ASN_LINE = re.compile(r'- ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units')


ASN_SHORT = re.compile(r'- ASN (\d+): (\d+) units')


def parse_notice(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        m = ASN_LINE.match(line.strip())
        if m:
            rows.append(dict(asn_id=int(m[1]), hub_cd=m[2], item_cd=m[3], qty_orig_doc=int(m[4]), qty_rev=int(m[5])))
            continue
        m = ASN_SHORT.match(line.strip())
        if m:
            rows.append(dict(asn_id=int(m[1]), hub_cd=None, item_cd=None, qty_orig_doc=None, qty_rev=int(m[2])))
    return pd.DataFrame(rows)
