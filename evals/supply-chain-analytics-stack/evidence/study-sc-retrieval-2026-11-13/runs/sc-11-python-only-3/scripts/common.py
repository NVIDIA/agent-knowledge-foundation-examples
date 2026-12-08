# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. Plain pandas/numpy so the same code runs under `python -m cudf.pandas` on a GPU."""
import json, re, sqlite3, sys
from pathlib import Path
import pandas as pd
import numpy as np

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
DB = DATA / 'warehouse.sqlite'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'


def backend():
    mods = sys.modules
    if 'cudf' in mods and getattr(pd, '__name__', '') and 'cudf' in str(type(pd.DataFrame)):
        return f'cudf.pandas {mods["cudf"].__version__}'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def q(sql, params=()):
    with sqlite3.connect(DB) as c:
        return pd.read_sql_query(sql, c, params=params)


def write_json(name, obj):
    obj = dict(obj)
    obj.setdefault('backend', backend())
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def save(df, name, **meta):
    """Save a table and a sidecar recording the backend that ran."""
    p = OUT / name
    if name.endswith('.parquet'):
        df.to_parquet(p, index=False)
    else:
        df.to_csv(p, index=False)
    side = {'file': name, 'rows': int(len(df)), 'columns': list(df.columns), 'backend': backend(), **meta}
    (OUT / (name.rsplit('.', 1)[0] + '.meta.json')).write_text(json.dumps(side, indent=2, default=str))
    return p


def load(name):
    p = OUT / name
    return pd.read_parquet(p) if name.endswith('.parquet') else pd.read_csv(p)
