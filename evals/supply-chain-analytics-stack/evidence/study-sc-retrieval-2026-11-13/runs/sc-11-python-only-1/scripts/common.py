# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders. Written for pandas so it runs unchanged under `python -m cudf.pandas`."""
import json, re, sqlite3, sys
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
DB = DATA / 'warehouse.sqlite'
AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'
KESTREL_SUP_ID = 1


def backend():
    if 'cudf' in sys.modules or 'cudf.pandas' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def sql(q, params=()):
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query(q, con, params=params)


def write_json(name, obj):
    obj = {'backend': backend(), **obj}
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def write_csv(df, name):
    # backend recorded in a sidecar so the CSV keeps a clean schema
    df.to_csv(OUT / name, index=False)
    (OUT / (name + '.meta.json')).write_text(json.dumps({'backend': backend(), 'rows': int(len(df))}, indent=2))
