# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders. pandas is the CPU control for cuDF: the same code runs under `python -m cudf.pandas`."""
import json, re, sqlite3, sys
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DB = RUN / 'data' / 'warehouse.sqlite'
DOCS = RUN / 'data' / 'docs'
OUT = RUN / 'outputs'; OUT.mkdir(exist_ok=True)
AS_OF, ARRIVE_BY, NEED_BY = '2026-10-26', '2026-11-01', '2026-11-02'
KESTREL = 1


def backend(analog='cuDF'):
    if 'cudf' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for {analog}'


def sql(q, params=()):
    with sqlite3.connect(DB) as c:
        return pd.read_sql_query(q, c, params=params)


def save(df, name):
    df.to_csv(OUT / name, index=False)
    return OUT / name


def write_json(obj, name):
    (OUT / name).write_text(json.dumps(obj, indent=1, default=str))
