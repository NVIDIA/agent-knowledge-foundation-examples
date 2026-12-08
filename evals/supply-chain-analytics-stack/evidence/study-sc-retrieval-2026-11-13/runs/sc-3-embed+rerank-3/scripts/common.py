# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers: read-only source access, backend labels, constants."""
import json, os, sqlite3, sys
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
ARRIVE_BY = '2026-11-01'


def backend():
    if 'cudf' in sys.modules:
        import cudf
        return f'cudf {cudf.__version__} (cudf.pandas)'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def con():
    return sqlite3.connect(f"file:{DATA / 'warehouse.sqlite'}?mode=ro", uri=True)


def q(sql):
    with con() as c:
        return pd.read_sql(sql, c)


def dump(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p
