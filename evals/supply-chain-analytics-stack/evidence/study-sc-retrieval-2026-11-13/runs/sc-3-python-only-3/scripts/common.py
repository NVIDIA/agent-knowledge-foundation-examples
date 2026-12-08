# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. Written against the pandas API so it runs unchanged under `python -m cudf.pandas`."""
import json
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
KESTREL_SUP_ID = 1


def backend(kind='cuDF'):
    """Report the dataframe backend that actually ran."""
    if 'cudf' in sys.modules or 'cudf.pandas' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for {kind}'


def sql(q, params=None):
    with sqlite3.connect(f'file:{DB}?mode=ro', uri=True) as c:
        return pd.read_sql(q, c, params=params)


def write_json(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def read(name):
    return pd.read_parquet(OUT / name)
