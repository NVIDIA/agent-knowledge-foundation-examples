# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. Written against the pandas API so the same code runs under `python -m cudf.pandas`."""
import json
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
DB = DATA / 'warehouse.sqlite'

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
ARRIVE_BY = '2026-11-01'


def backend():
    """Report the dataframe backend that actually ran (cudf.pandas shows up only if it was loaded)."""
    if 'cudf.pandas' in sys.modules or 'cudf' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def q(sql, params=None):
    con = sqlite3.connect(DB)
    try:
        return pd.read_sql(sql, con, params=params)
    finally:
        con.close()


def write_json(name, obj):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


def read(name, **kw):
    return pd.read_csv(OUT / name, **kw)
