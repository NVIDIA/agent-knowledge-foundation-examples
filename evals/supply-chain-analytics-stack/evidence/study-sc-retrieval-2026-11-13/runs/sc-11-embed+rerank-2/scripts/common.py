# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. pandas/NumPy here are CPU controls for cuDF (run unchanged under `-m cudf.pandas`)."""
import json, os, sqlite3, sys
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parent.parent
DATA = RUN / 'data'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'


def backend():
    if 'cudf' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def q(sql, params=()):
    with sqlite3.connect(DATA / 'warehouse.sqlite') as c:
        return pd.read_sql(sql, c, params=params)


def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def load_json(name):
    return json.loads((OUT / name).read_text())
