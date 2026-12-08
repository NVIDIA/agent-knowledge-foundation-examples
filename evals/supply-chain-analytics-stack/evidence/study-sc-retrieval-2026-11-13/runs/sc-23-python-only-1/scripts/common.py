# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared paths, constants and backend labels. Written against the pandas API so it runs unchanged
under `python -m cudf.pandas` on a GPU host; here it runs on CPU as a control."""
import json, sqlite3, sys
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
DB = DATA / 'warehouse.sqlite'

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'   # receipts count only if eta_dt <= this date (data/SOURCE.md)


def backend(kind='cuDF'):
    accel = 'cudf.pandas' in sys.modules
    if kind == 'cuDF':
        return (f'cudf.pandas (pandas {pd.__version__} API) on GPU' if accel
                else f'pandas {pd.__version__}, CPU control for cuDF')
    if kind == 'cuML':
        import sklearn
        return f'scikit-learn {sklearn.__version__}, CPU control for cuML'
    if kind == 'cuOpt':
        import scipy
        return f'SciPy {scipy.__version__} HiGHS (linprog), CPU control for cuOpt'
    if kind == 'cuGraph':
        import networkx
        return f'networkx {networkx.__version__}, CPU control for cuGraph'
    raise ValueError(kind)


def sql(query, params=()):
    with sqlite3.connect(DB) as c:
        return pd.read_sql(query, c, params=params)


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))
