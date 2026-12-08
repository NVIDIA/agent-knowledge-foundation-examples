# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. pandas/networkx/scikit-learn/SciPy-HiGHS are CPU controls for cuDF/cuGraph/cuML/cuOpt.
Written with plain pandas so the scripts can run unchanged under `python -m cudf.pandas`."""
import json
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parent.parent
DATA = RUN / 'data'
DB = DATA / 'warehouse.sqlite'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
ARRIVE_BY = '2026-11-01'
DISRUPTED_SUP = 1  # Kestrel Components Ltd


def backend(lib='pandas'):
    """Name the library that actually ran. cudf.pandas sets a module attribute when active."""
    if 'cudf' in sys.modules:
        import cudf  # noqa
        return f'cudf.pandas {cudf.__version__} (GPU)'
    if lib == 'pandas':
        return f'pandas {pd.__version__}, CPU control for cuDF'
    if lib == 'networkx':
        import networkx as nx
        return f'networkx {nx.__version__}, CPU control for cuGraph; pandas {pd.__version__}, CPU control for cuDF'
    if lib == 'sklearn':
        import sklearn
        return f'scikit-learn {sklearn.__version__}, CPU control for cuML; pandas {pd.__version__}, CPU control for cuDF'
    if lib == 'highs':
        import scipy
        return f'SciPy {scipy.__version__} HiGHS (linprog), CPU control for cuOpt; pandas {pd.__version__}, CPU control for cuDF'
    return lib


def q(sql, params=()):
    with sqlite3.connect(f'file:{DB}?mode=ro', uri=True) as con:
        return pd.read_sql_query(sql, con, params=params)


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def read_doc(doc_id):
    return (DOCS / f'{doc_id}.md').read_text()
