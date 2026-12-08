# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. pandas/scikit-learn/SciPy-HiGHS/networkx are CPU controls for cuDF/cuML/cuOpt/cuGraph.
Written with plain pandas API so `python -m cudf.pandas timed.py scripts/<x>.py` runs unchanged."""
import json, hashlib, os, re
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
CSV = DATA / 'csv'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
RECEIPT_CUTOFF = '2026-11-01'
NEED_BY = '2026-11-02'


def backend(kind='df'):
    pdv = pd.__version__
    accel = 'cudf.pandas' if 'cudf' in str(type(pd.DataFrame)) or os.environ.get('CUDF_PANDAS_ACTIVE') else None
    if kind == 'df':
        return f'cudf.pandas (pandas {pdv} API)' if accel else f'pandas {pdv}, CPU control for cuDF'
    if kind == 'lp':
        import scipy
        return f'scipy {scipy.__version__} linprog(method="highs"), CPU control for cuOpt LP'
    if kind == 'ml':
        import sklearn
        return f'scikit-learn {sklearn.__version__}, CPU control for cuML'
    if kind == 'graph':
        import networkx
        return f'networkx {networkx.__version__}, CPU control for cuGraph'


def read(name, **kw):
    return pd.read_csv(CSV / f'{name}.csv', **kw)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:16]


def dump(obj, name):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


def save_csv(df, name, backend_label):
    df = df.copy()
    df['backend'] = backend_label
    df.to_csv(OUT / name, index=False)


def rd(name, **kw):
    """read an upstream output, dropping its backend provenance column."""
    return pd.read_csv(OUT / name, **kw).drop(columns='backend', errors='ignore')
