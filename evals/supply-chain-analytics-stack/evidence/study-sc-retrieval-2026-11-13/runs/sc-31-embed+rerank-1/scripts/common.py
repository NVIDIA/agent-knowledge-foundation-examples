# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers: paths, backend labels, data loading. Written so scripts run unchanged under
`python -m cudf.pandas` (pandas API only) on a GPU host."""
import json
import os
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
CSV = DATA / 'csv'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
ARRIVE_BY = '2026-11-01'
DISRUPTED_SUP = 1  # Kestrel Components Ltd


def pandas_backend():
    if 'cudf' in sys.modules or 'cudf.pandas' in sys.modules:
        try:
            import cudf
            return f'cudf.pandas {cudf.__version__} (GPU, cuDF accelerator active)'
        except Exception:
            pass
    return f'pandas {pd.__version__}, CPU control for cuDF'


def read(name, **kw):
    return pd.read_csv(CSV / f'{name}.csv', **kw)


def write_json(name, obj):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


def write_csv(df, name, backend):
    """CSV outputs carry the backend in a sidecar so the CSV columns stay as specified."""
    df.to_csv(OUT / name, index=False)
    meta = OUT / (name + '.meta.json')
    with open(meta, 'w') as f:
        json.dump({'file': name, 'rows': int(len(df)), 'backend': backend}, f, indent=2)
