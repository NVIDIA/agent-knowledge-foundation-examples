# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders. Written for pandas so it runs unchanged under `python -m cudf.pandas`."""
import sys, json, os
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
CSV = RUN / 'data' / 'csv'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
AS_OF, NEED_BY, RECEIPT_CUTOFF = '2026-10-26', '2026-11-02', '2026-11-01'


def backend(kind='cuDF'):
    if 'cudf' in sys.modules or 'cudf.pandas' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for {kind}'


def read(name, **kw):
    return pd.read_csv(CSV / f'{name}.csv', **kw)


def write_json(name, obj):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
