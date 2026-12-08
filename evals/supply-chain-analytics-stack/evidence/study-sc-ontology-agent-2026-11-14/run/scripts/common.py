# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders and constants. Plain pandas so the scripts run unchanged under `python -m cudf.pandas`."""
import json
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
RECEIPT_CUTOFF = '2026-11-01'
DISRUPTED_SUPPLIER = 1  # Kestrel Components Ltd (dim_supplier)


def backend(gpu_lib='cuDF'):
    if 'cudf.pandas' in sys.modules or 'cudf' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for {gpu_lib}'


def load(name, **kw):
    return pd.read_csv(CSV / f'{name}.csv', **kw)


def save_json(name, obj):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=1, default=str)


def save_csv(df, name, meta_backend):
    """CSV plus a sidecar recording the backend that produced it."""
    df.to_csv(OUT / name, index=False)
    save_json(name.rsplit('.', 1)[0] + '.meta.json', {'file': f'outputs/{name}', 'rows': int(len(df)),
                                                       'backend': meta_backend})
