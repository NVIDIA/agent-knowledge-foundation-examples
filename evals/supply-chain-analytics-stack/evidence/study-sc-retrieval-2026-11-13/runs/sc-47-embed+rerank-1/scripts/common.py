# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared paths, constants and loaders. Pandas code written to run unchanged under `python -m cudf.pandas`."""
import json
import os
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parent.parent
DATA = RUN / 'data'
CSV = DATA / 'csv'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'
DISRUPTED_SUP = 1  # Kestrel Components Ltd (dim_supplier)


def backend():
    if 'cudf' in sys.modules or 'cudf.pandas' in sys.modules:
        return f'cudf.pandas (pandas API {pd.__version__}) on GPU'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def read(name, **kw):
    return pd.read_csv(CSV / f'{name}.csv', **kw)


def write_json(name, obj):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(name):
    with open(OUT / name) as f:
        return json.load(f)
