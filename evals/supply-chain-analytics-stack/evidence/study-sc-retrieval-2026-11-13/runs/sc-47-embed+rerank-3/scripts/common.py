# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders. Plain pandas so the same code runs under `python -m cudf.pandas` on GPU."""
import json, re, sqlite3, sys
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA, OUT = RUN / 'data', RUN / 'outputs'
OUT.mkdir(exist_ok=True)
AS_OF, RECEIPT_CUTOFF, NEED_BY = '2026-10-26', '2026-11-01', '2026-11-02'
DISRUPTED_SUP = 1  # Kestrel Components Ltd (sup_id 1); see q1


def backend(control_for='cuDF'):
    if 'cudf' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for {control_for}'


def table(name, cols='*'):
    with sqlite3.connect(DATA / 'warehouse.sqlite') as con:
        return pd.read_sql(f'select {cols} from {name}', con)


def doc(doc_id):
    return (DATA / 'docs' / f'{doc_id}.md').read_text()


def retrieved(query, k=0):
    """Doc id ranked k by the embed+rerank retrieval in q0."""
    return json.load(open(OUT / 'doc_retrieval.json'))['queries'][query]['hits'][k]['doc']


def write_json(path, obj):
    json.dump(obj, open(OUT / path, 'w'), indent=1, default=str)
