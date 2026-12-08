# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared paths, constants and helpers. Written with the pandas API so it runs unchanged under cudf.pandas."""
import json
import os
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
RECEIPT_CUTOFF = '2026-11-01'   # receipts count if they arrive by this date (data/SOURCE.md)


def backend(kind='cuDF'):
    """Report the dataframe backend that actually ran (cudf.pandas proxies show up in the module path)."""
    mod = type(pd.DataFrame()).__module__
    if 'cudf' in mod or 'cudf.pandas' in str(type(pd.DataFrame)):
        return f'cudf.pandas (GPU) pandas-API {pd.__version__}'
    return f'pandas {pd.__version__}, CPU control for {kind}'


def read(name, **kw):
    return pd.read_csv(CSV / f'{name}.csv', **kw)


def write_json(name, obj):
    with open(OUT / name, 'w') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))


def nvidia_post(path, body, timeout=120):
    import urllib.request
    ep = os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/')
    req = urllib.request.Request(ep + path, data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + os.environ['NVIDIA_INFERENCE_API_KEY'],
                                          'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)
