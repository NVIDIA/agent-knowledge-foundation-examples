# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. Written against the pandas API so the same code runs under `python -m cudf.pandas` on GPU."""
import json
import re
import sqlite3
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'


def backend(role='cuDF'):
    """Report the dataframe backend that actually ran."""
    mod = type(pd.DataFrame()).__module__
    if 'cudf' in mod or 'cudf.pandas' in __import__('sys').modules:
        return f'cudf.pandas (pandas {pd.__version__} API) on GPU'
    return f'pandas {pd.__version__}, CPU control for {role}'


def con():
    return sqlite3.connect(DATA / 'warehouse.sqlite')


def q(sql):
    with con() as c:
        return pd.read_sql(sql, c)


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def parse_notice(path, pattern):
    return re.findall(pattern, (DOCS / path).read_text())
