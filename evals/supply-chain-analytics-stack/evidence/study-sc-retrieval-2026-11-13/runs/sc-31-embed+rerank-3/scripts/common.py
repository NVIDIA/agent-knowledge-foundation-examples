# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. CPU control path: pandas/sqlite3 (CPU control for cuDF); runs unchanged under cudf.pandas."""
import json, sqlite3, os
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'


def backend():
    mod = type(pd.DataFrame()).__module__
    if 'cudf' in mod or 'cudf.pandas' in __import__('sys').modules:
        return f'cudf.pandas (pandas {pd.__version__} API)'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def sql(q, params=()):
    con = sqlite3.connect(DATA / 'warehouse.sqlite')
    try:
        return pd.read_sql_query(q, con, params=params)
    finally:
        con.close()


def write_json(name, obj):
    obj = {'backend': backend(), **obj}
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def write_csv(name, df, note=None):
    df = df.copy()
    df['backend'] = backend()
    df.to_csv(OUT / name, index=False)


def largest_remainder(df, key_cols, share_col, total_col, out_col):
    """Integer apportionment of total_col (per key) by share_col weights, deterministic tie-break."""
    import numpy as np
    d = df.copy()
    wsum = d.groupby(key_cols)[share_col].transform('sum')
    raw = np.where(wsum > 0, d[total_col] * d[share_col] / wsum.where(wsum > 0, 1), 0.0)
    base = np.floor(raw + 1e-9)
    d['_frac'] = raw - base
    d[out_col] = base.astype('int64')
    left = (d[total_col] - d.groupby(key_cols)[out_col].transform('sum')).round().astype('int64')
    d['_rk'] = d.sort_values(['_frac'], ascending=False, kind='mergesort').groupby(key_cols).cumcount()
    d.loc[(d['_rk'] < left) & (wsum > 0), out_col] += 1
    return d.drop(columns=['_frac', '_rk'])


def coverage(alloc, stock, due, alloc_col='units'):
    """Firm-due coverage at site-item: covered = min(due, usable stock + allocated). Priority due served first."""
    import numpy as np
    d = due.merge(stock, on=['site_id', 'item_id'], how='left').merge(
        alloc[['site_id', 'item_id', alloc_col]].rename(columns={alloc_col: 'alloc'}), on=['site_id', 'item_id'], how='left').fillna({'usable_stock': 0, 'alloc': 0})
    avail = d.usable_stock + d.alloc
    d['covered'] = np.minimum(d.firm_due, avail)
    d['short'] = d.firm_due - d.covered
    d['prio_covered'] = np.minimum(d.priority_due, avail)
    d['prio_short'] = d.priority_due - d.prio_covered
    return d
