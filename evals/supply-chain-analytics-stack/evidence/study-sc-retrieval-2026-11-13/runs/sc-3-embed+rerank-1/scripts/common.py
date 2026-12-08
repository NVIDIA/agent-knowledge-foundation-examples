# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. CPU control: pandas/sqlite stand in for cuDF; written to run unchanged under cudf.pandas."""
import json, os, sqlite3, time, urllib.request, urllib.error
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parent.parent
DATA = RUN / 'data'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'


def backend():
    import sys
    if 'cudf' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def q(sql, params=()):
    with sqlite3.connect(DATA / 'warehouse.sqlite') as c:
        return pd.read_sql_query(sql, c, params=params)


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


MODELS = json.loads((RUN / 'models.json').read_text())


def nv_post(path, body, retries=4):
    ep = os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/')
    key = os.environ['NVIDIA_INFERENCE_API_KEY']
    for i in range(retries):
        req = urllib.request.Request(ep + path, data=json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        try:
            return json.load(urllib.request.urlopen(req, timeout=180))
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code < 500 and e.code != 429:
                raise RuntimeError(f'{path} HTTP {e.code}: {msg}')
        except Exception:
            pass
        time.sleep(2 ** i)
    raise RuntimeError(f'{path} failed after retries')


def largest_remainder(df, group_cols, weight_col, total_col, out_col):
    """Split integer total per group in proportion to weight (equal if weight all 0); largest-remainder rounding.
    Ties broken by site_id for determinism."""
    df = df.copy()
    w = df[weight_col].astype(float)
    gsum = w.groupby([df[c] for c in group_cols]).transform('sum')
    gn = w.groupby([df[c] for c in group_cols]).transform('size')
    share = (w / gsum).where(gsum > 0, 1.0 / gn)
    raw = share * df[total_col]
    base = raw.apply(int) if len(raw) else raw
    base = raw.astype('int64') if len(raw) else raw
    df['_rem'] = raw - base
    df['_left'] = (df[total_col] - base.groupby([df[c] for c in group_cols]).transform('sum')).astype('int64')
    df = df.sort_values(group_cols + ['_rem', 'site_id'], ascending=[True] * len(group_cols) + [False, True])
    df['_rank'] = df.groupby(group_cols).cumcount()
    df[out_col] = base.loc[df.index] + (df['_rank'] < df['_left']).astype('int64')
    return df.drop(columns=['_rem', '_left', '_rank']).sort_index()


def coverage(df, avail_col, need_col='firm_due'):
    covered = df[[need_col, avail_col]].min(axis=1).clip(lower=0)
    return covered
