# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers. pandas/numpy code written to run unchanged under `python -m cudf.pandas` (GPU)."""
import json
import os
import re
import sqlite3
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
DB = DATA / 'warehouse.sqlite'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
ARRIVE_BY = '2026-11-01'
DISRUPTED_SUP = 1  # Kestrel Components Ltd


def backend(kind='cuDF'):
    """Report what actually ran. cudf.pandas sets a module attribute when active."""
    import sys
    if 'cudf.pandas' in sys.modules or 'cudf' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    labels = {'cuDF': f'pandas {pd.__version__}, CPU control for cuDF',
              'cuML': None, 'cuOpt': None, 'cuGraph': None}
    return labels.get(kind) or f'pandas {pd.__version__}, CPU control for cuDF'


def sql(query, params=()):
    con = sqlite3.connect(DB)
    try:
        return pd.read_sql_query(query, con, params=params)
    finally:
        con.close()


def write_json(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def read_doc(doc_id):
    return (DATA / 'docs' / f'{doc_id}.md').read_text()


def parse_header(text):
    title = text.splitlines()[0].lstrip('# ').strip()
    frm = re.search(r'^From: (.*)$', text, re.M)
    dt = re.search(r'^Date: (.*)$', text, re.M)
    return title, frm.group(1).strip() if frm else None, dt.group(1).strip() if dt else None


def largest_remainder(weights, total):
    """Split integer `total` in proportion to non-negative `weights` (numpy array); deterministic ties."""
    import numpy as np
    w = np.asarray(weights, dtype='float64')
    if total <= 0 or w.sum() <= 0:
        return np.zeros(len(w), dtype='int64')
    raw = w / w.sum() * total
    base = np.floor(raw).astype('int64')
    rem = int(total - base.sum())
    if rem > 0:
        order = np.lexsort((np.arange(len(w)), -(raw - base)))
        base[order[:rem]] += 1
    return base


def prorata_scale(plan, supply, key=('hub_id', 'item_id'), qcol='qty_alloc', scol='supply'):
    """Current rule: keep the released plan's site shares; scale each hub-item down (never up) to arriving supply.
    Vectorised largest-remainder rounding within each hub-item."""
    import numpy as np
    key = list(key)
    p = plan.merge(supply[key + [scol]], on=key, how='left').fillna({scol: 0})
    tot = p.groupby(key)[qcol].transform('sum')
    s = np.minimum(p[scol], tot)
    raw = np.where(tot > 0, p[qcol] * s / tot.where(tot > 0, 1), 0.0)
    p['units'] = np.floor(raw + 1e-9).astype('int64')
    p['_frac'] = raw - p['units']
    p['_short'] = (s - p.groupby(key)['units'].transform('sum')).astype('int64')
    p = p.sort_values(key + ['_frac', 'site_id'], ascending=[True] * len(key) + [False, True])
    p['_rank'] = p.groupby(key).cumcount()
    p['units'] += (p['_rank'] < p['_short']).astype('int64')
    return p.drop(columns=['_frac', '_rank', '_short']).sort_values(key + ['site_id']).reset_index(drop=True)


def coverage(alloc, firm, stock, ucol='units'):
    """Firm due coverage per site-item: covered = min(firm, usable stock + allocated arrivals)."""
    import numpy as np
    d = firm.merge(stock, on=['site_id', 'item_id'], how='left').merge(
        alloc[['site_id', 'item_id', ucol]], on=['site_id', 'item_id'], how='left').fillna(0)
    d['avail'] = d.usable_units + d[ucol]
    d['covered'] = np.minimum(d.firm_units, d.avail)
    d['short'] = d.firm_units - d.covered
    # priority orders are served first from what is at the site
    d['prio_covered'] = np.minimum(d.prio_units, d.avail)
    d['prio_short'] = d.prio_units - d.prio_covered
    return d
