# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders. pandas is the CPU control for cuDF; code avoids pandas-only APIs so it runs under cudf.pandas."""
import json, re, sqlite3
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
DB = DATA / 'warehouse.sqlite'
DOCS = DATA / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'
BACKEND = f'pandas {pd.__version__}, CPU control for cuDF (no GPU runtime available; cuDF did not run)'


def sql(q):
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query(q, con)


def write_json(name, obj):
    obj = {'backend': BACKEND, **obj}
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def write_csv(name, df, backend=BACKEND):
    df = df.copy()
    df['backend'] = backend
    df.to_csv(OUT / name, index=False)


def doc_header(path):
    lines = path.read_text().splitlines()
    title = lines[0].lstrip('# ').strip()
    frm = next((l[6:].strip() for l in lines if l.startswith('From:')), None)
    dt = next((l[6:].strip() for l in lines if l.startswith('Date:')), None)
    return title, frm, dt, lines


def firm_lines():
    """Firm due order lines (SOP-114: status R, type STD, req_dt <= need-by) with priority flag (DB tier P1 + in-force amendments)."""
    import pandas as pd
    so = sql(f'''select h.so_id, l.line_no, h.cust_id, c.cust_nm, c.tier_cd, h.site_id, l.item_id, l.qty_ord, l.req_dt
                 from so_hdr h join so_line l using(so_id) join dim_customer c using(cust_id)
                 where h.status_cd='R' and h.ord_type_cd='STD' and l.req_dt <= '{NEED_BY}' ''')
    am = pd.read_csv(OUT / 'q1_contract_amendments.csv')
    p1 = set(so.loc[so.tier_cd == 'P1', 'cust_id']) | set(am.loc[am.in_force_for_need_by, 'cust_id'])
    so['priority'] = so.cust_id.isin(p1)
    return so


def fill_lines(lines, avail):
    """Allocate available units (site,item -> units) to order lines: priority first, then earliest req_dt, then so_id."""
    import numpy as np
    df = lines.merge(avail.rename('avail').reset_index(), on=['site_id', 'item_id'], how='left')
    df['avail'] = df['avail'].fillna(0)
    df = df.sort_values(['site_id', 'item_id', 'priority', 'req_dt', 'so_id', 'line_no'], ascending=[True, True, False, True, True, True])
    df['cum_before'] = df.groupby(['site_id', 'item_id'])['qty_ord'].cumsum() - df['qty_ord']
    df['filled'] = np.clip(df['avail'] - df['cum_before'], 0, df['qty_ord'])
    df['full'] = df['filled'] >= df['qty_ord']
    return df


def coverage_summary(fl):
    out = {}
    for name, d in [('all_firm', fl), ('priority', fl[fl.priority]), ('non_priority', fl[~fl.priority])]:
        out[name] = {'lines': int(len(d)), 'units_due': int(d.qty_ord.sum()), 'units_filled': int(d.filled.sum()),
                     'unit_fill_pct': round(100 * d.filled.sum() / max(1, d.qty_ord.sum()), 2),
                     'lines_full': int(d.full.sum()), 'line_fill_pct': round(100 * d.full.mean(), 2) if len(d) else None,
                     'units_short': int((d.qty_ord - d.filled).sum())}
    return out


TIERS = [('t1_p1_firm', 1000.0), ('t2_other_firm', 100.0), ('t3_forecast_net', 10.0), ('t4_p80_buffer', 1.0), ('t5_overflow', 0.1)]


def build_needs(cand):
    """cand: site_id,item_id,hub_id,usable_ea,firm_p1,firm_other,forecast,forecast_p80 -> tier needs (units)."""
    import numpy as np
    c = cand.copy()
    s = c.usable_ea.astype(float)
    c['t1_p1_firm'] = (c.firm_p1 - s).clip(lower=0)
    s = (s - c.firm_p1).clip(lower=0)
    c['t2_other_firm'] = (c.firm_other - s).clip(lower=0)
    s = (s - c.firm_other).clip(lower=0)
    c['stock_after_firm'] = s
    c['t3_forecast_net'] = (c.forecast - s).clip(lower=0)
    c['t4_p80_buffer'] = (c.forecast_p80 - s).clip(lower=0) - c.t3_forecast_net
    c['t5_overflow'] = np.where(c.forecast > 0, 1e9, 0.0)  # weight = forecast share, unbounded
    return c


def _prorata_int(need, grp, avail):
    """Integer pro-rata of avail (per group) over need; returns allocation <= need, sum <= avail."""
    import numpy as np
    import pandas as pd
    df = pd.DataFrame({'need': need, 'grp': grp})
    tot = df.groupby('grp').need.transform('sum')
    av = pd.Series(avail).reindex(df.grp).to_numpy()
    ratio = np.where(tot > 0, np.minimum(1.0, av / np.where(tot > 0, tot, 1)), 0)
    raw = df.need.to_numpy() * ratio
    base = np.floor(raw + 1e-9)
    df['base'] = base; df['rem'] = raw - base
    gt = pd.Series(raw).groupby(df.grp.to_numpy()).sum().round().astype(int)
    used = df.groupby('grp').base.sum()
    extra = (gt.reindex(used.index) - used).clip(lower=0)
    df['extra'] = extra.reindex(df.grp).to_numpy()
    df['ord'] = range(len(df))
    df = df.sort_values(['grp', 'rem', 'ord'], ascending=[True, False, True])
    df['rk'] = df.groupby('grp').cumcount()
    df['alloc'] = df.base + ((df.rk < df.extra) & (df.rem > 0)).astype(float)
    return df.sort_values('ord').alloc.to_numpy()


def waterfall_allocate(cand, supply):
    """Tiered allocation per hub-item. supply: Series indexed by (hub_id,item_id) of arriving units.
    Within a tier: pro rata to tier need (equal fill rate). Overflow tier: pro rata to forecast."""
    import numpy as np
    import pandas as pd
    c = build_needs(cand).reset_index(drop=True)
    c['grp'] = c.hub_id.astype(np.int64) * 100000 + c.item_id.astype(np.int64)
    sup = supply.copy(); sup.index = sup.index.get_level_values(0).astype(np.int64) * 100000 + sup.index.get_level_values(1).astype(np.int64)
    rem = sup.astype(float)
    c['units'] = 0.0
    for t, _ in TIERS:
        need = c[t].to_numpy() if t != 't5_overflow' else c.forecast.to_numpy()
        avail = rem.reindex(c.grp.unique()).fillna(0)
        if t == 't5_overflow':
            # distribute all remaining supply in proportion to forecast (no cap)
            w = need
            tot = pd.Series(w).groupby(c.grp).transform('sum').to_numpy()
            av = avail.reindex(c.grp).to_numpy()
            scaled_need = np.where(tot > 0, w / np.where(tot > 0, tot, 1) * av, 0)
            a = _prorata_int(scaled_need, c.grp.to_numpy(), avail)
        else:
            a = _prorata_int(need, c.grp.to_numpy(), avail)
        c['a_' + t] = a
        c['units'] += a
        used = pd.Series(a).groupby(c.grp.to_numpy()).sum()
        rem = rem.sub(used, fill_value=0)
    held = rem[rem > 0]
    return c, held
