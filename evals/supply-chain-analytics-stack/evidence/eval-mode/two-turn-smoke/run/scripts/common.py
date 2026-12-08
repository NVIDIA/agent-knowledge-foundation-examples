# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders and business rules for the supply-chain decision (as of 2026-10-26, need-by 2026-11-02).

Plain pandas so the scripts run unchanged under `python -m cudf.pandas`. Every output records the backend
that actually ran; on this machine that is a CPU control (no GPU runtime is listed in RUNTIMES.md).
"""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
CSV = DATA / 'csv'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)

AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
RECEIPT_CUTOFF = '2026-11-01'      # receipts count if they arrive by this date (data/SOURCE.md)
FCST_WEEK = '2026-11-02'           # the week the arriving units serve
DISRUPTED_SUPPLIER = 1             # Kestrel Components Ltd (dim_supplier)


def backend(kind='cuDF'):
    """Backend label: report what actually ran, never a GPU library that did not."""
    if kind == 'cuDF' and 'cudf.pandas' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU, pandas API)'
    if kind == 'cuML':
        import sklearn
        return f'scikit-learn {sklearn.__version__} + pandas {pd.__version__}, CPU control for cuML'
    if kind == 'cuGraph':
        import networkx
        return f'networkx {networkx.__version__}, CPU control for cuGraph'
    if kind == 'cuOpt':
        import scipy
        return f'SciPy {scipy.__version__} HiGHS (scipy.optimize.milp), CPU control for cuOpt'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def load(name):
    return pd.read_csv(CSV / f'{name}.csv')


def source_fingerprint():
    """Hash of every CSV and the sqlite DB, plus a row-count parity check csv <-> sqlite."""
    con = sqlite3.connect(DATA / 'warehouse.sqlite')
    parity = {}
    for p in sorted(CSV.glob('*.csv')):
        n_csv = len(pd.read_csv(p))
        n_db = con.execute(f'select count(*) from {p.stem}').fetchone()[0]
        parity[p.stem] = {'csv_rows': n_csv, 'sqlite_rows': n_db, 'match': n_csv == n_db,
                          'sha256_12': hashlib.sha256(p.read_bytes()).hexdigest()[:12]}
    con.close()
    return parity


# ---------------------------------------------------------------- business rules (SOP-114, DOC-00046)

def usable_stock():
    """Usable stock per (site_id, item_id) in EA: status 10 only, CS converted with case_qty, WH alias -> site."""
    inv = load('inv_snapshot')
    item = load('dim_item')
    alias = load('site_alias')
    n0 = len(inv)
    inv = inv.merge(item[['item_cd', 'item_id', 'case_qty']], on='item_cd', how='left', validate='many_to_one')
    inv = inv.merge(alias[['alias_cd', 'site_id']], left_on='loc_cd', right_on='alias_cd', how='left',
                    validate='many_to_one')
    assert len(inv) == n0 and inv.item_id.notna().all() and inv.site_id.notna().all(), 'unmapped stock rows'
    inv['qty_ea'] = inv.qty * inv.case_qty.where(inv.uom_cd == 'CS', 1)
    inv['site_id'] = inv.site_id.astype(int)
    return inv


def stock_by_status(inv=None):
    inv = usable_stock() if inv is None else inv
    t = inv.pivot_table(index=['site_id', 'item_id'], columns='inv_stat_cd', values='qty_ea',
                        aggfunc='sum', fill_value=0)
    t.columns = [f'stat_{c}' for c in t.columns]
    t = t.reset_index()
    for c in ['stat_10', 'stat_20', 'stat_30', 'stat_40']:
        if c not in t:
            t[c] = 0
    t = t.rename(columns={'stat_10': 'usable', 'stat_20': 'qa_hold', 'stat_30': 'quarantine', 'stat_40': 'in_transit'})
    return t


PRIORITY_CONTRACTS = None


def priority_customers():
    """Contract amendments (Commercial Contracts) parsed from docs; effective on/before NEED_BY counts."""
    import re
    rows = []
    for p in sorted((DATA / 'docs').glob('*.md')):
        txt = p.read_text()
        if not txt.startswith('# Amendment: service terms for'):
            continue
        name = txt.splitlines()[0].replace('# Amendment: service terms for', '').strip()
        frm = re.search(r'From: (.*)', txt).group(1).strip()
        dated = re.search(r'Date: (\S+)', txt).group(1)
        eff = re.search(r'Effective (\d{4}-\d{2}-\d{2})', txt).group(1)
        rows.append({'doc': p.stem, 'cust_nm': name, 'from': frm, 'doc_date': dated, 'effective': eff,
                     'active_by_need_by': eff <= NEED_BY and frm == 'Commercial Contracts'})
    df = pd.DataFrame(rows)
    cust = load('dim_customer')
    df = df.merge(cust[['cust_id', 'cust_nm', 'tier_cd']], on='cust_nm', how='left', validate='one_to_one')
    assert df.cust_id.notna().all(), 'contract names a customer missing from dim_customer'
    return df


def order_lines():
    hdr = load('so_hdr')
    line = load('so_line')
    o = line.merge(hdr, on='so_id', how='left', validate='many_to_one')
    assert o.site_id.notna().all()
    pc = priority_customers()
    active = set(pc.loc[pc.active_by_need_by, 'cust_id'].astype(int))
    o['contract_priority'] = o.cust_id.isin(active)
    o['firm'] = (o.status_cd == 'R') & (o.ord_type_cd == 'STD')
    o['due_by_need_by'] = o.req_dt <= NEED_BY
    o['firm_due'] = o.firm & o.due_by_need_by
    return o


def firm_due(o=None, priority_ids=None):
    """Firm due units per (site_id, item_id), split priority / other. priority_ids overrides contract set."""
    o = order_lines() if o is None else o
    f = o[o.firm_due].copy()
    if priority_ids is not None:
        f['contract_priority'] = f.cust_id.isin(priority_ids)
    f['prio_units'] = f.qty_ord.where(f.contract_priority, 0)
    f['other_units'] = f.qty_ord.where(~f.contract_priority, 0)
    g = f.groupby(['site_id', 'item_id'], as_index=False)[['prio_units', 'other_units']].sum()
    g['firm_due'] = g.prio_units + g.other_units
    return g


# ---------------------------------------------------------------- supply (ASN + formal supplier notices)

KCL_118 = {  # DOC-00022, Kestrel formal notice 2026-10-24, "binding for planning"
    4002: 403, 4008: 416, 4010: 184, 4016: 286, 4018: 297, 4023: 411, 4025: 214, 4028: 260, 4029: 375, 4033: 195,
    4034: 199, 4037: 406, 4038: 190, 4043: 195, 4045: 220, 4049: 319, 4051: 433, 4054: 525, 4056: 254, 4061: 335}
KCL_118_R1 = {  # DOC-00048, correction 2026-10-25 (HUB-SE-02 only); "All other revisions stand."
    4034: 266, 4037: 541, 4038: 253, 4043: 260, 4045: 294, 4049: 425, 4051: 578, 4054: 700, 4056: 338, 4061: 447}


def parse_notice(path):
    """Re-read the notices from the documents so the hard-coded maps above are verified, not trusted."""
    import re
    txt = (DATA / 'docs' / path).read_text()
    return {int(a): int(b) for a, b in re.findall(r'ASN (\d+)[^:]*:\s*(?:\d+ -> )?(\d+) units', txt)}


def arriving_supply(scenario='base'):
    """ASN lines with planning quantity under a named supply scenario.

    base   : ASN qty, overridden by KCL-2026-118 then KCL-2026-118-R1 (latest formal notice governs)
    worse_r1_fails : SE-hub partial recovery (R1) does not materialise -> KCL-2026-118 quantities everywhere
    worse_further_cut : worse_r1_fails plus a hypothetical extra 25% cut on every Kestrel line (stress, unsourced)
    original : ASN quantities as recorded (pre-cut; what the REL plan assumed)
    """
    asn = load('asn')
    assert parse_notice('DOC-00022.md') == KCL_118 and parse_notice('DOC-00048.md') == KCL_118_R1
    asn['qty_asn'] = asn.qty_ship
    q = asn.qty_ship.copy()
    src = pd.Series('asn table (unrevised)', index=asn.index)
    if scenario != 'original':
        m = asn.asn_id.map(KCL_118)
        q = m.fillna(q)
        src = src.where(m.isna(), 'DOC-00022 KCL-2026-118')
        if scenario == 'base':
            m = asn.asn_id.map(KCL_118_R1)
            q = m.fillna(q)
            src = src.where(m.isna(), 'DOC-00048 KCL-2026-118-R1')
        if scenario == 'worse_further_cut':
            k = asn.sup_id == DISRUPTED_SUPPLIER
            q = q.where(~k, (q * 0.75).round())
            src = src.where(~k, src + ' x0.75 (hypothetical stress)')
    asn['qty_plan'] = q.astype(int)
    asn['qty_source'] = src
    asn['arrives_by_cutoff'] = asn.eta_dt <= RECEIPT_CUTOFF
    return asn


def arriving_by_hub_item(scenario='base'):
    a = arriving_supply(scenario)
    a = a[a.arrives_by_cutoff]
    return a.groupby(['hub_id', 'item_id'], as_index=False).qty_plan.sum().rename(columns={'qty_plan': 'arriving'})


def current_plan():
    """Current plan = highest version with status REL (SOP-114)."""
    p = load('alloc_plan')
    rel = p[p.status_cd == 'REL'].sort_values('version')
    cur = rel.iloc[-1]
    lines = load('alloc_line')
    return cur, lines[lines.plan_id == cur.plan_id].copy()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


def write_csv(df, name, kind='cuDF'):
    df = df.copy()
    df['backend'] = backend(kind)
    df.to_csv(OUT / name, index=False)
    return OUT / name


def largest_remainder(weights, total):
    """Integer split of `total` proportional to `weights` (deterministic, preserves the sum)."""
    import numpy as np
    w = np.asarray(weights, dtype=float)
    if total <= 0 or w.sum() <= 0:
        return np.zeros(len(w), dtype=int)
    raw = w / w.sum() * total
    base = np.floor(raw).astype(int)
    rem = int(total - base.sum())
    order = np.lexsort((np.arange(len(w)), -(raw - base)))
    base[order[:rem]] += 1
    return base


def current_rule_alloc(arr_hub_item):
    """Current rule applied to a supply scenario: keep the REL plan's site shares within each hub-item and scale
    them to the units that actually arrive. Hub-items the REL plan never allocated stay unallocated at the hub."""
    _, lines = current_plan()
    site = load('dim_site')
    lines = lines.merge(site[['site_id', 'hub_id']], on='site_id')
    rows, held = [], []
    for (h, i), g in arr_hub_item.groupby(['hub_id', 'item_id']):
        A = int(g.arriving.sum())
        pl = lines[(lines.hub_id == h) & (lines.item_id == i)].sort_values('site_id')
        if pl.empty:
            held.append({'hub_id': h, 'item_id': i, 'units_unallocated': A})
            continue
        u = largest_remainder(pl.qty_alloc.values, A)
        rows += [{'site_id': s, 'item_id': i, 'units': int(x)} for s, x in zip(pl.site_id, u)]
    return pd.DataFrame(rows), pd.DataFrame(held, columns=['hub_id', 'item_id', 'units_unallocated'])


def coverage_table(alloc, prio_ids=None):
    """Projected firm-due coverage per (site, item): usable stock + allocated units, priority lines served first."""
    st = stock_by_status()[['site_id', 'item_id', 'usable']]
    fd = firm_due(priority_ids=prio_ids)
    t = fd.merge(st, on=['site_id', 'item_id'], how='left').fillna({'usable': 0})
    t = t.merge(alloc[['site_id', 'item_id', 'units']], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
    avail = t.usable + t.units
    t['prio_covered'] = avail.clip(upper=t.prio_units)
    t['other_covered'] = (avail - t.prio_covered).clip(lower=0).clip(upper=t.other_units)
    t['firm_covered'] = t.prio_covered + t.other_covered
    t['firm_short'] = t.firm_due - t.firm_covered
    t['prio_short'] = t.prio_units - t.prio_covered
    return t
