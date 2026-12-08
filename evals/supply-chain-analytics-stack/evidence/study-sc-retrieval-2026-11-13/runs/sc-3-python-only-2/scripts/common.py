# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders for the supply-chain decision. Plain pandas so the same code runs under `python -m cudf.pandas`."""
import json, re, sqlite3, sys
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DATA = RUN / 'data'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
DB = DATA / 'warehouse.sqlite'
AS_OF = '2026-10-26'
NEED_BY = '2026-11-02'
ARRIVE_BY = '2026-11-01'
DISRUPTED_SUP = 1  # Kestrel Components Ltd (dim_supplier)


def backend():
    if 'cudf' in sys.modules or 'cudf.pandas' in sys.modules:
        import cudf
        return f'cudf.pandas {cudf.__version__} (GPU)'
    return f'pandas {pd.__version__}, CPU control for cuDF'


def con():
    return sqlite3.connect(f'file:{DB}?mode=ro', uri=True)


def sql(q, c=None):
    c = c or con()
    return pd.read_sql(q, c)


def write_json(name, obj):
    obj = {'backend': backend(), **obj}
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def write_csv(name, df, note=None):
    df = df.copy()
    df['backend'] = backend()
    df.to_csv(OUT / name, index=False)


def doc(docid):
    return (DATA / 'docs' / f'{docid}.md').read_text()


def supplier_revisions():
    """Formal notice KCL-2026-118 (DOC-02102) then correction R1 (DOC-02619, later, same authority, overrides)."""
    n = pd.DataFrame(re.findall(r'ASN (\d+) \((\S+), item (\S+)\): (\d+) -> (\d+) units', doc('DOC-02102')),
                     columns=['asn_id', 'hub_cd', 'item_cd', 'qty_asn_doc', 'qty_notice']).astype(
        {'asn_id': int, 'qty_asn_doc': int, 'qty_notice': int})
    r = pd.DataFrame(re.findall(r'ASN (\d+): (\d+) units', doc('DOC-02619')), columns=['asn_id', 'qty_corr']).astype(int)
    m = n.merge(r, on='asn_id', how='outer')
    m['qty_revised'] = m.qty_corr.fillna(m.qty_notice)
    m['revision_src'] = m.qty_corr.notna().map({True: 'DOC-02619 (KCL-2026-118-R1, 2026-10-25)',
                                                False: 'DOC-02102 (KCL-2026-118, 2026-10-24)'})
    return m


PRIORITY_AMENDMENTS = {  # DOC id -> (customer name, effective date, wording)
    'DOC-02910': 'Lumen Energy 4430', 'DOC-05638': 'Cobalt Energy 5442',
    'DOC-05792': 'Cobalt Retail 2005', 'DOC-06113': 'Iris Health 5652'}


def amendments():
    rows = []
    for d, name in PRIORITY_AMENDMENTS.items():
        t = doc(d)
        eff = re.search(r'Effective (\d{4}-\d\d-\d\d)', t).group(1)
        rows.append({'doc_id': d, 'cust_nm': name, 'effective': eff,
                     'doc_date': re.search(r'Date: (\S+)', t).group(1),
                     'in_force_by_need_by': eff <= NEED_BY})
    return pd.DataFrame(rows)


def load_core():
    """Returns dict of cleaned frames per SOP-114 (DOC-00762)."""
    c = con()
    site = sql('select s.*, h.hub_cd from dim_site s join dim_hub h using(hub_id)', c)
    item = sql('select * from dim_item', c)
    # usable stock: status 10, CS -> EA via case_qty, WH alias -> site
    inv = sql("""select a.site_id, d.item_id, i.inv_stat_cd, i.uom_cd, i.qty, d.case_qty
                 from inv_snapshot i join site_alias a on a.alias_cd=i.loc_cd join dim_item d on d.item_cd=i.item_cd""", c)
    inv['qty_ea'] = inv.qty * inv.case_qty.where(inv.uom_cd == 'CS', 1)
    stock = inv[inv.inv_stat_cd.astype(str) == '10'].groupby(['site_id', 'item_id'], as_index=False).qty_ea.sum() \
        .rename(columns={'qty_ea': 'usable_ea'})
    # firm due orders
    cust = sql('select * from dim_customer', c)
    am = amendments()
    p1_extra = set(am[am.in_force_by_need_by].cust_nm)
    cust['priority'] = (cust.tier_cd == 'P1') | cust.cust_nm.isin(p1_extra)
    cust['priority_src'] = 'none'
    cust.loc[cust.tier_cd == 'P1', 'priority_src'] = 'dim_customer.tier_cd=P1'
    cust.loc[cust.cust_nm.isin(p1_extra), 'priority_src'] = 'contract amendment'
    so = sql("""select h.so_id, h.cust_id, h.site_id, h.status_cd, h.ord_type_cd, l.line_no, l.item_id, l.qty_ord, l.req_dt
                from so_hdr h join so_line l using(so_id)""", c)
    so = so.merge(cust[['cust_id', 'priority', 'priority_src', 'tier_cd']], on='cust_id', how='left')
    firm = so[(so.status_cd == 'R') & (so.ord_type_cd == 'STD') & (so.req_dt <= NEED_BY)].copy()
    # supply
    asn = sql('select a.*, h.hub_cd, i.item_cd, i.family_cd from asn a join dim_hub h using(hub_id) join dim_item i using(item_id)', c)
    rev = supplier_revisions()
    asn = asn.merge(rev[['asn_id', 'qty_notice', 'qty_corr', 'qty_revised', 'revision_src']], on='asn_id', how='left')
    asn['qty_expected'] = asn.qty_revised.fillna(asn.qty_ship).astype(int)
    asn['arrives_by'] = asn.eta_dt <= ARRIVE_BY
    plans = sql('select * from alloc_plan', c)
    rel = plans[plans.status_cd == 'REL'].sort_values('version').iloc[-1]
    alloc = sql(f'select site_id, item_id, qty_alloc from alloc_line where plan_id={int(rel.plan_id)}', c)
    return dict(site=site, item=item, inv=inv, stock=stock, cust=cust, so=so, firm=firm, asn=asn, rev=rev,
                plans=plans, rel=rel, alloc=alloc, amend=am, sourcing=sql('select * from sourcing', c),
                supplier=sql('select * from dim_supplier', c))


def largest_remainder(df, group_cols, weight_col, total_col):
    """Integer apportionment of total (per group) proportional to weight; deterministic tie-break by row order."""
    df = df.copy()
    w = df[weight_col].astype(float)
    ws = w.groupby([df[c] for c in group_cols]).transform('sum')
    tot = df[total_col].astype(float)
    raw = (w / ws.where(ws > 0)).fillna(0) * tot
    base = raw.astype(int)
    df['_rem'] = raw - base
    df['_base'] = base
    left = (tot - base.groupby([df[c] for c in group_cols]).transform('sum')).round().astype(int)
    df['_left'] = left
    df['_rank'] = df.sort_values('_rem', ascending=False, kind='stable').groupby(group_cols).cumcount()
    df['_rank'] = df['_rank'].reindex(df.index)
    return (df._base + (df._rank < df._left).astype(int)).astype(int)


def site_item_needs(d, fcst=None):
    """Firm due demand split into priority / other, joined to usable stock at site-item grain."""
    f = d['firm']
    g = f.assign(p=f.qty_ord.where(f.priority, 0), o=f.qty_ord.where(~f.priority, 0)) \
        .groupby(['site_id', 'item_id'], as_index=False)[['p', 'o']].sum() \
        .rename(columns={'p': 'firm_priority', 'o': 'firm_other'})
    n = g.merge(d['stock'], on=['site_id', 'item_id'], how='outer').fillna(0)
    if fcst is not None:
        n = n.merge(fcst, on=['site_id', 'item_id'], how='outer').fillna(0)
    return n


def coverage(n, alloc_col):
    """Stock is applied to priority firm orders first, then other firm orders."""
    avail = n.usable_ea + n[alloc_col]
    cp = avail.clip(upper=n.firm_priority)
    co = (avail - cp).clip(lower=0, upper=n.firm_other)
    return cp, co
