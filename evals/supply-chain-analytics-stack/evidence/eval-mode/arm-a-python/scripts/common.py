# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders and definitions (SOP-114, DOC-00708) for the supply-chain decision analysis.

CPU control: pandas / numpy / networkx / scikit-learn / SciPy-HiGHS stand in for
cuDF / cuGraph / cuML / cuOpt. No GPU library runs in this environment.
Code uses only DataFrame operations available in both pandas and cuDF so that
`import cudf as pd` is the intended GPU swap (not executed here).
"""
import json, os, re, sqlite3, time, hashlib
import numpy as np
import pandas as pd
import scipy, sklearn, networkx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

AS_OF = "2026-10-26"
NEED_BY = "2026-11-02"
ARRIVE_BY = "2026-11-01"

BACKEND = {
    "pandas": f"pandas {pd.__version__}, CPU control for cuDF",
    "networkx": f"networkx {networkx.__version__}, CPU control for cuGraph",
    "sklearn": f"scikit-learn {sklearn.__version__} / numpy {np.__version__}, CPU control for cuML",
    "highs": f"SciPy {scipy.__version__} milp (HiGHS), CPU control for cuOpt",
}

DB = os.path.join(DATA, "warehouse.sqlite")


def db_sha():
    h = hashlib.sha256()
    with open(DB, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def q(sql):
    with sqlite3.connect(DB) as c:
        return pd.read_sql(sql, c)


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def s(self):
        return round(time.perf_counter() - self.t0, 3)


def write_csv(df, name, backend, timer, extra=None):
    """Write a CSV with backend/seconds columns plus a sidecar meta JSON."""
    path = os.path.join(OUT, name)
    df = df.copy()
    secs = timer.s()
    df["backend"] = backend
    df["seconds"] = secs
    df.to_csv(path, index=False)
    meta = {"file": f"outputs/{name}", "rows": int(len(df)), "backend": backend,
            "seconds": secs, "cpu_control": True}
    if extra:
        meta.update(extra)
    with open(path.replace(".csv", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    return path


def write_json(obj, name, backend, timer):
    obj = dict(obj)
    obj["backend"] = backend
    obj["seconds"] = timer.s()
    obj["cpu_control"] = True
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=str)


# ---------------------------------------------------------------- dimensions
def dims():
    site = q("select site_id, site_cd, site_nm, region_cd, hub_id from dim_site")
    hub = q("select hub_id, hub_cd, hub_nm from dim_hub")
    item = q("select item_id, item_cd, item_desc, family_cd, case_qty from dim_item")
    cust = q("select cust_id, cust_nm, tier_cd from dim_customer")
    return site, hub, item, cust


# ---------------------------------------------------------------- stock
def usable_stock():
    """SOP-114: usable = status 10 only; CS converted to EA by item case_qty; WH loc -> site via site_alias."""
    inv = q("select * from inv_snapshot")
    alias = q("select alias_cd, site_id from site_alias")
    item = q("select item_id, item_cd, case_qty from dim_item")
    assert inv.snap_dt.eq(AS_OF).all()
    m = inv.merge(alias, left_on="loc_cd", right_on="alias_cd", how="left", validate="m:1")
    assert m.site_id.notna().all(), "unmapped warehouse location"
    m = m.merge(item, on="item_cd", how="left", validate="m:1")
    assert m.item_id.notna().all()
    m["qty_ea"] = np.where(m.uom_cd == "CS", m.qty * m.case_qty, m.qty)
    all_stat = m.pivot_table(index=["site_id", "item_id"], columns="inv_stat_cd", values="qty_ea",
                             aggfunc="sum", fill_value=0).reset_index()
    all_stat.columns = ["site_id", "item_id"] + [f"stat_{c}_ea" for c in all_stat.columns[2:]]
    all_stat["usable_ea"] = all_stat.get("stat_10_ea", 0)
    return all_stat


# ---------------------------------------------------------------- demand
def firm_lines():
    """SOP-114: firm = header status R and type STD, req_dt <= need-by."""
    return q(f"""select h.so_id, l.line_no, h.cust_id, h.site_id, l.item_id, l.qty_ord, l.req_dt
                 from so_hdr h join so_line l using(so_id)
                 where h.status_cd='R' and h.ord_type_cd='STD' and l.req_dt<='{NEED_BY}'""")


PRIORITY_DOCS = {}


def priority_one_customers():
    """Priority-one on NEED_BY = master-data tier P1 (no document revokes it) UNION contract
    amendments whose effective date <= NEED_BY (Commercial Contracts amendments outrank
    the stale dim_customer.tier_cd)."""
    cust = q("select cust_id, cust_nm, tier_cd from dim_customer")
    rows = []
    for fn in sorted(os.listdir(os.path.join(DATA, "docs"))):
        txt = open(os.path.join(DATA, "docs", fn)).read()
        if not txt.startswith("# Amendment: service terms"):
            continue
        m = re.search(r"Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one account", txt)
        if m:
            rows.append({"doc": fn.replace(".md", ""), "effective": m.group(1), "cust_nm": m.group(2),
                         "in_force_on_need_by": m.group(1) <= NEED_BY})
    amend = pd.DataFrame(rows).merge(cust, on="cust_nm", how="left", validate="1:1")
    p1 = set(cust.loc[cust.tier_cd == "P1", "cust_id"]) | set(amend.loc[amend.in_force_on_need_by, "cust_id"])
    return p1, amend


# ---------------------------------------------------------------- supply
def parse_notices():
    d = os.path.join(DATA, "docs")
    t = open(os.path.join(d, "DOC-00847.md")).read()
    base = pd.DataFrame(re.findall(r"- ASN (\d+) \((HUB-\w+-\d+), item (IT-\w+-\d+)\): (\d+) -> (\d+) units", t),
                        columns=["asn_id", "hub_cd", "item_cd", "old_qty", "kcl118_qty"]).astype(
        {"asn_id": int, "old_qty": int, "kcl118_qty": int})
    t2 = open(os.path.join(d, "DOC-00505.md")).read()
    r1 = pd.DataFrame(re.findall(r"- ASN (\d+): (\d+) units", t2), columns=["asn_id", "r1_qty"]).astype(int)
    return base, r1


def arrivals(scenario="base"):
    """ASN lines with planning quantity. Authority: formal Kestrel notice KCL-2026-118 (DOC-00847, 2026-10-24),
    superseded for HUB-NW-05 by correction KCL-2026-118-R1 (DOC-00505, 2026-10-25). ASN table is not updated
    for revisions (SOP-114). Kestrel ASNs to hubs 6-8 are not in either notice -> ASN qty stands in base.
    scenario: base | kestrel_all_hubs_cut (hubs 6-8 Kestrel ASNs also cut to 60%) |
              kestrel_all_hubs_cut_plus_slip (also every ASN with ETA 2026-11-01 slips past the window)."""
    asn = q("""select a.asn_id, a.sup_id, s.sup_nm, a.hub_id, h.hub_cd, a.item_id, i.item_cd, i.family_cd,
                      a.qty_ship, a.eta_dt, a.status_cd
               from asn a join dim_hub h using(hub_id) join dim_item i using(item_id) join dim_supplier s using(sup_id)""")
    base, r1 = parse_notices()
    m = asn.merge(base[["asn_id", "old_qty", "kcl118_qty", "hub_cd", "item_cd"]], on="asn_id", how="left",
                  suffixes=("", "_notice"), validate="1:1")
    ok = m.kcl118_qty.notna()
    assert (m.loc[ok, "old_qty"] == m.loc[ok, "qty_ship"]).all()
    assert (m.loc[ok, "hub_cd_notice"] == m.loc[ok, "hub_cd"]).all()
    assert (m.loc[ok, "item_cd_notice"] == m.loc[ok, "item_cd"]).all()
    m = m.merge(r1, on="asn_id", how="left", validate="1:1")
    m["plan_qty"] = m.qty_ship.astype(float)
    m["qty_source"] = "asn_table"
    m.loc[ok, "plan_qty"] = m.loc[ok, "kcl118_qty"]
    m.loc[ok, "qty_source"] = "DOC-00847 KCL-2026-118"
    r = m.r1_qty.notna()
    m.loc[r, "plan_qty"] = m.loc[r, "r1_qty"]
    m.loc[r, "qty_source"] = "DOC-00505 KCL-2026-118-R1"
    unnoticed = (m.sup_id == 1) & ~ok
    m["kestrel_unnoticed"] = unnoticed
    if scenario in ("kestrel_all_hubs_cut", "kestrel_all_hubs_cut_plus_slip"):
        m.loc[unnoticed, "plan_qty"] = np.round(m.loc[unnoticed, "qty_ship"] * 0.6)
        m.loc[unnoticed, "qty_source"] = "SCENARIO: 60% of ASN (ratio of KCL-2026-118)"
    m["in_window"] = m.eta_dt <= ARRIVE_BY
    if scenario == "kestrel_all_hubs_cut_plus_slip":
        m.loc[m.eta_dt == ARRIVE_BY, "in_window"] = False
    m["plan_qty"] = m.plan_qty.astype(int)
    return m


# ---------------------------------------------------------------- expedite quotes
def quotes():
    rows = []
    d = os.path.join(DATA, "docs")
    for fn in sorted(os.listdir(d)):
        t = open(os.path.join(d, fn)).read()
        if not t.startswith("# Expedite quotation"):
            continue
        frm = re.search(r"From: (.+?) Sales", t).group(1)
        dt = re.search(r"Date: (\S+)", t).group(1)
        m = re.search(r"expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})", t)
        rows.append({"doc": fn.replace(".md", ""), "title": t.splitlines()[0][2:], "supplier": frm, "date": dt,
                     "units": int(m.group(1)), "family_cd": m.group(2).upper(), "usd_per_unit": int(m.group(3)),
                     "valid_until": m.group(4), "valid_on_need_by": m.group(4) >= NEED_BY})
    return pd.DataFrame(rows)


def carried():
    """Site-items carried (have 52-wk sales history); the current plan only allocates to these."""
    return q("select distinct site_id, item_id from sales_hist_wk")
