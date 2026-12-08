# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation policies shared by Q2-Q6.

current_rule: replicates the released plan (alloc_plan v3, REL): each hub's in-window ASN quantity of an
item is split equally across the hub's sites that carry the item, remainder units to the lowest site_ids.
Verified against alloc_line in q2_current_plan.py.
"""
from common import *


def site_item_frame():
    """Full keyed (site,item) frame with stock, firm due (total & priority-one), hub."""
    site, hub, item, cust = dims()
    st = usable_stock()[["site_id", "item_id", "usable_ea"]]
    p1, _ = priority_one_customers()
    fl = firm_lines()
    fl["p1"] = fl.cust_id.isin(p1)
    fd = fl.groupby(["site_id", "item_id"]).qty_ord.sum().rename("firm_due").reset_index()
    fp = fl[fl.p1].groupby(["site_id", "item_id"]).qty_ord.sum().rename("firm_due_p1").reset_index()
    car = carried().assign(carried=True)
    k = car[["site_id", "item_id"]].merge(fd[["site_id", "item_id"]], how="outer").merge(
        st[["site_id", "item_id"]], how="outer").drop_duplicates()
    k = k.merge(car, how="left").merge(st, how="left").merge(fd, how="left").merge(fp, how="left")
    k = k.fillna({"carried": False, "usable_ea": 0, "firm_due": 0, "firm_due_p1": 0})
    k = k.merge(site[["site_id", "site_nm", "hub_id"]], on="site_id").merge(hub, on="hub_id").merge(
        item[["item_id", "item_cd", "item_desc", "family_cd"]], on="item_id")
    # stock serves priority-one firm orders first, then other firm orders
    k["need_p1"] = (k.firm_due_p1 - k.usable_ea).clip(lower=0)
    k["need_firm"] = (k.firm_due - k.usable_ea).clip(lower=0)          # total firm net need
    k["need_other"] = k.need_firm - k.need_p1
    assert not k.duplicated(["site_id", "item_id"]).any()
    return k.sort_values(["site_id", "item_id"]).reset_index(drop=True)


def hub_supply(arr):
    w = arr[arr.in_window]
    return w.groupby(["hub_id", "item_id"]).plan_qty.sum().rename("supply").reset_index()


def equal_split(k, supply):
    """Current rule. supply: DataFrame hub_id,item_id,supply. Returns k with alloc column."""
    c = k[k.carried][["site_id", "item_id", "hub_id"]].merge(supply, on=["hub_id", "item_id"])
    c = c.sort_values(["hub_id", "item_id", "site_id"])
    c["n"] = c.groupby(["hub_id", "item_id"]).site_id.transform("size")
    c["rank"] = c.groupby(["hub_id", "item_id"]).cumcount()
    base = (c.supply // c.n).astype(int)
    rem = (c.supply - base * c.n).astype(int)
    c["alloc"] = base + (c["rank"] < rem).astype(int)
    out = k.merge(c[["site_id", "item_id", "alloc"]], how="left").fillna({"alloc": 0})
    stranded = supply.merge(c[["hub_id", "item_id"]].drop_duplicates(), how="left", indicator=True)
    stranded = stranded[stranded._merge == "left_only"].drop(columns="_merge")
    return out, stranded


def score(k, alloc_col="alloc", fc_col=None):
    """Coverage metrics for a keyed allocation. Stock serves P1 first."""
    d = k.copy()
    pos = d.usable_ea + d[alloc_col]
    d["cov_p1"] = np.minimum(d.firm_due_p1, pos)
    d["cov_firm"] = np.minimum(d.firm_due, pos)
    d["short_firm"] = d.firm_due - d.cov_firm
    d["short_p1"] = d.firm_due_p1 - d.cov_p1
    m = {
        "firm_due_units": int(d.firm_due.sum()),
        "firm_covered_units": int(d.cov_firm.sum()),
        "firm_fill_pct": round(100 * d.cov_firm.sum() / d.firm_due.sum(), 2),
        "firm_short_units": int(d.short_firm.sum()),
        "firm_site_items_short": int((d.short_firm > 0).sum()),
        "firm_site_items": int((d.firm_due > 0).sum()),
        "p1_due_units": int(d.firm_due_p1.sum()),
        "p1_short_units": int(d.short_p1.sum()),
        "p1_site_items_short": int((d.short_p1 > 0).sum()),
        "allocated_units": int(d[alloc_col].sum()),
        "allocated_to_site_items_with_firm_need": int(np.minimum(d[alloc_col], d.need_firm).sum()),
    }
    if fc_col:
        f = d[d[fc_col] > 0]
        cover = (f.usable_ea + f[alloc_col]) / f[fc_col]
        m.update({"cover_p10": round(float(cover.quantile(0.10)), 3), "cover_median": round(float(cover.median()), 3),
                  "cover_min": round(float(cover.min()), 3),
                  "site_items_cover_below_0.5": int((cover < 0.5).sum()),
                  "forecast_units_unserved": int((f[fc_col] - f.usable_ea - f[alloc_col]).clip(lower=0).sum())})
    return m, d
