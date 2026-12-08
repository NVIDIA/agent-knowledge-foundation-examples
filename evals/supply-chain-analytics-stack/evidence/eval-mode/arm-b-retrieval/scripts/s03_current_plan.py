# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what today's plan does. Current plan = highest version with status REL (SOP-114)."""
import json
import numpy as np
from common import *

t = Timer()
plans = read_sql("select * from alloc_plan")
rel = plans[plans.status_cd == "REL"].sort_values("version").iloc[-1]
al = read_sql(f"select site_id,item_id,qty_alloc from alloc_line where plan_id={int(rel.plan_id)}")
assert not al.duplicated(["site_id", "item_id"]).any()
base = pd.read_csv(OUT / "site_item_base.csv").drop(columns=["backend", "seconds"])
arr = pd.read_csv(OUT / "arrivals.csv")
arr = arr[arr.arrives_by_cutoff]
df = base.merge(al, on=["site_id", "item_id"], how="left")
df["qty_alloc"] = df.qty_alloc.fillna(0).astype(int)
assert len(df) == len(base) and df.qty_alloc.sum() == al.qty_alloc.sum()

# --- infer the rule the plan used (descriptive check, not an assumption) ---
hub_alloc = df.groupby(["hub_id", "item_id"]).agg(plan_total=("qty_alloc", "sum"), n_sites=("site_id", "nunique"),
                                                 n_alloc_sites=("qty_alloc", lambda s: int((s > 0).sum())),
                                                 mx=("qty_alloc", "max"), mn=("qty_alloc", "min")).reset_index()
ha = hub_alloc.merge(arr[["hub_id", "item_id", "qty_ship", "qty_plan", "kestrel"]], on=["hub_id", "item_id"], how="left")
ha[["qty_ship", "qty_plan"]] = ha[["qty_ship", "qty_plan"]].fillna(0)
ha["kestrel"] = ha.kestrel.fillna(False).astype(bool)
rule = {
    "hub_items_with_plan": int((ha.plan_total > 0).sum()),
    "plan_total_equals_original_asn_qty": float(((ha.plan_total == ha.qty_ship) | (ha.plan_total == 0)).mean()),
    "equal_split_within_1_unit_across_all_carrying_sites": float(((ha.mx - ha.mn <= 1) & (ha.n_alloc_sites == ha.n_sites) | (ha.plan_total == 0)).mean()),
    "inferred_rule": "each hub's ASN quantity arriving by 2026-11-01, as recorded before the supplier notice, split equally (remainder to lowest site ids) across every site in the hub that carries the item; ignores stock, firm orders and priority",
}
# 50 ASN arriving by cutoff w/o plan lines
noplan = arr.merge(ha[ha.plan_total > 0][["hub_id", "item_id"]], how="left", indicator=True).query("_merge=='left_only'")
rule["asns_by_cutoff_without_plan_lines"] = int(len(noplan))
rule["their_units_planning"] = int(noplan.qty_plan.sum())
rule["their_hub_items_have_carrying_sites"] = int(noplan.merge(base[["hub_id", "item_id"]].drop_duplicates()).shape[0])

# --- coverage of firm due orders ---
def cover(alloc_col, d):
    have = d.usable_ea + d[alloc_col]
    cov = np.minimum(d.firm_due, have)
    p1cov = np.minimum(d.p1_due, have)
    return cov, p1cov

df["supply_ratio"] = df.merge(ha[["hub_id", "item_id", "qty_ship", "qty_plan"]], on=["hub_id", "item_id"], how="left").eval("qty_plan/qty_ship").fillna(1).values
# plan as written vs. plan capped to what will actually arrive (same equal-split rule on revised qty)
sup = arr.groupby(["hub_id", "item_id"]).qty_plan.sum()
def equal_split(g):
    q = int(sup.get((g.name[0], g.name[1]), 0)) if g.qty_alloc.sum() > 0 else 0
    n = len(g); b, r = divmod(q, n)
    g = g.sort_values("site_id")
    return pd.Series(b + (np.arange(n) < r).astype(int), index=g.index)
df["alloc_rule_on_revised"] = df.groupby(["hub_id", "item_id"], group_keys=False).apply(equal_split, include_groups=False).reindex(df.index).fillna(0).astype(int)

out = {}
for col, lab in [("qty_alloc", "plan_as_released (assumes original ASN qty arrives)"), ("alloc_rule_on_revised", "same rule re-run on supplier-revised arrivals")]:
    cov, p1 = cover(col, df)
    df[f"covered_{col}"] = cov
    short = df.firm_due - cov
    out[lab] = {"allocated_units": int(df[col].sum()), "firm_due_units": int(df.firm_due.sum()), "covered_units": int(cov.sum()),
                "coverage_pct": round(100 * cov.sum() / df.firm_due.sum(), 2), "short_units": int(short.sum()),
                "site_items_short": int((short > 0).sum()), "sites_short": int(df[short > 0].site_id.nunique()),
                "p1_due": int(df.p1_due.sum()), "p1_covered": int(p1.sum()), "p1_short_units": int((df.p1_due - p1).sum()),
                "units_to_site_items_with_no_firm_due": int(df.loc[df.firm_due == 0, col].sum())}
cov0 = np.minimum(df.firm_due, df.usable_ea)
out["stock_only (no allocation)"] = {"covered_units": int(cov0.sum()), "coverage_pct": round(100 * cov0.sum() / df.firm_due.sum(), 2),
                                     "short_units": int((df.firm_due - cov0).sum()), "site_items_short": int((df.firm_due > cov0).sum())}
over = ha[ha.plan_total > ha.qty_plan]
out["plan_exceeds_revised_arrivals"] = {"hub_items": int(len(over)), "units": int((over.plan_total - over.qty_plan).sum()),
                                        "all_kestrel": bool(over.kestrel.all())}
fam = df.groupby("family_cd").agg(plan_alloc=("qty_alloc", "sum"), firm_due=("firm_due", "sum"),
                                  covered_plan=("covered_qty_alloc", "sum"), covered_revised=("covered_alloc_rule_on_revised", "sum")).reset_index()
fam["cov_pct_plan"] = (100 * fam.covered_plan / fam.firm_due).round(2)
fam["cov_pct_revised"] = (100 * fam.covered_revised / fam.firm_due).round(2)
siteview = df.groupby(["site_id", "site_nm", "hub_id"]).agg(plan_alloc=("qty_alloc", "sum"), firm_due=("firm_due", "sum"),
                                                           covered_plan=("covered_qty_alloc", "sum"), covered_revised=("covered_alloc_rule_on_revised", "sum")).reset_index()
s = t.s()
write_csv("current_plan_by_site_item.csv", df[["site_id", "site_nm", "hub_id", "item_id", "item_cd", "family_cd", "usable_ea", "firm_due", "p1_due",
                                               "qty_alloc", "alloc_rule_on_revised", "covered_qty_alloc", "covered_alloc_rule_on_revised"]], DF_BACKEND, s)
write_csv("current_plan_by_site.csv", siteview, DF_BACKEND, s)
write_json("q2_current_plan.json", {"current_plan": {k: (v.item() if hasattr(v, "item") else v) for k, v in rel.to_dict().items()},
                                    "other_plans": plans.to_dict("records"),
                                    "plan_totals": read_sql("select plan_id,sum(qty_alloc) u,count(*) n from alloc_line group by 1").to_dict("records"),
                                    "rule": rule, "coverage": out, "by_family": fam.to_dict("records")}, DF_BACKEND, s)
print(json.dumps({"rule": rule, "coverage": out}, indent=1)); print(fam.to_string())
