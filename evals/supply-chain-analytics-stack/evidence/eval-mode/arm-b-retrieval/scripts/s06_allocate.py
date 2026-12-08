# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: propose an allocation of what will actually arrive by 2026-11-01 (supplier-revised quantities)."""
import json
import numpy as np
from common import *
from alloc_lib import allocate_proposed, allocate_current_rule, evaluate, LP_BACKEND

t = Timer()
base = pd.read_csv(OUT / "site_item_base.csv").drop(columns=["backend", "seconds"])
fc = pd.read_csv(OUT / "forecast_wk_2026_11_02.csv")[["site_id", "item_id", "fcst_qty", "p90", "base_fcst_advisory", "method"]]
df = base.merge(fc, on=["site_id", "item_id"], how="left", validate="one_to_one")
assert df.fcst_qty.notna().all() and len(df) == len(base)
arr = pd.read_csv(OUT / "arrivals.csv")
arr = arr[arr.arrives_by_cutoff]
supply = arr.groupby(["hub_id", "item_id"]).qty_plan.sum().to_dict()

res, infos, unalloc = allocate_proposed(df, supply, tag="base")
cur = allocate_current_rule(df, supply)

# ---------- independent verification (fresh code path) ----------
v = {}
used = res.groupby(["hub_id", "item_id"]).alloc_total.sum()
sup_s = pd.Series(supply)
v["supply_respected"] = bool((used <= sup_s.reindex(used.index).fillna(0) + 1e-9).all())
v["integer"] = bool((res.alloc_total == np.round(res.alloc_total)).all())
v["nonneg"] = bool((res.alloc_total >= 0).all())
v["tier_bounds"] = bool(((res.alloc_p1_firm <= res.need_p1_firm) & (res.alloc_other_firm <= res.need_other_firm) & (res.alloc_fcst_cover <= res.need_fcst_cover)).all())
v["no_alloc_without_supply"] = int(res[~res.set_index(["hub_id", "item_id"]).index.isin(sup_s.index)].alloc_total.sum()) == 0
# lexicographic check: no later tier receives units in a hub-item where an earlier tier is left short
g = res.groupby(["hub_id", "item_id"]).agg(n1=("need_p1_firm", "sum"), a1=("alloc_p1_firm", "sum"), n2=("need_other_firm", "sum"),
                                           a2=("alloc_other_firm", "sum"), a3=("alloc_fcst_cover", "sum"))
g["a4"] = res.groupby(["hub_id", "item_id"]).alloc_beyond_need_week.sum()
g["n3"] = res.groupby(["hub_id", "item_id"]).need_fcst_cover.sum()
v["priority_order_respected"] = bool(not (((g.a1 < g.n1) & (g.a2 + g.a3 + g.a4 > 0)) | ((g.a2 < g.n2) & (g.a3 + g.a4 > 0)) | ((g.a3 < g.n3) & (g.a4 > 0))).any())
v["all_supply_allocated_where_carried"] = int(sum(unalloc.values()))
# proportional-share check vs closed form (water-filling) for tier 3, tolerance 1 unit per row
g3 = res[res.need_fcst_cover > 0].groupby(["hub_id", "item_id"])
dev = 0
for k, grp in g3:
    left = supply.get(k, 0) - grp.alloc_p1_firm.sum() - grp.alloc_other_firm.sum()
    ratio = min(1.0, left / grp.need_fcst_cover.sum()) if grp.need_fcst_cover.sum() > 0 else 0
    dev = max(dev, float(np.abs(grp.alloc_fcst_cover - ratio * grp.need_fcst_cover).max()))
v["tier3_max_abs_dev_from_proportional_closed_form"] = round(dev, 3)
v["all_pass"] = all(x is True for x in [v["supply_respected"], v["integer"], v["nonneg"], v["tier_bounds"], v["no_alloc_without_supply"], v["priority_order_respected"]]) and dev <= 1.0 + 1e-6

ev = {"proposed": evaluate(res), "current_rule_on_revised_supply": evaluate(cur)}
plan_rel = pd.read_csv(OUT / "current_plan_by_site_item.csv")[["site_id", "item_id", "qty_alloc"]]
cmpdf = res.merge(plan_rel, on=["site_id", "item_id"]).merge(cur[["site_id", "item_id", "alloc_total"]].rename(columns={"alloc_total": "alloc_current_rule"}), on=["site_id", "item_id"])
ev["plan_as_released_on_paper"] = evaluate(cmpdf, "qty_alloc")
cmpdf["delta_vs_current_rule"] = cmpdf.alloc_total - cmpdf.alloc_current_rule
material = int((cmpdf.delta_vs_current_rule.abs() >= 5).sum())

hubn = read_sql("select hub_id,hub_cd,hub_nm from dim_hub")
res2 = res.merge(hubn, on="hub_id")
by_hub_family = {h: {f: int(u) for f, u in grp.groupby("family_cd").alloc_total.sum().items()} for h, grp in res2.groupby("hub_nm")}
unalloc_df = pd.DataFrame([{"hub_id": k[0], "item_id": k[1], "units": u} for k, u in unalloc.items()])
s = t.s()
cols = ["site_id", "site_nm", "hub_id", "item_id", "item_cd", "family_cd", "usable_ea", "firm_due", "p1_due", "fcst_qty", "method",
        "need_p1_firm", "need_other_firm", "need_fcst_cover", "alloc_p1_firm", "alloc_other_firm", "alloc_fcst_cover", "alloc_beyond_need_week", "alloc_total",
        "qty_alloc", "alloc_current_rule", "delta_vs_current_rule"]
out = cmpdf[cols].rename(columns={"qty_alloc": "alloc_rel_plan_v3"})
out["status"] = "PROPOSED_FOR_REVIEW"
write_csv("proposed_allocation.csv", out, LP_BACKEND + "; " + DF_BACKEND, s)
if len(unalloc_df):
    write_csv("proposed_unallocated_hub_supply.csv", unalloc_df.merge(read_sql("select item_id,item_cd,family_cd from dim_item")), LP_BACKEND, s)
write_json("q4_allocation.json", {"status": "PROPOSED_FOR_REVIEW", "supply_basis": "ASN rows with eta <= 2026-11-01, quantities per KCL-2026-118 and R1",
                                  "supply_units": int(sum(supply.values())), "lp": infos, "verification": v, "evaluation": ev,
                                  "material_differences_vs_current_rule(|delta|>=5 units)": material,
                                  "unallocated_units_held_at_hub": int(sum(unalloc.values())),
                                  "by_hub_family": by_hub_family}, LP_BACKEND, s)
print(json.dumps({"lp": infos, "verification": v, "evaluation": ev, "unalloc": int(sum(unalloc.values())), "material": material}, indent=1, default=str))
