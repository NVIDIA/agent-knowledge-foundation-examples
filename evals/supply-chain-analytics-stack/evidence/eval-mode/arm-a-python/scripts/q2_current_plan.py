# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what does today's plan do? Current = highest-version REL plan (SOP-114) -> plan_id 2 (v3)."""
from common import *
from policies import *

T = Timer()
plans = q("select * from alloc_plan")
rel = plans[plans.status_cd == "REL"].sort_values("version").iloc[-1]
pid = int(rel.plan_id)
al = q(f"select site_id, item_id, qty_alloc from alloc_line where plan_id={pid}")
assert not al.duplicated(["site_id", "item_id"]).any()

k = site_item_frame()
k = k.merge(al, how="left").fillna({"qty_alloc": 0})
assert int(k.qty_alloc.sum()) == int(al.qty_alloc.sum())

# --- rule reverse-engineering: replicate plan from *unrevised* ASN quantities
a_asn = arrivals("base").assign(plan_qty=lambda d: d.qty_ship)        # what the plan saw on 2026-10-23
rep, _ = equal_split(k, hub_supply(a_asn))
match = (rep.alloc == rep.qty_alloc)
rule_check = {"lines_compared": int(len(rep)), "exact_match_share": round(float(match.mean()), 5),
              "plan_total_vs_unrevised_in_window_asn": [int(al.qty_alloc.sum()), int(a_asn[a_asn.in_window].qty_ship.sum())]}

# --- as planned (paper coverage)
m_plan, d_plan = score(k, "qty_alloc")

# --- feasibility vs what will actually arrive (formal notices)
arr = arrivals("base")
sup = hub_supply(arr)
hi = k.groupby(["hub_id", "hub_cd", "item_id", "item_cd", "family_cd"]).qty_alloc.sum().reset_index().merge(
    sup, how="left").fillna({"supply": 0})
hi["over_alloc"] = (hi.qty_alloc - hi.supply).clip(lower=0)
over = hi[hi.over_alloc > 0]

# --- the same rule on actual arrivals = what the plan can deliver
cur, stranded = equal_split(k, sup)
m_cur, d_cur = score(cur, "alloc")

out = d_plan[["site_id", "site_nm", "hub_cd", "item_id", "item_cd", "family_cd", "usable_ea", "firm_due", "firm_due_p1",
              "qty_alloc", "cov_firm", "short_firm"]].rename(columns={"qty_alloc": "plan_v3_alloc", "cov_firm": "plan_cov_firm", "short_firm": "plan_short_firm"})
out = out.merge(d_cur[["site_id", "item_id", "alloc", "cov_firm", "short_firm"]].rename(
    columns={"alloc": "rule_on_actual_alloc", "cov_firm": "actual_cov_firm", "short_firm": "actual_short_firm"}))
out = out[(out.plan_v3_alloc > 0) | (out.firm_due > 0)]
write_csv(out, "q2_current_plan_by_site_item.csv", BACKEND["pandas"], T,
          {"plan": f"plan_id {pid}, version {int(rel.version)}, REL, created {rel.created_ts}"})
fam = out.groupby("family_cd")[["firm_due", "plan_v3_alloc", "plan_short_firm", "rule_on_actual_alloc", "actual_short_firm"]].sum().reset_index()
hubt = out.groupby("hub_cd")[["firm_due", "plan_v3_alloc", "plan_short_firm", "rule_on_actual_alloc", "actual_short_firm"]].sum().reset_index()
write_csv(fam, "q2_current_plan_by_family.csv", BACKEND["pandas"], T)
write_csv(hubt, "q2_current_plan_by_hub.csv", BACKEND["pandas"], T)

summary = {
    "current_plan": {"plan_id": pid, "version": int(rel.version), "status": "REL", "created_ts": rel.created_ts,
                     "why": "SOP-114: highest version with status REL; v4 (plan_id 3) is WIP draft, v2 (plan_id 1) ARC"},
    "plan_lines": int(len(al)), "plan_units": int(al.qty_alloc.sum()),
    "plan_sites": int(al.site_id.nunique()), "plan_items": int(al.item_id.nunique()),
    "rule_check": rule_check,
    "rule": "equal split of each hub's in-window ASN qty across the hub's sites carrying the item; ignores stock, firm orders, forecast, priority",
    "coverage_as_planned_paper": m_plan,
    "infeasibility_vs_formal_notices": {"hub_items_over_allocated": int(len(over)),
                                        "units_over_allocated": int(over.over_alloc.sum()),
                                        "by_family": over.groupby("family_cd").over_alloc.sum().astype(int).to_dict()},
    "coverage_same_rule_on_actual_arrivals": m_cur,
    "stranded_supply_no_carrying_site": {"hub_items": int(len(stranded)), "units": int(stranded.supply.sum())},
    "firm_due_site_items_with_zero_plan_alloc": int(((out.firm_due > 0) & (out.plan_v3_alloc == 0)).sum()),
    "plan_units_to_site_items_without_firm_due": int(out.loc[out.firm_due == 0, "plan_v3_alloc"].sum()),
}
write_json(summary, "q2_summary.json", BACKEND["pandas"], T)
print(json.dumps(summary, indent=1, default=str)); print(fam); print(hubt)
