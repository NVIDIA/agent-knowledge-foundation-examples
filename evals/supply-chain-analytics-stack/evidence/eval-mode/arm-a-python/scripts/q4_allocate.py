# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: proposed allocation of what will actually arrive (base scenario, no expedite), vs current rule."""
from common import *
from policies import score, equal_split
from optimizer import solve

T = Timer()
full, hi, meta, arr = solve("base", False, tag="base")
m_prop, d_prop = score(full, "alloc", "fc_2wk")
cur, _ = equal_split(full.drop(columns=["alloc"]), hi[["hub_id", "item_id", "supply"]].rename(columns={"supply": "supply"}))
cur = cur.merge(full[["site_id", "item_id", "fc_2wk"]], how="left", suffixes=("", "_x")) if "fc_2wk" not in cur else cur
m_cur, d_cur = score(cur, "alloc", "fc_2wk")

out = d_prop[(d_prop.alloc > 0) | (d_prop.firm_due > 0)][[
    "site_id", "site_nm", "hub_id", "hub_cd", "item_id", "item_cd", "family_cd", "usable_ea", "firm_due", "firm_due_p1",
    "need_p1", "need_other", "fc_2wk", "y_p1", "y_other_firm", "z_fair_share", "alloc", "short_firm", "short_p1"]].copy()
out = out.merge(d_cur[["site_id", "item_id", "alloc"]].rename(columns={"alloc": "current_rule_alloc"}), how="left")
out["cover_after"] = ((out.usable_ea + out.alloc) / out.fc_2wk.where(out.fc_2wk > 0)).round(3)
out["scenario"] = "base: KCL-2026-118 + R1, ETA<=2026-11-01, no expedite"
write_csv(out, "q4_proposed_allocation_base.csv", BACKEND["highs"], T,
          {"solver_meta": meta, "units": "EA", "evidence_class": "optimization recommendation (proposal, uncommitted)"})
hf = d_prop.groupby(["hub_cd", "family_cd"]).alloc.sum().rename("proposed").reset_index().merge(
    d_cur.groupby(["hub_cd", "family_cd"]).alloc.sum().rename("current_rule").reset_index())
assert hf.proposed.sum() == hf.current_rule.sum()
write_csv(hf, "q4_proposed_by_hub_family.csv", BACKEND["highs"], T)
fam_cover = {}
for nm, dd in (("proposed", d_prop), ("current_rule", d_cur)):
    f = dd[dd.fc_2wk > 0]
    fam_cover[nm] = f.assign(c=(f.usable_ea + f.alloc) / f.fc_2wk).groupby("family_cd").c.quantile(0.10).round(3).to_dict()
moved = int((np.abs(out.alloc - out.current_rule_alloc) >= 1).sum())
summary = {"solver": meta, "metrics_proposed": m_prop, "metrics_current_rule_same_arrivals": m_cur,
           "cover_p10_by_family": fam_cover, "site_items_changed_vs_current_rule": moved,
           "units_moved_vs_current_rule": int(np.abs(out.alloc - out.current_rule_alloc).sum() / 2),
           "cover_definition": "(usable stock + allocation) / forecast demand for weeks 2026-10-26 and 2026-11-02 (q4_forecast_site_item.csv)"}
write_json(summary, "q4_allocation_summary.json", BACKEND["highs"], T)
print(json.dumps({k: v for k, v in summary.items() if k != "solver"}, indent=1, default=str))
