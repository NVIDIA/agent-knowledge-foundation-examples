# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse supply and paid expedite, proposed policy vs current rule on identical assumptions.
Scenarios (all inputs fixed except the named change): stock 2026-10-26, firm due by 2026-11-02, forecast q4.
  base                         KCL-2026-118 + R1; hubs 6-8 Kestrel ASNs at ASN qty (no notice covers them)
  kestrel_all_hubs_cut         + hubs 6-8 Kestrel in-window ASNs cut to 60% (ratio of KCL-2026-118)
  kestrel_all_hubs_cut_plus_slip + every ASN with ETA 2026-11-01 (all suppliers) slips past the window
Expedite variants use only quotes valid on 2026-11-02 (DOC-00595 frame, DOC-00328 drive); DOC-00545 sensor expired 2026-10-25.
Current rule = equal split of the same hub arrivals (+ the same expedite units at the same hub-items)."""
from common import *
from policies import score, equal_split
from optimizer import solve

T = Timer()


def extra(d, hi):
    s = d.merge(hi.loc[hi.supply > 0, ["hub_id", "item_id"]], on=["hub_id", "item_id"])
    s = s[s.fc_2wk > 0].assign(c=lambda x: (x.usable_ea + x.alloc) / x.fc_2wk)
    mins = s.groupby(["hub_id", "item_id"]).c.min()
    fs = d[d.family_cd.isin(["FRAME", "SENSOR"]) & (d.fc_2wk > 0)]
    return {"supplied_hub_items_mean_min_cover": round(float(mins.mean()), 4),
            "supplied_site_items_cover_p10": round(float(s.c.quantile(0.1)), 4),
            "frame_sensor_cover_median": round(float(((fs.usable_ea + fs.alloc) / fs.fc_2wk).median()), 4)}


rows, metas, allocs = [], {}, {}
for scen in ["base", "kestrel_all_hubs_cut", "kestrel_all_hubs_cut_plus_slip"]:
    for ex in (False, True):
        tag = f"{scen}{'_exp' if ex else ''}"
        full, hi, meta, arr = solve(scen, ex, tag=tag)
        metas[tag] = meta
        m, d = score(full, "alloc", "fc_2wk")
        sup_e = hi.assign(supply=hi.supply + hi.expedite)[["hub_id", "item_id", "supply"]]
        cur, _ = equal_split(full.drop(columns=["alloc"]), sup_e)
        mc, dc = score(cur, "alloc", "fc_2wk")
        w = arr[arr.in_window]
        common_ = {"scenario": scen, "expedite": ex, "in_window_supply": int(w.plan_qty.sum()),
                   "kestrel_in_window": int(w[w.sup_id == 1].plan_qty.sum()),
                   "expedite_units": meta["expedite_units"], "expedite_usd": meta["expedite_usd"],
                   "expedite_by_family": meta["expedite_by_family"]}
        rows.append({**common_, "policy": "proposed_MILP", **m, **extra(d, hi), "solver_status": [p["message"] for p in meta["phases"]]})
        rows.append({**common_, "policy": "current_rule_equal_split", **mc, **extra(dc, hi), "solver_status": "n/a (rule)"})
        allocs[tag] = (d, hi)
        if ex:
            write_csv(hi[hi.expedite > 0], f"q5_expedite_placement_{scen}.csv", BACKEND["highs"], T)
res = pd.DataFrame(rows)
# value of expedite: firm units closed per USD
for scen in res.scenario.unique():
    a = res[(res.scenario == scen) & (res.policy == "proposed_MILP")].set_index("expedite")
    res.loc[(res.scenario == scen) & res.expedite & (res.policy == "proposed_MILP"), "firm_units_closed_by_expedite"] = int(a.loc[False, "firm_short_units"] - a.loc[True, "firm_short_units"])
    res.loc[(res.scenario == scen) & res.expedite & (res.policy == "proposed_MILP"), "p1_units_closed_by_expedite"] = int(a.loc[False, "p1_short_units"] - a.loc[True, "p1_short_units"])
write_csv(res, "q5_scenario_comparison.csv", BACKEND["highs"], T,
          {"note": "identical stock/firm/forecast inputs per row pair; only arrivals and expedite change"})
with open(os.path.join(OUT, "q5_solver_receipts.json"), "w") as f:
    json.dump({"backend": BACKEND["highs"], "seconds": T.s(), "cpu_control": True, "runs": metas}, f, indent=1, default=str)
# keep the base+expedite allocation for Q6 option
d, hi = allocs["base_exp"]
write_csv(d[(d.alloc > 0) | (d.firm_due > 0)], "q5_allocation_base_with_expedite.csv", BACKEND["highs"], T)
show = ["scenario", "expedite", "policy", "in_window_supply", "firm_fill_pct", "firm_short_units", "p1_short_units",
        "firm_site_items_short", "supplied_hub_items_mean_min_cover", "frame_sensor_cover_median", "forecast_units_unserved",
        "expedite_units", "expedite_usd"]
pd.set_option("display.width", 250)
print(res[show].to_string())
print(res[res.expedite & (res.policy == "proposed_MILP")][["scenario", "expedite_by_family", "firm_units_closed_by_expedite", "p1_units_closed_by_expedite"]])
