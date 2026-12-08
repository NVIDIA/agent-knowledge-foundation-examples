# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: re-run baseline, shortfall (supply 8) and expedite (supply 16, USD 40 hypothetical)
cases. For each case: a matched equal-share reference ("current rules", recomputed for that
case's supply) vs the candidate policy from Q4, evaluated on identical stock/order assumptions.
Fresh MILP per case (no model reuse). Backends: SciPy HiGHS (CPU analog of cuOpt), pandas (CPU analog of cuDF)."""
from __future__ import annotations

import json

import pandas as pd

from common import load_scenario, scenario_identity, runtime_identity, write_json, OUT, now_utc, ROOT
from coverage import evaluate, equal_share
from allocate import solve_case, enumerate_check, BACKEND
from q4_allocate import load_forecasts

s = load_scenario()
forecasts = load_forecasts(s)
PRIMARY_FC = "linear_trend_per_site"
rows, detail, answer = [], {}, []
for case, spec in s["cases"].items():
    supply, prem = spec["supply"], spec["premium_usd"]
    cur, alts = equal_share(s, supply)
    if case == "baseline":
        assert cur == s["current_plan"]
    cur_eval = evaluate(s, cur, supply)
    alt_gaps = sorted({evaluate(s, a, supply)["order_gap_total"] for a in alts})
    per_fc = {}
    for m, f in forecasts.items():
        a, stages = solve_case(s["sites"], supply, f, f"{case}_{m}")
        v = enumerate_check(s["sites"], supply, f, a)
        assert v["milp_matches_enumeration"] and v["feasible"]
        per_fc[m] = {"allocation": a, "stages": stages, "verify": v}
    cand = per_fc[PRIMARY_FC]["allocation"]
    cand_eval = evaluate(s, cand, supply)
    invariant = len({json.dumps(r["allocation"], sort_keys=True) for r in per_fc.values()}) == 1
    detail[case] = {"supply": supply, "premium_usd": prem, "basis": spec["basis"],
                    "held_fixed": "stock, orders_due, need_by, receipt_on, network; forecasts used only as tie-break",
                    "current_rule": "equal share, floor + remainder in scenario site order",
                    "current_allocation": cur, "current_eval": cur_eval,
                    "current_alternative_remainder_placements": alts, "current_gap_range_over_placements": alt_gaps,
                    "candidate_allocation": cand, "candidate_eval": cand_eval,
                    "candidate_invariant_to_forecast_method": invariant, "per_forecast_method": per_fc}
    answer.append({"case": case, "supply": supply, "premium_usd": prem, "current_allocation": cur,
                   "candidate_allocation": cand, "current_order_gap": cur_eval["order_gap_total"],
                   "candidate_order_gap": cand_eval["order_gap_total"]})
    for which, a, e in (("current_equal_share", cur, cur_eval), ("candidate", cand, cand_eval)):
        for r in e["by_site"]:
            rows.append({"case": case, "supply": supply, "premium_usd": prem, "plan": which, **r})

# expedite increment vs baseline (premium is hypothetical; no value-of-service supplied)
b, x = detail["baseline"], detail["expedite"]
increment = {
    "extra_items": x["supply"] - b["supply"], "premium_usd": x["premium_usd"],
    "candidate_gap_reduction_items": b["candidate_eval"]["order_gap_total"] - x["candidate_eval"]["order_gap_total"],
    "current_rule_gap_reduction_items": b["current_eval"]["order_gap_total"] - x["current_eval"]["order_gap_total"],
}
increment["usd_per_gap_item_avoided_candidate"] = increment["premium_usd"] / increment["candidate_gap_reduction_items"]
increment["usd_per_gap_item_avoided_current_rule"] = increment["premium_usd"] / increment["current_rule_gap_reduction_items"]
increment["note"] = "No value-of-service in scenario: cannot decide whether USD 40 is worth it; availability unconfirmed (N2)."

df = pd.DataFrame(rows); df.to_csv(OUT / "q5_scenarios.csv", index=False)
write_json("q5_scenarios.json", {"backend": {"optimization": BACKEND, "tabular": "pandas (CPU analog of cuDF)"},
                                 "generated_at": now_utc(), "source": scenario_identity(), "runtime": runtime_identity(),
                                 "cases": detail, "expedite_increment": increment, "status": "PROPOSED_FOR_REVIEW"})
(ROOT / "answers").mkdir(exist_ok=True)
(ROOT / "answers" / "q5.json").write_text(json.dumps(answer, indent=2) + "\n")
print(df[["case", "plan", "site", "allocation", "available_by_need_by", "orders_due", "order_gap", "surplus_over_orders", "coverage_ratio"]].to_string(index=False))
print(json.dumps(answer, indent=1)); print(increment)
for c, d in detail.items():
    print(c, "alt gaps", d["current_gap_range_over_placements"], "invariant", d["candidate_invariant_to_forecast_method"],
          {m: (r["allocation"], r["verify"]["stage1_tied_allocations"], r["verify"]["stage2_tied_allocations"], r["verify"]["stage3_tied_allocations"]) for m, r in d["per_forecast_method"].items()})
