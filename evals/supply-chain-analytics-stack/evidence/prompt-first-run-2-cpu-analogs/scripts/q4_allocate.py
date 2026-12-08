# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4c: propose an allocation for the baseline case from firm orders (primary) with the
advisory forecasts used only as a tie-break; repeat stage 3 under every forecast method to
show whether the forecast choice changes the proposal. Also shows (sensitivity only) what a
forecast-as-demand allocation would look like -- not proposed, because forecasts are advisory.
Backends: SciPy HiGHS (CPU analog of cuOpt) + pandas (CPU analog of cuDF)."""
from __future__ import annotations

import json

import pandas as pd

from common import load_scenario, scenario_identity, runtime_identity, write_json, OUT, now_utc
from coverage import evaluate
from allocate import solve_case, enumerate_check, BACKEND


def load_forecasts(s):
    ids = {x["id"] for x in s["sites"]}
    fc = json.loads((OUT / "q4_forecast.json").read_text())
    table = {}
    for r in fc["forecasts"]:
        table.setdefault(r["method"], {})[r["site"]] = r["forecast_items"]
    kumo = json.loads((OUT / "q4_kumo_receipt.json").read_text())
    run = next((r for r in kumo.get("runs", []) if r["run"] == "forecast_next_period" and r["status"] == "pass"), None)
    if run:
        table["kumo_relational_hosted"] = {p["site"]: p["prediction_items"] for p in run["predictions"]}
    for m, v in table.items():   # keyed validation gate
        assert set(v) == ids, f"{m}: key mismatch"
        assert all(x > 0 and x == x for x in v.values()), f"{m}: non-positive / NaN"
    return table


if __name__ == "__main__":
    s = load_scenario()
    case = s["cases"]["baseline"]; supply = case["supply"]
    forecasts = load_forecasts(s)
    PRIMARY_FC = "linear_trend_per_site"
    results = {}
    for m, f in forecasts.items():
        alloc, stages = solve_case(s["sites"], supply, f, f"baseline_{m}")
        results[m] = {"allocation": alloc, "stages": stages, "verify": enumerate_check(s["sites"], supply, f, alloc)}
        assert results[m]["verify"]["milp_matches_enumeration"]
    allocs = {json.dumps(r["allocation"], sort_keys=True) for r in results.values()}
    cand = results[PRIMARY_FC]["allocation"]
    cand_eval = evaluate(s, cand, supply); cur_eval = evaluate(s, s["current_plan"], supply)

    # Sensitivity only: forecast treated as demand (NOT proposed; forecasts are advisory)
    sens = {}
    for m, f in forecasts.items():
        pseudo = json.loads(json.dumps(s)); [x.update(orders_due=int(round(f[x["id"]]))) for x in pseudo["sites"]]
        a, _ = solve_case(pseudo["sites"], supply, f, f"sensitivity_forecast_as_demand_{m}")
        sens[m] = {"rounded_forecast_demand": {x["id"]: x["orders_due"] for x in pseudo["sites"]},
                   "allocation": a, "firm_order_gap_if_used": evaluate(s, a, supply)["order_gap_total"]}

    pd.DataFrame(cand_eval["by_site"]).to_csv(OUT / "q4_candidate_baseline.csv", index=False)
    write_json("q4_allocation.json", {
        "backend": {"optimization": BACKEND, "tabular": "pandas (CPU analog of cuDF)"},
        "generated_at": now_utc(), "source": scenario_identity(), "runtime": runtime_identity(),
        "case": "baseline", "supply": supply, "policy": "lexicographic: max firm orders covered > max-min site "
        "coverage ratio > max-min advisory forecast coverage > scenario site order (PROPOSED, needs review)",
        "primary_forecast_for_tiebreak": PRIMARY_FC, "per_forecast_method": results,
        "candidate_invariant_to_forecast_method": len(allocs) == 1,
        "candidate_allocation": cand, "candidate_eval": cand_eval, "current_eval": cur_eval,
        "sensitivity_forecast_as_demand_NOT_PROPOSED": sens,
        "status": "PROPOSED_FOR_REVIEW",
    })
    print("candidate", cand, "invariant:", len(allocs) == 1)
    print(pd.DataFrame(cand_eval["by_site"]).to_string(index=False))
    for m, r in results.items(): print(m, r["allocation"], r["verify"]["stage2_tied_allocations"], r["verify"]["stage3_tied_allocations"])
    for m, r in sens.items(): print("sens", m, r)
