# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b - candidate allocation for the baseline case (supply 12) on FIRM orders, plus an advisory
forecast-sensitivity run (same MILP, demand = each forecast method). Forecast runs are sensitivity only.
Outputs: outputs/q4_allocation.json, outputs/q4_allocation.csv, outputs/milp/q4_*.json
"""
import json, math
import pandas as pd
from common import S, SITES, ORDERS, OUT, coverage, equal_share
from alloc_milp import solve, brute_force, verify, BACKEND

sup = S["cases"]["baseline"]["supply"]; ref = equal_share(sup)
res = solve("q4_baseline_firm", sup, ORDERS, ref)
bf = brute_force(sup, ORDERS, ref)
chk = verify(res["allocation"], sup, ORDERS)
assert res["status"] == "OPTIMAL_ALL_PHASES" and chk["total_gap"] == bf["p1_opt"]
assert res["allocation"] in bf["alternatives_after_p3"]

fcst = pd.read_csv(OUT / "q4_forecasts.csv").set_index("site")
sens = {}
for m in ["naive_last", "mean_all", "linear_trend_sklearn"]:
    dem = {k: int(math.ceil(fcst.loc[k, m] - 1e-9)) for k in SITES}   # integer items, rounded up
    r = solve(f"q4_baseline_forecast_{m}", sup, dem, ref)
    sens[m] = {"demand_used": dem, "allocation": r["allocation"], "status": r["status"],
               "firm_order_gap_of_this_allocation": verify(r["allocation"], sup, ORDERS)["total_gap"]}

cand_cov = coverage(res["allocation"]); cur_cov = coverage(ref)
df = pd.DataFrame([{"site": k, "current_alloc": ref[k], "candidate_alloc": res["allocation"][k],
                    "candidate_available": cand_cov[k]["available_at_need_by"], "orders_due": ORDERS[k],
                    "current_gap": cur_cov[k]["order_gap"], "candidate_gap": cand_cov[k]["order_gap"],
                    "current_fill": cur_cov[k]["fill_rate"], "candidate_fill": cand_cov[k]["fill_rate"],
                    **{f"alloc_if_{m}": sens[m]["allocation"][k] for m in sens}} for k in SITES])
df.to_csv(OUT / "q4_allocation.csv", index=False)
(OUT / "q4_allocation.json").write_text(json.dumps({
    "case": "baseline", "supply": sup, "demand_basis": "firm orders_due (forecasts advisory only)",
    "backend": BACKEND, "candidate": res, "independent_bruteforce": bf, "feasibility_replay": chk,
    "current_reference": ref, "candidate_coverage": cand_cov, "current_coverage": cur_cov,
    "forecast_sensitivity": sens, "label": "PROPOSED_FOR_REVIEW - not approved"}, indent=2))
print(df.to_string(index=False)); print(json.dumps(res["phases"], indent=1)); print(json.dumps(bf, indent=1)); print(json.dumps(sens, indent=1))
