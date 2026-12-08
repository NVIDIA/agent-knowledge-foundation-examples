# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5 - re-run baseline / shortfall / expedite on identical assumptions (same stock, same firm orders,
same MILP and tie-break rules). Current rules = matched equal-share reference recomputed per case.
Fresh model built per case. Backend: SciPy HiGHS on CPU (cuOpt analog; cuOpt did not run).
Outputs: outputs/q5_scenarios.json, outputs/q5_scenarios.csv, answers/q5.json, outputs/milp/q5_*.json
"""
import json
import pandas as pd
from common import S, SITES, ORDERS, OUT, RUN, coverage, equal_share
from alloc_milp import solve, brute_force, verify, BACKEND

results, rows, ans = {}, [], []
for case, spec in S["cases"].items():
    sup = spec["supply"]; ref = equal_share(sup)
    r = solve(f"q5_{case}", sup, ORDERS, ref)
    bf = brute_force(sup, ORDERS, ref)
    chk_c = verify(r["allocation"], sup, ORDERS); chk_r = verify(ref, sup, ORDERS)
    assert r["status"] == "OPTIMAL_ALL_PHASES" and chk_c["total_gap"] == bf["p1_opt"] and r["allocation"] in bf["alternatives_after_p3"]
    cc, rc = coverage(r["allocation"]), coverage(ref)
    results[case] = {"spec": spec, "current_reference": ref, "candidate": r, "bruteforce": bf,
                     "replay_candidate": chk_c, "replay_current": chk_r, "coverage_candidate": cc, "coverage_current": rc,
                     "max_site_gap_current": max(v["order_gap"] for v in rc.values()),
                     "max_site_gap_candidate": max(v["order_gap"] for v in cc.values()),
                     "min_fill_current": min(v["fill_rate"] for v in rc.values()),
                     "min_fill_candidate": min(v["fill_rate"] for v in cc.values()),
                     "surplus_current": sum(v["surplus_vs_orders"] for v in rc.values()),
                     "surplus_candidate": sum(v["surplus_vs_orders"] for v in cc.values())}
    for k in SITES:
        rows.append({"case": case, "supply": sup, "premium_usd": spec["premium_usd"], "site": k,
                     "current_alloc": ref[k], "candidate_alloc": r["allocation"][k], "orders_due": ORDERS[k],
                     "current_gap": rc[k]["order_gap"], "candidate_gap": cc[k]["order_gap"],
                     "current_surplus": rc[k]["surplus_vs_orders"], "candidate_surplus": cc[k]["surplus_vs_orders"],
                     "current_fill": rc[k]["fill_rate"], "candidate_fill": cc[k]["fill_rate"]})
    ans.append({"case": case, "supply": sup, "premium_usd": spec["premium_usd"],
                "current_allocation": ref, "candidate_allocation": r["allocation"],
                "current_order_gap": int(chk_r["total_gap"]), "candidate_order_gap": int(chk_c["total_gap"])})

b, e = results["baseline"], results["expedite"]
expedite_economics = {
    "premium_usd": S["cases"]["expedite"]["premium_usd"], "extra_units": e["spec"]["supply"] - b["spec"]["supply"],
    "candidate_gap_reduction_units": b["replay_candidate"]["total_gap"] - e["replay_candidate"]["total_gap"],
    "current_rule_gap_reduction_units": b["replay_current"]["total_gap"] - e["replay_current"]["total_gap"],
    "note": "Fee hypothetical, not a quote; no value-of-service supplied, so whether USD 40 is worth it is a human decision."}
expedite_economics["usd_per_gap_unit_closed_candidate"] = round(expedite_economics["premium_usd"] / expedite_economics["candidate_gap_reduction_units"], 2)
expedite_economics["usd_per_gap_unit_closed_current_rule"] = round(expedite_economics["premium_usd"] / expedite_economics["current_rule_gap_reduction_units"], 2)

pd.DataFrame(rows).to_csv(OUT / "q5_scenarios.csv", index=False)
(OUT / "q5_scenarios.json").write_text(json.dumps({"backend": BACKEND, "fixed_inputs": {"stock": "scenario.json sites[].stock",
    "orders_due": "scenario.json sites[].orders_due", "rules": "same MILP P1-P3 and same equal-share remainder rule for every case"},
    "cases": results, "expedite_economics": expedite_economics, "label": "PROPOSED_FOR_REVIEW"}, indent=2))
(RUN / "answers" / "q5.json").write_text(json.dumps(ans, indent=2))
print(pd.DataFrame(rows).to_string(index=False))
for c, v in results.items():
    print(c, "P1 alternatives:", v["bruteforce"]["n_opt_p1"], "after P2:", v["bruteforce"]["alternatives_after_p2"],
          "max gap cur/cand", v["max_site_gap_current"], v["max_site_gap_candidate"], "surplus", v["surplus_current"], v["surplus_candidate"])
print(json.dumps(ans, indent=1)); print(expedite_economics)
