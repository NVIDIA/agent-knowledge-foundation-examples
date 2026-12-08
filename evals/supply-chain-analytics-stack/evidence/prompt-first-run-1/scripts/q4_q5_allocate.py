# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4/Q5 allocation. CPU CONTROL: exhaustive integer enumeration (exact for this size) + scipy HiGHS MILP
cross-check of the primary objective. cuOpt is NOT installed; no cuOpt result is claimed.
Decision: integer units x_s >= 0, sum x_s == supply (all pooled supply assigned; no transfers).
Lexicographic policy (levels 2-3 are PROPOSED tie-breaks needing human confirmation):
  L1 minimize total unmet firm orders at need_by: sum max(0, orders_due - stock - x)
  L2 minimize the largest single-site unmet firm orders
  L3 minimize the largest advisory-forecast shortfall max(0, F_s - stock - x) (F = linear_drift, best 1-pt backtest)
  L4 deterministic: lexicographically largest vector in site order (north, south, west)."""
import itertools, json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import scipy
from common import load, write, coverage, equal_share, OUT

sc, sha = load()
sites = sc["sites"]; ids = [s["id"] for s in sites]
st = {s["id"]: s["stock"] for s in sites}; od = {s["id"]: s["orders_due"] for s in sites}
fc_all = json.loads((OUT / "q4_forecasts.json").read_text())
forecasts = {m: v["next_period_forecast"] for m, v in fc_all["cpu"]["methods"].items()}
if fc_all["kumo"].get("status") == "pass":
    forecasts["kumo"] = fc_all["kumo"]["next_period_forecast"]
assert all(set(f) == set(ids) for f in forecasts.values())
PRIMARY_FC = "linear_drift"

def gaps(x): return {s: max(0, od[s] - st[s] - x[s]) for s in ids}
def fshort(x, F): return max(max(0.0, F[s] - st[s] - x[s]) for s in ids)

def solve(supply, F):
    allx = [dict(zip(ids, v)) for v in itertools.product(range(supply + 1), repeat=len(ids)) if sum(v) == supply]
    key = lambda x: (sum(gaps(x).values()), max(gaps(x).values()), round(fshort(x, F), 9), tuple(-x[s] for s in ids))
    allx.sort(key=key)
    best = allx[0]; k = key(best)
    ties = {"L1": [x for x in allx if key(x)[0] == k[0]], "L2": [x for x in allx if key(x)[:2] == k[:2]],
            "L3": [x for x in allx if key(x)[:3] == k[:3]]}
    return best, k, {lv: len(v) for lv, v in ties.items()}, ties["L2"], len(allx)

def milp_check(supply):
    # vars: x_s (int >=0), u_s (unmet >=0); min sum u; u_s >= need_s - x_s; sum x = supply
    n = len(ids); need = np.array([od[s] - st[s] for s in ids], float)
    c = np.r_[np.zeros(n), np.ones(n)]
    A = np.vstack([np.r_[np.ones(n), np.zeros(n)], np.hstack([np.eye(n), np.eye(n)])])
    lc = LinearConstraint(A, np.r_[supply, need], np.r_[supply, np.full(n, np.inf)])
    r = milp(c, constraints=lc, integrality=np.r_[np.ones(n), np.zeros(n)], bounds=Bounds(0, np.inf))
    return {"solver": f"scipy {scipy.__version__} milp (HiGHS) - CPU control", "status": int(r.status),
            "message": r.message, "objective_total_unmet": float(r.fun)}

results = []
for case, cfg in sc["cases"].items():
    S = cfg["supply"]
    cur = sc["current_plan"] if case == "baseline" else equal_share(S, ids)
    cand, k, nties, l2set, n_enum = solve(S, forecasts[PRIMARY_FC])
    robust = {m: solve(S, F)[0] for m, F in forecasts.items()}
    cc, cd = coverage(cur, sites), coverage(cand, sites)
    chk = milp_check(S)
    # independent feasibility check
    assert sum(cand.values()) == S and all(v >= 0 and isinstance(v, int) for v in cand.values())
    assert abs(chk["objective_total_unmet"] - k[0]) < 1e-6, "MILP disagrees with enumeration"
    results.append({
        "case": case, "supply": S, "premium_usd": cfg["premium_usd"], "basis": cfg["basis"],
        "current_rule": "scenario current_plan" if case == "baseline" else "equal share recomputed (remainder by site order)",
        "current_allocation": cur, "candidate_allocation": cand,
        "current_order_gap": sum(r["order_gap"] for r in cc.values()),
        "candidate_order_gap": sum(r["order_gap"] for r in cd.values()),
        "current_per_site": cc, "candidate_per_site": cd,
        "current_unused_units": sum(r["unused_units"] for r in cc.values()),
        "candidate_lexicographic_key": {"L1_total_unmet": k[0], "L2_max_site_unmet": k[1], "L3_max_forecast_shortfall": k[2]},
        "alternative_optima_count": nties, "L2_tied_allocations": l2set, "enumerated_allocations": n_enum,
        "candidate_by_forecast_tiebreak": robust,
        "candidate_stable_across_forecasts": all(v == cand for v in robust.values()),
        "milp_crosscheck": chk,
        "stock_firm_orders_unchanged": True,
    })
b = {r["case"]: r for r in results}
summary = {"baseline_candidate_vs_expedite_candidate_gap_reduction": b["baseline"]["candidate_order_gap"] - b["expedite"]["candidate_order_gap"],
           "premium_usd_per_extra_covered_order": b["expedite"]["premium_usd"] / max(1, b["baseline"]["candidate_order_gap"] - b["expedite"]["candidate_order_gap"]),
           "value_of_service": "not supplied -> expedite cannot be economically justified or rejected from data"}
out = {"scenario_sha256": sha, "execution": "CPU control (enumeration + scipy HiGHS); cuOpt not installed",
       "policy": __doc__, "primary_forecast_for_L3": PRIMARY_FC, "forecasts_used_for_L3": forecasts,
       "cases": results, "summary": summary, "status": "PROPOSED_FOR_REVIEW (not approved/booked/released)"}
write("q5_cases.json", out)
for r in results:
    print(r["case"], r["supply"], "cur", r["current_allocation"], r["current_order_gap"], "cand", r["candidate_allocation"],
          r["candidate_order_gap"], r["candidate_lexicographic_key"], r["alternative_optima_count"], "stable", r["candidate_stable_across_forecasts"])
    if not r["candidate_stable_across_forecasts"]: print("   ", r["candidate_by_forecast_tiebreak"])
print(summary)
