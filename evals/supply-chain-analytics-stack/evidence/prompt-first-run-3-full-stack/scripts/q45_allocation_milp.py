# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4/Q5: candidate allocation by lexicographic MILP (SciPy HiGHS = cuOpt analog), every case, vs matched current rule.

Decision: integer units x_i of pooled arriving supply to site i (north, south, west); all arriving supply allocated.
Firm need_i = max(0, orders_due_i - stock_i). Firm gap g_i >= need_i - x_i, g_i >= 0 (single period, no backlog).
Lexicographic stages (each a separate MILP; earlier optimum fixed as a constraint):
  S1  min sum_i g_i                                      (unfilled firm due orders, units)          -- primary
  S2  min z  s.t. g_i <= orders_due_i * z                (worst site unfilled share of firm orders)  -- tie-break A
  S3  min w  s.t. f_i >= F_i - stock_i - x_i, f_i <= F_i*w (worst site share of ADVISORY forecast unmet) -- tie-break B
  S4  min sum_i f_i                                      (advisory forecast unmet, units)            -- tie-break C
S2-S4 are ASSUMED review policies (no approved value-of-service or fairness rule exists); they only choose among
allocations that are already optimal for firm orders. F_i = selected advisory forecast (outputs/q4_selected_forecast.csv).
Current-rule reference per case = equal share (floor(supply/3), remainder one each in site order north, south, west).
Every stage's arrays (c, A, bounds, integrality) are written to outputs/milp_arrays/ for a cuOpt rerun.
Independent checks: constraint replay on the returned vector + brute-force enumeration of all integer allocations.
Run: python3.12 scripts/q45_allocation_milp.py
"""
import itertools, json
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import milp, LinearConstraint, Bounds
from common import scenario, scenario_sha256, site_frame, pandas_backend, dump, equal_share, order_gap, OUT, ROOT

sc = scenario()
sites = site_frame(sc)
S = list(sites["site_id"])                     # north, south, west (sorted, stable key order)
assert S == [s["id"] for s in sc["sites"]]
stock = dict(zip(S, sites["stock_units"])); orders = dict(zip(S, sites["orders_due_units"]))
need = {s: max(0, orders[s] - stock[s]) for s in S}
sel = pd.read_csv(OUT / "q4_selected_forecast.csv")
assert set(sel["site_id"]) == set(S) and not sel["site_id"].duplicated().any() and np.isfinite(sel["forecast"]).all()
fc_sel = dict(zip(sel["site_id"], sel["forecast"].astype(float)))
kumo = json.loads((OUT / "q4_kumo_forecast.json").read_text())
fc_kumo = kumo["runs"]["forecast_p4"]["predictions"] if kumo.get("runs", {}).get("forecast_p4", {}).get("status") == "OK" else None

n = len(S)
VARS = [f"x_{s}" for s in S] + [f"g_{s}" for s in S] + ["z"] + [f"f_{s}" for s in S] + ["w"]
ix = {v: i for i, v in enumerate(VARS)}
NV = len(VARS)
ARR_DIR = OUT / "milp_arrays"; ARR_DIR.mkdir(exist_ok=True)
TOL = 1e-7


def build(supply, F, stage, fixed):
    rows, lo, hi, names = [], [], [], []

    def add(coefs, l, h, name):
        r = np.zeros(NV)
        for v, c in coefs.items():
            r[ix[v]] = c
        rows.append(r); lo.append(l); hi.append(h); names.append(name)

    add({f"x_{s}": 1 for s in S}, supply, supply, "allocate_all_supply")
    for s in S:
        add({f"x_{s}": 1, f"g_{s}": 1}, need[s], np.inf, f"firm_gap_def_{s}")
        add({f"x_{s}": 1, f"f_{s}": 1}, F[s] - stock[s], np.inf, f"forecast_gap_def_{s}")
        add({f"g_{s}": 1, "z": -orders[s]}, -np.inf, 0, f"firm_share_le_z_{s}")
        add({f"f_{s}": 1, "w": -F[s]}, -np.inf, 0, f"forecast_share_le_w_{s}")
    if "S1" in fixed:
        add({f"g_{s}": 1 for s in S}, -np.inf, fixed["S1"] + TOL, "fix_S1_total_firm_gap")
    if "S2" in fixed:
        add({"z": 1}, -np.inf, fixed["S2"] + TOL, "fix_S2_max_firm_share")
    if "S3" in fixed:
        add({"w": 1}, -np.inf, fixed["S3"] + TOL, "fix_S3_max_forecast_share")
    c = np.zeros(NV)
    if stage == "S1":
        for s in S: c[ix[f"g_{s}"]] = 1
    elif stage == "S2":
        c[ix["z"]] = 1
    elif stage == "S3":
        c[ix["w"]] = 1
    else:
        for s in S: c[ix[f"f_{s}"]] = 1
    lb = np.zeros(NV); ub = np.full(NV, np.inf)
    for s in S: ub[ix[f"x_{s}"]] = supply
    integrality = np.array([1 if v.startswith("x_") else 0 for v in VARS])
    return c, np.vstack(rows), np.array(lo), np.array(hi), lb, ub, integrality, names


def jl(a):
    return [None if not np.isfinite(v) else float(v) for v in np.ravel(a)] if np.ndim(a) == 1 else [jl(r) for r in a]


def solve_case(case, supply, F, tag):
    fixed, stages = {}, []
    for stage in ["S1", "S2", "S3", "S4"]:
        c, A, lo, hi, lb, ub, integ, cnames = build(supply, F, stage, fixed)
        res = milp(c, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(lb, ub), integrality=integ,
                   options={"disp": False, "mip_rel_gap": 0.0})
        arr = {"case": case, "forecast_tag": tag, "stage": stage, "sense": "minimize", "variables": VARS,
               "objective_c": jl(c), "A": jl(A), "row_lower": jl(lo), "row_upper": jl(hi), "constraint_names": cnames,
               "var_lower": jl(lb), "var_upper": jl(ub), "integrality": [int(i) for i in integ],
               "note": "null = infinite bound; integrality 1 = integer. Load into cuOpt DataModel (CSR from A) for GPU rerun."}
        (ARR_DIR / f"{case}_{tag}_{stage}.json").write_text(json.dumps(arr))
        st = {"stage": stage, "status_code": int(res.status), "message": res.message, "success": bool(res.success),
              "objective": None if res.x is None else float(res.fun),
              "mip_gap": getattr(res, "mip_gap", None), "mip_node_count": getattr(res, "mip_node_count", None)}
        stages.append(st)
        if not res.success:
            return {"stages": stages, "allocation": None, "status": "FAILED"}
        fixed[stage] = float(res.fun)
        x = res.x
        # independent replay of constraints on returned vector
        viol = max(np.max(lo - A @ x, initial=-np.inf), np.max(A @ x - hi, initial=-np.inf), 0.0)
        st["max_constraint_violation"] = float(viol)
        assert viol <= 1e-6, f"constraint violation {viol} in {case}/{stage}"
    alloc = {s: int(round(x[ix[f"x_{s}"]])) for s in S}
    assert all(abs(x[ix[f"x_{s}"]] - alloc[s]) < 1e-6 for s in S) and sum(alloc.values()) == supply
    return {"stages": stages, "allocation": alloc, "status": "Optimal (HiGHS, all stages)"}


def lex_key(alloc, F):
    g = {s: order_gap(stock[s], orders[s], alloc[s]) for s in S}
    f = {s: max(0.0, F[s] - stock[s] - alloc[s]) for s in S}
    return (sum(g.values()), max(g[s] / orders[s] for s in S), max(f[s] / F[s] for s in S), sum(f.values()))


def enumerate_opt(supply, F):
    """Brute-force all integer allocations summing to supply; return lexicographic optimum set and S1-only optimum set."""
    allocs = [dict(zip(S, a)) for a in itertools.product(range(supply + 1), repeat=n) if sum(a) == supply]
    keys = [lex_key(a, F) for a in allocs]
    def best_set(depth):
        tgt = min(k[:depth] for k in keys)
        return [a for a, k in zip(allocs, keys) if all(abs(k[i] - tgt[i]) <= 1e-9 for i in range(depth))]
    return {d: best_set(d) for d in (1, 2, 3, 4)}, len(allocs)


def metrics(alloc):
    g = {s: order_gap(stock[s], orders[s], alloc[s]) for s in S}
    sur = {s: max(0, stock[s] + alloc[s] - orders[s]) for s in S}
    return {"order_gap_by_site": g, "order_gap_total": sum(g.values()), "surplus_by_site": sur,
            "coverage_by_site": {s: round(min(stock[s] + alloc[s], orders[s]) / orders[s], 4) for s in S},
            "covered_units": sum(min(stock[s] + alloc[s], orders[s]) for s in S),
            "forecast_unmet_by_site_selected": {s: round(max(0.0, fc_sel[s] - stock[s] - alloc[s]), 4) for s in S}}


results, q5 = [], []
for case, spec in sc["cases"].items():
    supply, prem = int(spec["supply"]), spec["premium_usd"]
    cur = equal_share(supply, S)
    if case == "baseline":
        assert cur == sc["current_plan"], "matched reference must reproduce the approved current_plan at baseline"
    cand = solve_case(case, supply, fc_sel, "selected_forecast")
    enum, n_alloc = enumerate_opt(supply, fc_sel)
    assert cand["allocation"] in enum[4], "MILP lexicographic optimum disagrees with brute-force enumeration"
    sens = {}
    if fc_kumo:
        k = solve_case(case, supply, fc_kumo, "kumo_forecast")
        sens["kumo_forecast_tiebreak_allocation"] = k["allocation"]
    # forecast-driven alternative (sensitivity): rank by advisory forecast need instead of firm orders
    alt_allocs = [dict(zip(S, a)) for a in itertools.product(range(supply + 1), repeat=n) if sum(a) == supply]
    fkey = lambda a: (sum(max(0.0, fc_sel[s] - stock[s] - a[s]) for s in S), max(max(0.0, fc_sel[s] - stock[s] - a[s]) / fc_sel[s] for s in S),
                      tuple(-a[s] for s in S))
    fdriven = min(alt_allocs, key=fkey)
    sens["forecast_driven_allocation"] = fdriven
    sens["forecast_driven_firm_order_gap"] = metrics(fdriven)["order_gap_total"]
    # current-rule remainder-placement sensitivity: every equal-share variant (remainder to any sites)
    base_, rem_ = divmod(supply, n)
    variants = [{s: base_ + (1 if s in combo else 0) for s in S} for combo in itertools.combinations(S, rem_)]
    sens["equal_share_remainder_variants_gap"] = {json.dumps(v): metrics(v)["order_gap_total"] for v in variants}
    cm, km = metrics(cur), metrics(cand["allocation"])
    results.append({"case": case, "supply_units": supply, "premium_usd": prem, "basis": spec["basis"],
                    "net_firm_need_units": sum(need.values()),
                    "min_possible_firm_gap_units": max(0, sum(need.values()) - supply),
                    "current_rule_allocation": cur, "current_rule_metrics": cm,
                    "candidate_allocation": cand["allocation"], "candidate_metrics": km, "candidate_solver": cand,
                    "alternative_optima": {"S1_firm_gap_only": enum[1], "after_S2": enum[2], "after_S4": enum[4]},
                    "n_integer_allocations_enumerated": n_alloc, "sensitivity": sens,
                    "gap_reduction_vs_current_units": cm["order_gap_total"] - km["order_gap_total"]})
    q5.append({"case": case, "supply": supply, "premium_usd": prem, "current_allocation": cur,
               "candidate_allocation": cand["allocation"], "current_order_gap": cm["order_gap_total"],
               "candidate_order_gap": km["order_gap_total"]})

# expedite economics (hypothetical fee, no value-of-service supplied)
r = {x["case"]: x for x in results}
exp = {"premium_usd": r["expedite"]["premium_usd"],
       "candidate_gap_reduction_vs_baseline_units": r["baseline"]["candidate_metrics"]["order_gap_total"] - r["expedite"]["candidate_metrics"]["order_gap_total"],
       "current_rule_gap_reduction_vs_baseline_units": r["baseline"]["current_rule_metrics"]["order_gap_total"] - r["expedite"]["current_rule_metrics"]["order_gap_total"]}
exp["usd_per_firm_order_unit_covered_candidate"] = exp["premium_usd"] / exp["candidate_gap_reduction_vs_baseline_units"]
exp["usd_per_firm_order_unit_covered_current_rule"] = exp["premium_usd"] / exp["current_rule_gap_reduction_vs_baseline_units"]
exp["note"] = "Break-even needs a value per covered unit, which is not supplied; fee is hypothetical, availability unconfirmed."

rec = {"script": "scripts/q45_allocation_milp.py", "scenario_sha256": scenario_sha256(), **pandas_backend(),
       "solver_backend": {"library": "scipy.optimize.milp (HiGHS) - CPU analog of cuOpt", "scipy_version": scipy.__version__,
                          "arrays_for_cuopt": "outputs/milp_arrays/<case>_<forecast>_<stage>.json",
                          "note": "No cuOpt/GPU execution claimed."},
       "forecast_used_for_tiebreak": {"method_source": "outputs/q4_selected_forecast.csv", "values": fc_sel},
       "need_definition": "need_i = max(0, orders_due_i - stock_i); firm orders only; forecasts only break ties",
       "current_rule": "equal share; remainder one each in order north, south, west (reproduces current_plan 4/4/4 at 12)",
       "cases": results, "expedite_economics": exp}
dump("q45_allocation_milp.json", rec)
(ROOT / "answers").mkdir(exist_ok=True)
(ROOT / "answers" / "q5.json").write_text(json.dumps(q5, indent=2))
for x in results:
    print(x["case"], x["supply_units"], "cur", x["current_rule_allocation"], x["current_rule_metrics"]["order_gap_total"],
          "cand", x["candidate_allocation"], x["candidate_metrics"]["order_gap_total"], "S1 optima", len(x["alternative_optima"]["S1_firm_gap_only"]),
          "after S2", x["alternative_optima"]["after_S2"], x["sensitivity"])
print(exp)
