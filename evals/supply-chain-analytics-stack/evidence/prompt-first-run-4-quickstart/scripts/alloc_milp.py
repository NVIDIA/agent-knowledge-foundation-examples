# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate allocation MILP (lexicographic, sequential solves) - CPU control via SciPy milp (HiGHS).
cuOpt is not installed and there is no GPU: this is a CPU analog. Arrays for every phase are saved to
outputs/milp/<tag>_phase<N>.json in a solver-neutral form (c, A, lb/ub rows, var bounds, integrality,
names, sense=minimize) so the same model can be rebuilt with cuOpt's Problem API.

Decision: x_k = integer units of the pooled new supply allocated to site k (stock is separate, fixed).
Hard constraints: sum_k x_k <= supply; x_k >= 0 integer; gap_k >= demand_k - stock_k - x_k; gap_k >= 0.
Objectives (priority order; phases 2-3 are review assumptions, not approved policy):
  P1 minimize total firm-order gap  sum_k gap_k
  P2 minimize the largest relative gap  z >= gap_k / demand_k   (spread unavoidable shortage)
  P3 tie-break: minimize L1 change vs the matched equal-share reference  sum_k |x_k - ref_k|
"""
import itertools, json
import numpy as np
import scipy
from scipy.optimize import milp, LinearConstraint, Bounds
from common import SITES, STOCK, OUT

BACKEND = f"scipy {scipy.__version__} optimize.milp (HiGHS) on CPU - CPU control/analog for cuOpt; cuOpt did not run"
TOL = 1e-6


def _solve(c, A, lo, hi, lb, ub, integ, names, tag, phase):
    (OUT / "milp").mkdir(exist_ok=True)
    (OUT / "milp" / f"{tag}_phase{phase}.json").write_text(json.dumps({
        "sense": "minimize", "variables": names, "objective": c.tolist(), "A": A.tolist(),
        "row_lower": [None if np.isinf(v) else v for v in lo.tolist()],
        "row_upper": [None if np.isinf(v) else v for v in hi.tolist()],
        "var_lower": lb.tolist(), "var_upper": [None if np.isinf(v) else v for v in ub.tolist()],
        "integrality": integ.tolist(), "note": "integrality 1 = integer, 0 = continuous"}, indent=1))
    r = milp(c, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(lb, ub), integrality=integ,
             options={"disp": False, "mip_rel_gap": 0})
    return r


def solve(tag, supply, demand, ref):
    n = len(SITES)
    # variable order: x[0..n-1], gap[0..n-1], z, dpos[0..n-1], dneg[0..n-1]
    names = [f"x_{k}" for k in SITES] + [f"gap_{k}" for k in SITES] + ["z_max_rel_gap"] + \
            [f"dpos_{k}" for k in SITES] + [f"dneg_{k}" for k in SITES]
    N = len(names); X, G, Z, DP, DN = 0, n, 2 * n, 2 * n + 1, 3 * n + 1
    rows, lo, hi = [], [], []
    def add(coef, l, h): rows.append(coef); lo.append(l); hi.append(h)
    r = np.zeros(N); r[X:X + n] = 1; add(r, -np.inf, supply)                       # supply
    for i, k in enumerate(SITES):
        r = np.zeros(N); r[X + i] = 1; r[G + i] = 1; add(r, demand[k] - STOCK[k], np.inf)   # gap >= d - s - x
        r = np.zeros(N); r[G + i] = 1.0 / demand[k]; r[Z] = -1; add(r, -np.inf, 0)          # gap/d <= z
        r = np.zeros(N); r[X + i] = 1; r[DP + i] = -1; r[DN + i] = 1; add(r, ref[k], ref[k]) # x - ref = dp - dn
    A = np.array(rows); lo = np.array(lo, float); hi = np.array(hi, float)
    lb = np.zeros(N); ub = np.full(N, np.inf); ub[X:X + n] = supply
    integ = np.zeros(N); integ[X:X + n] = 1
    phases, A_cur, lo_cur, hi_cur = [], A, lo, hi
    objs = []
    c1 = np.zeros(N); c1[G:G + n] = 1; objs.append(("P1_total_gap", c1))
    c2 = np.zeros(N); c2[Z] = 1; objs.append(("P2_max_relative_gap", c2))
    c3 = np.zeros(N); c3[DP:DP + n] = 1; c3[DN:DN + n] = 1; objs.append(("P3_L1_change_vs_reference", c3))
    for p, (nm, c) in enumerate(objs, 1):
        res = _solve(c, A_cur, lo_cur, hi_cur, lb, ub, integ, names, tag, p)
        phases.append({"phase": p, "objective": nm, "status_code": int(res.status), "status": res.message,
                       "success": bool(res.success), "objective_value": None if res.x is None else float(res.fun)})
        if not res.success:
            return {"tag": tag, "backend": BACKEND, "phases": phases, "status": "FAILED"}
        A_cur = np.vstack([A_cur, c]); lo_cur = np.append(lo_cur, -np.inf); hi_cur = np.append(hi_cur, res.fun + TOL)
        sol = res.x
    alloc = {k: int(round(sol[X + i])) for i, k in enumerate(SITES)}
    return {"tag": tag, "backend": BACKEND, "phases": phases, "status": "OPTIMAL_ALL_PHASES",
            "allocation": alloc, "solution_vector": dict(zip(names, map(float, sol)))}


def brute_force(supply, demand, ref):
    """Independent exhaustive check over all integer allocations with sum <= supply."""
    cand = []
    for x in itertools.product(range(supply + 1), repeat=len(SITES)):
        if sum(x) > supply: continue
        a = dict(zip(SITES, x))
        gaps = {k: max(demand[k] - STOCK[k] - a[k], 0) for k in SITES}
        cand.append((sum(gaps.values()), max(gaps[k] / demand[k] for k in SITES),
                     sum(abs(a[k] - ref[k]) for k in SITES), a))
    p1 = min(c[0] for c in cand); s1 = [c for c in cand if c[0] == p1]
    p2 = min(c[1] for c in s1); s2 = [c for c in s1 if abs(c[1] - p2) < 1e-9]
    p3 = min(c[2] for c in s2); s3 = [c for c in s2 if c[2] == p3]
    return {"enumerated": len(cand), "p1_opt": p1, "n_opt_p1": len(s1), "p2_opt": p2, "n_opt_p2": len(s2),
            "alternatives_after_p2": [c[3] for c in s2], "p3_opt": p3, "n_opt_p3": len(s3),
            "alternatives_after_p3": [c[3] for c in s3]}


def verify(alloc, supply, demand):
    """Independent feasibility replay of a returned allocation."""
    return {"integer_nonneg": all(isinstance(v, int) and v >= 0 for v in alloc.values()),
            "within_supply": sum(alloc.values()) <= supply, "units_allocated": sum(alloc.values()),
            "keys_match_sites": sorted(alloc) == sorted(SITES),
            "total_gap": sum(max(demand[k] - STOCK[k] - alloc[k], 0) for k in SITES)}
