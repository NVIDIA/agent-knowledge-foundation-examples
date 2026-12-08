# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate allocation: lexicographic MILP solved with SciPy HiGHS (CPU analog of cuOpt).

Policy (PROPOSED for review -- not an approved business rule; scenario supplies no
value-of-service or site priorities):
  Stage 1  maximize firm orders covered  (= minimize total firm-order gap)          [primary]
  Stage 2  maximize the minimum site coverage ratio covered_i / orders_due_i        [equity tie-break]
  Stage 3  maximize the minimum advisory-forecast coverage ratio                    [forecast tie-break only]
  Stage 4  deterministic tie-break: minimize sum(rank_i * x_i)  (rank = scenario site order)
Each stage fixes the previous stage optimum (tolerance 1e-9). Every stage is written to
outputs/formulations/<case>_<forecast>_stageK.json as explicit arrays (c, A, bl, bu, lb, ub,
integrality) so the same model can be handed to cuOpt. An exhaustive enumeration over all
integer allocations independently verifies feasibility, optimality and tie counts.

Decision variables per site i: x_i (integer items allocated), cov_i (integer firm orders covered),
fc_i (continuous forecast units covered); plus scalars z (min order coverage), w (min forecast coverage).
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp

from common import OUT

BACKEND = f"scipy.optimize.milp / HiGHS (SciPy {scipy.__version__}; CPU analog of cuOpt MILP)"
FORM_DIR = OUT / "formulations"
FORM_DIR.mkdir(exist_ok=True)
TOL = 1e-9


def _solve(c, A, bl, bu, lb, ub, integ, names, tag, sense_note):
    res = milp(c=c, constraints=LinearConstraint(A, bl, bu), bounds=Bounds(lb, ub), integrality=integ,
               options={"disp": False, "mip_rel_gap": 0.0})
    rec = {"tag": tag, "backend": BACKEND, "objective_sense": "minimize c@v (" + sense_note + ")",
           "variables": names, "c": c.tolist(), "A": A.tolist(), "bl": bl.tolist(), "bu": bu.tolist(),
           "lb": lb.tolist(), "ub": ub.tolist(), "integrality": integ.tolist(),
           "status_code": int(res.status), "status_message": res.message,
           "objective": None if res.x is None else float(res.fun),
           "solution": None if res.x is None else res.x.tolist(),
           "mip_gap": getattr(res, "mip_gap", None)}
    (FORM_DIR / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    if res.status != 0:
        raise RuntimeError(f"{tag}: solver status {res.status} {res.message}")
    return res, rec


def solve_case(sites, supply, forecast, case_tag):
    ids = [s["id"] for s in sites]
    n = len(ids)
    stock = np.array([s["stock"] for s in sites], float)
    orders = np.array([s["orders_due"] for s in sites], float)
    fcst = np.array([forecast[i] for i in ids], float)
    # variable layout: x[0:n], cov[n:2n], fc[2n:3n], z, w
    nv = 3 * n + 2
    X, C, F, Z, W = 0, n, 2 * n, 3 * n, 3 * n + 1
    names = [f"x[{i}]" for i in ids] + [f"cov[{i}]" for i in ids] + [f"fc[{i}]" for i in ids] + ["z", "w"]
    lb = np.zeros(nv)
    ub = np.concatenate([np.full(n, supply), orders, fcst, [1.0, 1.0]])
    integ = np.array([1] * (2 * n) + [0] * n + [0, 0])
    rows, bl, bu = [], [], []

    def add(row, lo, hi):
        rows.append(row); bl.append(lo); bu.append(hi)

    r = np.zeros(nv); r[X:X + n] = 1; add(r, -np.inf, supply)                      # supply
    for k in range(n):
        r = np.zeros(nv); r[C + k] = 1; r[X + k] = -1; add(r, -np.inf, stock[k])   # cov <= stock + x
        r = np.zeros(nv); r[F + k] = 1; r[X + k] = -1; add(r, -np.inf, stock[k])   # fc  <= stock + x
        r = np.zeros(nv); r[Z] = orders[k]; r[C + k] = -1; add(r, -np.inf, 0.0)    # z*orders <= cov
        r = np.zeros(nv); r[W] = fcst[k]; r[F + k] = -1; add(r, -np.inf, 0.0)      # w*fcst  <= fc
    stages = []
    objectives = [
        ("stage1_max_orders_covered", np.r_[np.zeros(n), -np.ones(n), np.zeros(n), 0, 0]),
        ("stage2_max_min_order_coverage", np.r_[np.zeros(3 * n), -1, 0]),
        ("stage3_max_min_forecast_coverage", np.r_[np.zeros(3 * n), 0, -1]),
        ("stage4_deterministic_tiebreak", np.r_[np.arange(1, n + 1, dtype=float), np.zeros(2 * n), 0, 0]),
    ]
    for tag, c in objectives:
        A = np.array(rows); res, rec = _solve(c, A, np.array(bl), np.array(bu), lb, ub, integ, names,
                                              f"{case_tag}_{tag}", tag)
        stages.append({"stage": tag, "status": rec["status_message"], "objective": rec["objective"]})
        # lock this stage's optimum before the next
        add(c.copy(), -np.inf, float(res.fun) + TOL)
    x = np.rint(res.x[X:X + n]).astype(int)
    alloc = {i: int(v) for i, v in zip(ids, x)}
    return alloc, stages


def enumerate_check(sites, supply, forecast, alloc):
    """Independent exhaustive verifier over every integer allocation with sum <= supply."""
    ids = [s["id"] for s in sites]
    stock = {s["id"]: s["stock"] for s in sites}; orders = {s["id"]: s["orders_due"] for s in sites}
    best, keys = None, []
    for xs in itertools.product(range(supply + 1), repeat=len(ids)):
        if sum(xs) > supply:
            continue
        a = dict(zip(ids, xs))
        cov = {i: min(orders[i], stock[i] + a[i]) for i in ids}
        k1 = sum(cov.values())
        k2 = min(cov[i] / orders[i] for i in ids)
        k3 = min(min(forecast[i], stock[i] + a[i]) / forecast[i] for i in ids)
        keys.append((a, k1, k2, k3))
    m1 = max(k[1] for k in keys); s1 = [k for k in keys if k[1] == m1]
    m2 = max(k[2] for k in s1); s2 = [k for k in s1 if abs(k[2] - m2) <= TOL]
    m3 = max(k[3] for k in s2); s3 = [k for k in s2 if abs(k[3] - m3) <= TOL]
    chosen = next(k for k in keys if k[0] == alloc)
    return {
        "candidates_enumerated": len(keys),
        "stage1_optimal_orders_covered": m1, "stage1_tied_allocations": len(s1),
        "stage2_optimal_min_order_coverage": m2, "stage2_tied_allocations": len(s2),
        "stage2_ties": [k[0] for k in s2] if len(s2) <= 10 else "many",
        "stage3_optimal_min_forecast_coverage": m3, "stage3_tied_allocations": len(s3),
        "stage3_ties": [k[0] for k in s3] if len(s3) <= 10 else "many",
        "milp_matches_enumeration": chosen[1] == m1 and abs(chosen[2] - m2) <= TOL and abs(chosen[3] - m3) <= TOL,
        "feasible": sum(alloc.values()) <= supply and all(v >= 0 for v in alloc.values()),
    }
