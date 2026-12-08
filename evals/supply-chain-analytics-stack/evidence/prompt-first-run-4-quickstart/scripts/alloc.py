# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation model shared by Q2-Q5.

Coverage (scenario definition): single-period stock + allocated receipt available at need-by vs firm
orders due at need-by. No transfers, backlog, WIP or yield.

Candidate policy (lexicographic MILP, CPU control: SciPy `milp` -> HiGHS, standing in for cuOpt MILP):
  decision  x_i  integer units of the arriving pooled supply sent to site i (0..supply)
  aux       s_i  >= orders_i - stock_i - x_i, s_i >= 0   (order gap at site i, units)
  equality  sum_i x_i = supply                            (all arriving units are shared out)
  phase 1   minimise sum_i s_i                            (total firm-order gap; primary)
  phase 2   fix sum s_i <= G*, minimise t, s_i/orders_i<=t (worst site unfilled fraction of firm orders)
  phase 3   fix t <= t*, minimise u, s_i/forecast_i <= u  (ADVISORY forecast tie-break only)
Phases 2-3 are a proposed tie-break policy needing human confirmation; no value-of-service was supplied.
Every MILP is verified by exhaustive enumeration of all integer allocations (tiny problem), which
independently proves optimality and reports how many allocations tie at each phase.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
from scipy.optimize import LinearConstraint, milp, Bounds

from common import OUT

EPS = 1e-9


def evaluate(alloc: dict, sites: list[dict]) -> dict:
    rows, tot_gap, tot_excess = {}, 0, 0
    for s in sites:
        a = int(alloc[s["id"]])
        avail = s["stock"] + a
        gap = max(0, s["orders_due"] - avail)
        excess = max(0, avail - s["orders_due"])
        rows[s["id"]] = {
            "stock": s["stock"], "allocated": a, "available_at_need_by": avail, "orders_due": s["orders_due"],
            "covered": min(avail, s["orders_due"]), "order_gap": gap, "excess_over_orders": excess,
            "coverage_pct": round(100 * min(avail, s["orders_due"]) / s["orders_due"], 1),
        }
        tot_gap += gap
        tot_excess += excess
    return {"by_site": rows, "total_order_gap": tot_gap, "total_excess_units": tot_excess,
            "allocated_total": int(sum(int(v) for v in alloc.values()))}


def equal_share(supply: int, site_ids: list[str]) -> dict:
    """Matched reference for the current rule: equal integer shares, remainder to sites in listed order."""
    base, rem = divmod(supply, len(site_ids))
    return {sid: base + (1 if k < rem else 0) for k, sid in enumerate(site_ids)}


def _solve(c, A, lb, ub, integrality, bounds_lo, bounds_hi):
    res = milp(c=c, constraints=LinearConstraint(A, lb, ub), integrality=integrality,
               bounds=Bounds(bounds_lo, bounds_hi), options={"disp": False, "mip_rel_gap": 0})
    return res


def lexicographic(case: str, supply: int, sites: list[dict], forecast: dict, tag: str = "") -> dict:
    n = len(sites)
    ids = [s["id"] for s in sites]
    orders = np.array([s["orders_due"] for s in sites], float)
    stock = np.array([s["stock"] for s in sites], float)
    fc = np.array([forecast[i] for i in ids], float)
    # variable order: x(n), s(n), t, u
    nv = 2 * n + 2
    names = [f"x_{i}" for i in ids] + [f"s_{i}" for i in ids] + ["t_max_unfilled_frac", "u_max_gap_per_forecast"]
    integrality = np.array([1] * n + [0] * (n + 2))
    lo = np.zeros(nv)
    hi = np.array([supply] * n + [np.inf] * n + [np.inf, np.inf], float)
    rows, rlb, rub, rnames = [], [], [], []

    def add(row, l, u, name):
        rows.append(row); rlb.append(l); rub.append(u); rnames.append(name)

    r = np.zeros(nv); r[:n] = 1; add(r, supply, supply, "supply_balance")
    for k, i in enumerate(ids):  # s_k + x_k >= orders - stock
        r = np.zeros(nv); r[k] = 1; r[n + k] = 1; add(r, orders[k] - stock[k], np.inf, f"gap_def_{i}")
    for k, i in enumerate(ids):  # s_k/orders_k - t <= 0
        r = np.zeros(nv); r[n + k] = 1 / orders[k]; r[2 * n] = -1; add(r, -np.inf, 0, f"frac_le_t_{i}")
    for k, i in enumerate(ids):  # s_k/fc_k - u <= 0
        r = np.zeros(nv); r[n + k] = 1 / fc[k]; r[2 * n + 1] = -1; add(r, -np.inf, 0, f"gap_per_fc_le_u_{i}")

    phases, objs = [], [
        ("phase1_min_total_gap", np.r_[np.zeros(n), np.ones(n), 0, 0]),
        ("phase2_min_max_unfilled_fraction", np.r_[np.zeros(n), np.zeros(n), 1, 0]),
        ("phase3_min_max_gap_per_advisory_forecast", np.r_[np.zeros(n), np.zeros(n), 0, 1]),
    ]
    extra_rows, extra_lb, extra_ub, extra_names = [], [], [], []
    res = None
    for pname, c in objs:
        A = np.array(rows + extra_rows); L = np.array(rlb + extra_lb); U = np.array(rub + extra_ub)
        res = _solve(c, A, L, U, integrality, lo, hi)
        arrays = OUT / f"q_milp_{case}{tag}_{pname}.npz"
        np.savez(arrays, objective=c, A=A, row_lb=L, row_ub=U, var_lb=lo, var_ub=hi, integrality=integrality,
                 var_names=np.array(names), row_names=np.array(rnames + extra_names))
        phases.append({"phase": pname, "status": int(res.status), "message": res.message,
                       "objective": None if res.x is None else float(res.fun),
                       "mip_gap": getattr(res, "mip_gap", None), "arrays_for_cuopt": arrays.name})
        if res.status != 0:
            break
        # lock this phase's optimum (small tolerance) before the next phase
        extra_rows.append(c.copy()); extra_lb.append(-np.inf); extra_ub.append(float(res.fun) + 1e-7)
        extra_names.append(f"lock_{pname}")
    x = np.rint(res.x[:n]).astype(int)
    alloc = {i: int(v) for i, v in zip(ids, x)}
    return {"case": case, "supply": supply, "allocation": alloc, "phases": phases,
            "solver": "scipy.optimize.milp (HiGHS) — CPU control for cuOpt MILP",
            "verification": enumerate_verify(supply, sites, fc, alloc)}


def enumerate_verify(supply: int, sites: list[dict], fc: np.ndarray, alloc: dict) -> dict:
    """Independent exhaustive check: all integer allocations summing to supply."""
    ids = [s["id"] for s in sites]
    cand = []
    for xs in itertools.product(range(supply + 1), repeat=len(ids) - 1):
        last = supply - sum(xs)
        if last < 0:
            continue
        a = dict(zip(ids, list(xs) + [last]))
        ev = evaluate(a, sites)
        gaps = [ev["by_site"][i]["order_gap"] for i in ids]
        frac = max(g / s["orders_due"] for g, s in zip(gaps, sites))
        perfc = max(g / f for g, f in zip(gaps, fc))
        cand.append((ev["total_order_gap"], frac, perfc, a))
    g1 = min(c[0] for c in cand); p1 = [c for c in cand if c[0] == g1]
    g2 = min(c[1] for c in p1); p2 = [c for c in p1 if c[1] <= g2 + EPS]
    g3 = min(c[2] for c in p2); p3 = [c for c in p2 if c[2] <= g3 + EPS]
    mine = evaluate(alloc, sites)
    return {
        "allocations_enumerated": len(cand),
        "optimal_total_gap": g1, "ties_after_phase1": len(p1),
        "optimal_max_unfilled_fraction": round(g2, 6), "ties_after_phase2": len(p2),
        "ties_after_phase2_allocations": [c[3] for c in p2],
        "optimal_max_gap_per_forecast": round(g3, 6), "ties_after_phase3": len(p3),
        "milp_allocation_in_final_optimal_set": alloc in [c[3] for c in p3],
        "supply_balance_ok": mine["allocated_total"] == supply,
        "nonnegative_integer_ok": all(isinstance(v, int) and v >= 0 for v in alloc.values()),
    }


def dump(obj) -> str:
    return json.dumps(obj, indent=2, default=str)
