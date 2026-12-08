# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lexicographic allocation MILP. SciPy milp (HiGHS) is a CPU control for cuOpt; arrays are saved for a cuOpt rerun.

Decision: x_i = integer units of pooled supply to site i (i in sorted site order).
Stage 1 (firm orders): minimise total firm-order gap  sum g_i,  g_i >= orders_i - stock_i - x_i, g_i >= 0, sum x <= S.
Stage 2 (policy assumption, needs review): with stage-1 total fixed, minimise z = max_i g_i / orders_i.
Stage 3 (advisory tie-break only): with stages 1-2 fixed, minimise w = max_i f_i / forecast_i,
         f_i >= forecast_i - stock_i - x_i. Forecasts never override firm-order stages.
Independent check: exhaustive enumeration of all integer allocations with sum x <= S.
"""
import itertools, json
import numpy as np
import scipy
from scipy.optimize import milp, LinearConstraint, Bounds

BACKEND_OPT = f"scipy {scipy.__version__} milp (HiGHS), CPU control for cuOpt"
TOL = 1e-6


def _solve(c, A, lb, ub, integrality, bounds_lo, bounds_hi):
    res = milp(c=c, constraints=LinearConstraint(A, lb, ub), integrality=integrality,
               bounds=Bounds(bounds_lo, bounds_hi), options={"disp": False})
    return res


def allocate(sites, stock, orders, supply, forecast=None, save_prefix=None, outdir=None):
    n = len(sites)
    stock = np.array([stock[s] for s in sites], float); orders = np.array([orders[s] for s in sites], float)
    fc = None if forecast is None else np.array([forecast[s] for s in sites], float)
    # variable layout: x(n) g(n) z f(n) w
    nv = 3 * n + 2
    ix = lambda i: i; ig = lambda i: n + i; iz = 2 * n; i_f = lambda i: 2 * n + 1 + i; iw = 3 * n + 1
    rows, lo, hi, names = [], [], [], []
    def add(coefs, l, h, name):
        r = np.zeros(nv)
        for k, v in coefs.items(): r[k] = v
        rows.append(r); lo.append(l); hi.append(h); names.append(name)
    add({ix(i): 1 for i in range(n)}, -np.inf, supply, "supply")
    for i in range(n):
        add({ix(i): 1, ig(i): 1}, orders[i] - stock[i], np.inf, f"firm_gap_def[{sites[i]}]")
        add({ig(i): 1 / orders[i], iz: -1}, -np.inf, 0, f"max_firm_gap_ratio[{sites[i]}]")
        if fc is not None:
            add({ix(i): 1, i_f(i): 1}, fc[i] - stock[i], np.inf, f"fcst_gap_def[{sites[i]}]")
            add({i_f(i): 1 / fc[i], iw: -1}, -np.inf, 0, f"max_fcst_gap_ratio[{sites[i]}]")
    integrality = np.array([1] * n + [0] * (2 * n + 2))
    blo = np.zeros(nv); bhi = np.full(nv, np.inf); bhi[:n] = supply
    if fc is None: bhi[2 * n + 1:] = 0
    stages, receipts = [], []
    objs = [("stage1_min_total_firm_gap", {ig(i): 1 for i in range(n)}),
            ("stage2_min_max_firm_gap_ratio", {iz: 1})]
    if fc is not None: objs.append(("stage3_min_max_advisory_forecast_gap_ratio", {iw: 1}))
    x = None
    for name, ob in objs:
        c = np.zeros(nv)
        for k, v in ob.items(): c[k] = v
        A = np.array(rows)
        res = _solve(c, A, np.array(lo), np.array(hi), integrality, blo, bhi)
        rec = {"stage": name, "status_code": int(res.status), "status": res.message,
               "objective": None if res.x is None else float(res.fun),
               "mip_gap": getattr(res, "mip_gap", None)}
        receipts.append(rec)
        if res.status != 0:
            raise RuntimeError(f"{name} not optimal: {res.message}")
        if save_prefix and outdir:
            np.savez(outdir / f"{save_prefix}_{name}_arrays.npz", c=c, A=A, row_lb=np.array(lo), row_ub=np.array(hi),
                     var_lb=blo, var_ub=bhi, integrality=integrality)
            (outdir / f"{save_prefix}_{name}_arrays.json").write_text(json.dumps({
                "sense": "minimize", "c": c.tolist(), "A": A.tolist(), "row_lb": [None if not np.isfinite(v) else v for v in lo],
                "row_ub": [None if not np.isfinite(v) else v for v in hi], "row_names": names,
                "var_lb": blo.tolist(), "var_ub": [None if not np.isfinite(v) else v for v in bhi],
                "integrality": integrality.tolist(),
                "var_names": [f"x[{s}]" for s in sites] + [f"g[{s}]" for s in sites] + ["z"] + [f"f[{s}]" for s in sites] + ["w"],
                "note": "Load into cuOpt (DataModel / Problem) for a GPU rerun; not yet run on cuOpt."}, indent=1))
        x = np.round(res.x[:n]).astype(int)
        # fix this stage's optimum (with tolerance) before the next stage
        add(ob, -np.inf, float(res.fun) + TOL, f"fix_{name}")
    alloc = {s: int(v) for s, v in zip(sites, x)}
    return alloc, receipts


def metrics(sites, stock, orders, alloc, forecast=None):
    out = {}
    for s in sites:
        avail = stock[s] + alloc[s]
        d = {"alloc": alloc[s], "available": avail, "covered": min(avail, orders[s]),
             "firm_gap": max(0, orders[s] - avail), "excess_over_firm": max(0, avail - orders[s]),
             "firm_gap_ratio": max(0, orders[s] - avail) / orders[s]}
        if forecast is not None:
            d["advisory_forecast_gap"] = max(0.0, forecast[s] - avail)
        out[s] = d
    tot = {"allocated": sum(alloc.values()), "firm_gap": sum(v["firm_gap"] for v in out.values()),
           "covered": sum(v["covered"] for v in out.values()),
           "max_firm_gap_ratio": max(v["firm_gap_ratio"] for v in out.values()),
           "excess_over_firm": sum(v["excess_over_firm"] for v in out.values())}
    return out, tot


def enumerate_check(sites, stock, orders, supply, forecast, chosen):
    """Independent exhaustive replay of the lexicographic objective on integer allocations."""
    best, keyed = None, []
    for xs in itertools.product(range(supply + 1), repeat=len(sites)):
        if sum(xs) > supply: continue
        a = dict(zip(sites, xs))
        _, t = metrics(sites, stock, orders, a)
        k = [t["firm_gap"], round(t["max_firm_gap_ratio"], 9)]
        if forecast is not None:
            k.append(round(max(max(0.0, forecast[s] - stock[s] - a[s]) / forecast[s] for s in sites), 9))
        keyed.append((tuple(k), a))
    best = min(k for k, _ in keyed)
    optimal = [a for k, a in keyed if k == best]
    stage1_best = min(k[0] for k, _ in keyed)
    stage1_opt = [a for k, a in keyed if k[0] == stage1_best]
    return {"n_integer_allocations_enumerated": len(keyed), "lexicographic_best_key": list(best),
            "n_lexicographic_optima": len(optimal), "lexicographic_optima": optimal,
            "chosen_is_lexicographic_optimum": chosen in optimal,
            "stage1_min_total_firm_gap": stage1_best, "n_stage1_alternative_optima": len(stage1_opt)}


def equal_share(sites, supply):
    """Matched current-rule reference: floor(S/n) each, remainder one unit at a time in site order (disclosed tie rule)."""
    base, rem = divmod(supply, len(sites))
    return {s: base + (1 if i < rem else 0) for i, s in enumerate(sites)}
