# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation engine shared by Q4 (proposal) and Q5 (scenarios).

Proposed policy (lexicographic, one LP per tier, all hub-items stacked; HiGHS via SciPy as CPU control for cuOpt LP):
  tier 1  firm due orders of priority-one customers (contract: fill in full before discretionary allocation)
  tier 2  all other firm due orders (status R, type STD, req_dt <= 2026-11-02)
  tier 3  advisory: cover forecast demand of the need-by week (wk 2026-11-02), net of stock left after firm orders
  tier 4  remaining arrivals (beyond need-by-week cover) shared pro rata to forecast weekly demand, i.e. equal extra
          weeks of cover; closed-form arithmetic, flagged as the flexible portion that review may hold at the hub
Within a tier and hub-item, the LP maximizes allocated units plus a small max-min fill-ratio term, so shortages are
shared in proportion to need. Earlier tiers are fixed before later tiers are solved. The LP solution is rounded to whole
units (floor + largest remainder, never exceeding need or supply) and independently re-verified.
Current rule (inferred from the REL plan, see q2): equal split of hub arrival across all sites carrying the item."""
import json
import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, save_npz
from common import OUT

try:
    import cuopt  # noqa: F401
    LP_BACKEND = "cuOpt (GPU)"
except Exception:
    LP_BACKEND = f"SciPy {scipy.__version__} linprog(method='highs'), CPU control for cuOpt LP"


def needs(df, fcst_col="fcst_qty"):
    U, D, P = df.usable_ea.values, df.firm_due.values, df.p1_due.values
    n1 = np.maximum(0, P - U)
    n2 = np.maximum(0, D - U) - n1
    left = np.maximum(0, U - D)
    g = np.maximum(0, np.ceil(df[fcst_col].values) - left) if fcst_col else np.zeros(len(df))
    return n1.astype(float), n2.astype(float), g.astype(float)


def solve_tier(groups, need, avail, tag=None, delta=1e-3):
    """groups: int array (hub-item group per row); need: float per row; avail: float per group."""
    rows = np.where(need > 0)[0]
    x = np.zeros(len(need))
    if len(rows) == 0:
        return x, {"status": "no need", "rows": 0}
    g_of = groups[rows]
    ug, ginv = np.unique(g_of, return_inverse=True)
    nx_, ng = len(rows), len(ug)
    # variables: x (nx_) then t (ng); minimize -(sum x + delta*sum t * scale)
    scale = need[rows].mean()
    c = np.concatenate([-np.ones(nx_), -delta * scale * np.ones(ng)])
    # supply: sum_{r in g} x_r <= avail_g
    A1 = coo_matrix((np.ones(nx_), (ginv, np.arange(nx_))), shape=(ng, nx_ + ng))
    # fairness: -x_r + n_r * t_g <= 0
    A2 = coo_matrix((np.concatenate([-np.ones(nx_), need[rows]]),
                     (np.concatenate([np.arange(nx_), np.arange(nx_)]), np.concatenate([np.arange(nx_), nx_ + ginv]))),
                    shape=(nx_, nx_ + ng))
    from scipy.sparse import vstack
    A = vstack([A1, A2]).tocsr()
    b = np.concatenate([np.maximum(avail[ug], 0), np.zeros(nx_)])
    lb = np.zeros(nx_ + ng); ub = np.concatenate([need[rows], np.ones(ng)])
    import time
    t0 = time.perf_counter()
    r = linprog(c, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method="highs")
    secs = round(time.perf_counter() - t0, 4)
    info = {"solve_seconds": secs, "status": r.status, "message": r.message, "objective": float(r.fun) if r.x is not None else None,
            "n_vars": int(nx_ + ng), "n_constraints": int(A.shape[0]), "nnz": int(A.nnz)}
    if tag:  # persist arrays for a cuOpt re-solve (same min c'x, A x <= b, lb<=x<=ub, all continuous)
        Ac = A.tocoo()
        np.savez(OUT / f"lp_{tag}.npz", sense=np.array("minimize c'x s.t. A_ub x <= b_ub, lb <= x <= ub"),
                 A_row=Ac.row, A_col=Ac.col, A_data=Ac.data, A_shape=np.array(A.shape), c=c, b_ub=b, lb=lb, ub=ub,
                 integrality=np.zeros(nx_ + ng, dtype=np.int8), row_index=rows, group_ids=ug,
                 backend=np.array(LP_BACKEND), seconds=np.array(secs), status=np.array(str(r.message)))
        info["arrays"] = f"outputs/lp_{tag}.npz"
    if r.status != 0:
        raise RuntimeError(f"LP {tag} not optimal: {r.message}")
    x[rows] = r.x[:nx_]
    return x, info


def round_alloc(groups, xfrac, need, avail):
    """Floor + largest remainder per group; never exceeds need (integers) or group availability."""
    x = np.floor(xfrac + 1e-9)
    rem = xfrac - x
    for g in np.unique(groups[rem > 1e-9]):
        idx = np.where(groups == g)[0]
        spare = int(np.floor(avail[g] - x[idx].sum() + 1e-9))
        cand = idx[(rem[idx] > 1e-9) & (x[idx] < need[idx])]
        cand = cand[np.argsort(-rem[cand], kind="stable")][:max(spare, 0)]
        x[cand] += 1
    return x


def allocate_proposed(df, supply, fcst_col="fcst_qty", tag=None, tier4=True):
    """df: site-item rows with hub_id,item_id,usable_ea,firm_due,p1_due,<fcst_col>. supply: dict (hub,item)->units."""
    keys = list(zip(df.hub_id, df.item_id))
    gid = {k: i for i, k in enumerate(sorted(set(keys) | set(supply)))}
    groups = np.array([gid[k] for k in keys])
    avail = np.zeros(len(gid))
    for k, v in supply.items():
        avail[gid[k]] = v
    n1, n2, g = needs(df, fcst_col)
    infos, out = {}, {}
    rem = avail.copy()
    for name, need in [("tier1_p1_firm", n1), ("tier2_other_firm", n2), ("tier3_forecast_cover", g)]:
        xf, info = solve_tier(groups, need, rem, tag=f"{tag}_{name}" if tag else None)
        xi = round_alloc(groups, xf, need, rem)
        used = np.bincount(groups, weights=xi, minlength=len(avail))
        assert (used <= rem + 1e-6).all() and (xi <= need + 1e-9).all() and (xi >= 0).all()
        rem = rem - used
        info["allocated_units"] = int(xi.sum()); info["need_units"] = int(need.sum())
        infos[name] = info; out[name] = xi
    # tier 4: pro-rata to forecast demand (closed form)
    w = np.maximum(df[fcst_col].values, 0) if fcst_col else np.ones(len(df))
    wsum = np.bincount(groups, weights=w, minlength=len(avail))
    share = np.where(wsum[groups] > 0, rem[groups] * w / np.where(wsum[groups] > 0, wsum[groups], 1), 0)
    cap = np.floor(share) + 1
    x4 = round_alloc(groups, share, cap, rem) if tier4 else np.zeros(len(df))
    used4 = np.bincount(groups, weights=x4, minlength=len(avail))
    assert (used4 <= rem + 1e-6).all()
    rem = rem - used4
    infos["tier4_prorata_forecast"] = {"method": "closed-form pro rata to forecast, floor + largest remainder", "allocated_units": int(x4.sum()), "enabled": tier4}
    res = df.copy()
    res["alloc_beyond_need_week"] = x4
    res["need_p1_firm"], res["need_other_firm"], res["need_fcst_cover"] = n1, n2, g
    res["alloc_p1_firm"], res["alloc_other_firm"], res["alloc_fcst_cover"] = out["tier1_p1_firm"], out["tier2_other_firm"], out["tier3_forecast_cover"]
    res["alloc_total"] = res.alloc_p1_firm + res.alloc_other_firm + res.alloc_fcst_cover + res.alloc_beyond_need_week
    inv = {v: k for k, v in gid.items()}
    unalloc = {inv[i]: float(r) for i, r in enumerate(rem) if r > 0}
    return res, infos, unalloc


def allocate_current_rule(df, supply):
    res = df.copy()
    res["alloc_total"] = 0
    for (h, i), idx in res.groupby(["hub_id", "item_id"]).groups.items():
        q = int(supply.get((h, i), 0))
        if q <= 0:
            continue
        idx = sorted(idx, key=lambda j: res.at[j, "site_id"])
        b, r = divmod(q, len(idx))
        for k, j in enumerate(idx):
            res.at[j, "alloc_total"] = b + (1 if k < r else 0)
    return res


def evaluate(res, alloc_col="alloc_total", fcst_col="fcst_qty"):
    have = res.usable_ea + res[alloc_col]
    cov = np.minimum(res.firm_due, have)
    p1cov = np.minimum(res.p1_due, have)
    left = np.maximum(0, have - res.firm_due)
    fcov = np.minimum(res[fcst_col], left)
    short = res.firm_due - cov
    return {"allocated_units": int(res[alloc_col].sum()),
            "firm_due_units": int(res.firm_due.sum()), "firm_covered_units": int(cov.sum()),
            "firm_coverage_pct": round(100 * cov.sum() / res.firm_due.sum(), 2), "firm_short_units": int(short.sum()),
            "firm_short_site_items": int((short > 0).sum()), "sites_with_firm_short": int(res[short > 0].site_id.nunique()),
            "p1_due_units": int(res.p1_due.sum()), "p1_covered_units": int(p1cov.sum()), "p1_short_units": int((res.p1_due - p1cov).sum()),
            "fcst_wk_demand_units": int(round(res[fcst_col].sum())), "fcst_wk_covered_after_firm_units": int(round(fcov.sum())),
            "fcst_wk_coverage_pct": round(100 * fcov.sum() / res[fcst_col].sum(), 2),
            "site_items_projected_stockout_in_need_by_week": int((have - res.firm_due < np.ceil(res[fcst_col])).sum()),
            "units_to_site_items_with_no_firm_or_fcst_need": int(res.loc[(res.firm_due <= res.usable_ea) & (np.ceil(res[fcst_col]) <= res.usable_ea - res.firm_due), alloc_col].sum())}
