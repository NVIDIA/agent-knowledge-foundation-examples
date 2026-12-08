# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Proposed allocation model (lexicographic MILP), SciPy milp / HiGHS as CPU control for cuOpt.

Decision: integer units x_k of in-window hub arrivals sent to site-item k=(site,item) in the arriving hub
(plus optional expedite units e_hi from VALID quotes only). x_k = y1_k + y2_k + z_k:
  y1 <= priority-one firm net need (firm P1 due - usable stock), y2 <= other firm net need, z = discretionary.
Phases (each fixes the previous optimum):
  1 max sum y1   (contract amendments: fill priority-one firm orders before discretionary allocation)
  2 max sum y2   (firm due orders before advisory forecast -- policy assumption)
  3 min expedite USD (only when quotes enabled; expedite then fixed)
  4 max sum_hi t_hi with (stock_k + x_k) >= t_hi * F_k  (fair share: equal two-week forecast cover per hub-item)
Supply: sum_k x_k = A_hi + e_hi (all arriving units are allocated).
Every phase's arrays (c, A, bounds, integrality) are saved to outputs/ for a cuOpt replay.
"""
from common import *
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, vstack as sp_vstack
from policies import site_item_frame, hub_supply

FC = None


def load_fc():
    global FC
    if FC is None:
        FC = pd.read_csv(os.path.join(OUT, "q4_forecast_site_item.csv"))[["site_id", "item_id", "fc_2wk"]]
    return FC


def build_frame(scenario, use_expedite):
    k = site_item_frame().merge(load_fc(), how="left").fillna({"fc_2wk": 0})
    arr = arrivals(scenario)
    sup = hub_supply(arr)
    qt = quotes()
    qv = qt[qt.valid_on_need_by] if use_expedite else qt.iloc[0:0]
    exp_fams = dict(zip(qv.family_cd, zip(qv.units, qv.usd_per_unit, qv.doc)))
    elig = k[(k.carried) | (k.firm_due > 0)]
    hi = elig[["hub_id", "item_id", "family_cd"]].drop_duplicates().merge(sup, how="left").fillna({"supply": 0})
    hi["exp_ok"] = hi.family_cd.isin(list(exp_fams))
    hi = hi[(hi.supply > 0) | hi.exp_ok].reset_index(drop=True)
    kk = elig.merge(hi[["hub_id", "item_id"]], on=["hub_id", "item_id"]).sort_values(["hub_id", "item_id", "site_id"]).reset_index(drop=True)
    return k, kk, hi, exp_fams, arr, sup


def solve(scenario="base", use_expedite=False, tag=None, time_limit=120):
    T = Timer()
    k, kk, hi, exp_fams, arr, sup = build_frame(scenario, use_expedite)
    tag = tag or f"{scenario}{'_exp' if use_expedite else ''}"
    nk, nh = len(kk), len(hi)
    hi_idx = {(h, i): j for j, (h, i) in enumerate(zip(hi.hub_id, hi.item_id))}
    kh = np.array([hi_idx[(h, i)] for h, i in zip(kk.hub_id, kk.item_id)])
    ex = np.where(hi.exp_ok.values)[0]
    ne = len(ex)
    # variable layout: y1[nk] y2[nk] z[nk] e[ne] t[nh]
    o1, o2, oz, oe, ot = 0, nk, 2 * nk, 3 * nk, 3 * nk + ne
    nv = ot + nh
    lb = np.zeros(nv); ub = np.full(nv, np.inf)
    ub[o1:o2] = kk.need_p1.values; ub[o2:oz] = kk.need_other.values
    integ = np.ones(nv); integ[ot:] = 0
    ub[ot:] = 1e3; lb[ot:] = 0
    rows, cols, vals, lo, hiv = [], [], [], [], []
    r = 0
    # supply balance per hub-item
    for off in (o1, o2, oz):
        rows += list(kh); cols += list(off + np.arange(nk)); vals += [1.0] * nk
    exm = {j: n for n, j in enumerate(ex)}
    for j in ex:
        rows.append(j); cols.append(oe + exm[j]); vals.append(-1.0)
    lo += list(hi.supply.values); hiv += list(hi.supply.values); r = nh
    # expedite caps per family
    for fam, (units, usd, doc) in exp_fams.items():
        js = [exm[j] for j in ex if hi.family_cd.iloc[j] == fam]
        rows += [r] * len(js); cols += [oe + n for n in js]; vals += [1.0] * len(js)
        lo.append(0); hiv.append(units); r += 1
    # fair share: x_k - F_k t_hi >= -S_k
    fk = np.where(kk.fc_2wk.values > 0)[0]
    for n, i in enumerate(fk):
        rr = r + n
        rows += [rr, rr, rr, rr]; cols += [o1 + i, o2 + i, oz + i, ot + kh[i]]
        vals += [1.0, 1.0, 1.0, -kk.fc_2wk.values[i]]
        lo.append(-kk.usable_ea.values[i]); hiv.append(np.inf)
    r += len(fk)
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    lo = np.array(lo, float); hiv = np.array(hiv, float)
    cost = np.zeros(nv)
    for j in ex:
        cost[oe + exm[j]] = exp_fams[hi.family_cd.iloc[j]][1]

    phases = [("p1_max_priority_one_firm", -np.r_[np.ones(nk), np.zeros(nv - nk)]),
              ("p2_max_other_firm", -np.r_[np.zeros(nk), np.ones(nk), np.zeros(nv - 2 * nk)])]
    if ne:
        phases.append(("p3_min_expedite_usd", cost))
    phases.append(("p4_max_fair_share_level", -np.r_[np.zeros(ot), np.ones(nh)]))
    extra_A, extra_lo, extra_hi = [], [], []
    receipts = []
    x = None
    for name, c in phases:
        AA = A if not extra_A else sp_vstack([A] + extra_A).tocsr()
        LL = np.r_[lo, extra_lo]; HH = np.r_[hiv, extra_hi]
        t0 = time.perf_counter()
        res = milp(c, constraints=LinearConstraint(AA, LL, HH), bounds=Bounds(lb, ub), integrality=integ,
                   options={"time_limit": time_limit, "mip_rel_gap": 1e-6 if not name.startswith("p4") else 1e-4})
        sec = round(time.perf_counter() - t0, 3)
        np.savez_compressed(os.path.join(OUT, f"milp_{tag}_{name}.npz"), c=c, A_data=AA.data, A_indices=AA.indices,
                            A_indptr=AA.indptr, A_shape=AA.shape, row_lb=LL, row_ub=HH, var_lb=lb, var_ub=ub, integrality=integ,
                            sense="minimize c@x", layout=f"y1[{nk}] y2[{nk}] z[{nk}] e[{ne}] t[{nh}]",
                            backend=BACKEND["highs"], seconds=sec, status=str(res.message))
        receipts.append({"phase": name, "status": int(res.status), "message": res.message, "objective": None if res.x is None else float(res.fun),
                         "mip_gap": getattr(res, "mip_gap", None), "seconds": sec, "rows": AA.shape[0], "vars": nv,
                         "int_vars": int(integ.sum())})
        if res.x is None or res.status not in (0,):
            raise RuntimeError(f"{tag} {name}: {res.message}")
        x = res.x
        # fix this phase's objective for later phases
        val = float(c @ x)
        if name.startswith("p3"):
            # fix expedite vector exactly
            for n in range(ne):
                lb[oe + n] = ub[oe + n] = round(x[oe + n])
        elif not name.startswith("p4"):
            extra_A.append(coo_matrix(c.reshape(1, -1)).tocsr()); extra_lo.append(-np.inf); extra_hi.append(val + 1e-6)
    xr = np.round(x).astype(int)
    kk = kk.copy()
    kk["y_p1"] = xr[o1:o2]; kk["y_other_firm"] = xr[o2:oz]; kk["z_fair_share"] = xr[oz:oe]
    kk["alloc"] = kk.y_p1 + kk.y_other_firm + kk.z_fair_share
    hi = hi.copy()
    hi["expedite"] = 0
    if ne:
        hi.loc[ex, "expedite"] = xr[oe:ot]
    hi["level_t"] = x[ot:]
    # ---- independent checks
    bal = kk.groupby(["hub_id", "item_id"]).alloc.sum().reset_index().merge(hi[["hub_id", "item_id", "supply", "expedite"]], how="right").fillna({"alloc": 0})
    chk = {"supply_balance_ok": bool((bal.alloc == bal.supply + bal.expedite).all()),
           "nonneg_ok": bool((kk[["y_p1", "y_other_firm", "z_fair_share"]] >= 0).all().all()),
           "need_caps_ok": bool((kk.y_p1 <= kk.need_p1).all() and (kk.y_other_firm <= kk.need_other).all()),
           "integral_ok": bool(np.allclose(x[:ot], np.round(x[:ot]), atol=1e-6))}
    for fam, (units, usd, doc) in exp_fams.items():
        chk[f"expedite_cap_{fam}_ok"] = bool(hi.loc[hi.family_cd == fam, "expedite"].sum() <= units)
    # analytic upper bound for P1 coverage when no expedite: sum_hi min(A_hi, sum need_p1)
    ubp1 = kk.groupby(["hub_id", "item_id"]).need_p1.sum().reset_index().merge(hi[["hub_id", "item_id", "supply", "expedite"]])
    chk["p1_equals_analytic_bound"] = bool(int(kk.y_p1.sum()) == int(np.minimum(ubp1.need_p1, ubp1.supply + ubp1.expedite).sum()))
    ub2 = kk.assign(nf=kk.need_p1 + kk.need_other).groupby(["hub_id", "item_id"]).nf.sum().reset_index().merge(hi[["hub_id", "item_id", "supply", "expedite"]])
    chk["firm_equals_analytic_bound_given_expedite"] = bool(int(kk.y_p1.sum() + kk.y_other_firm.sum()) == int(np.minimum(ub2.nf, ub2.supply + ub2.expedite).sum()))
    assert all(chk.values()), chk
    full = k.merge(kk[["site_id", "item_id", "y_p1", "y_other_firm", "z_fair_share", "alloc"]], how="left").fillna(
        {"y_p1": 0, "y_other_firm": 0, "z_fair_share": 0, "alloc": 0})
    stranded = sup.merge(hi[["hub_id", "item_id"]], how="left", indicator=True)
    stranded = stranded[stranded._merge == "left_only"]
    meta = {"tag": tag, "scenario": scenario, "use_expedite": use_expedite, "backend": BACKEND["highs"],
            "seconds": T.s(), "phases": receipts, "checks": chk, "n_site_items": nk, "n_hub_items": nh,
            "expedite_units": int(hi.expedite.sum()),
            "expedite_usd": int(sum(hi.loc[hi.family_cd == f, "expedite"].sum() * v[1] for f, v in exp_fams.items())),
            "expedite_by_family": hi.groupby("family_cd").expedite.sum()[lambda s: s > 0].astype(int).to_dict(),
            "quotes_used": {f: v[2] for f, v in exp_fams.items()},
            "stranded_supply_units": int(stranded.supply.sum()),
            "status_label": "PROPOSED_FOR_REVIEW (not approved, not booked, not released)"}
    return full, hi, meta, arr
