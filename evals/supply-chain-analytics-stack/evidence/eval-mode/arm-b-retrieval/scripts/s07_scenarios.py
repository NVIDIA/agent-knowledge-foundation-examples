# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: worse supply, demand upside, expedite (valid quotes only) and stock-rebalancing option.
Every scenario evaluates the proposed policy and the current rule (equal split) on identical inputs."""
import json
import numpy as np
from scipy.optimize import linprog
from common import *
from alloc_lib import allocate_proposed, allocate_current_rule, evaluate, LP_BACKEND

t = Timer()
base = pd.read_csv(OUT / "site_item_base.csv").drop(columns=["backend", "seconds"])
fc = pd.read_csv(OUT / "forecast_wk_2026_11_02.csv")[["site_id", "item_id", "fcst_qty", "p90"]]
df = base.merge(fc, on=["site_id", "item_id"], validate="one_to_one")
df["p90"] = df.p90.fillna(df.fcst_qty)
A = pd.read_csv(OUT / "arrivals.csv")
facts = json.loads((OUT / "doc_facts.json").read_text())
quotes = [q for q in facts["quotes"] if q["valid_on_need_by"]]
expired = [q for q in facts["quotes"] if not q["valid_on_need_by"]]
notice_ratio = float((A.qty_notice / A.qty_ship).dropna().mean())


def supply_of(a):
    a = a[a.arrives_by_cutoff]
    return a.groupby(["hub_id", "item_id"]).qty.sum().to_dict()


def scen_arrivals(name):
    a = A.copy()
    a["qty"] = a.qty_plan.astype(float)
    if name in ("S1_R1_recovery_fails", "S2_cut_spreads_to_hubs_6_8", "S3_cut_spreads_and_nov1_slips"):
        a.loc[a.qty_r1.notna(), "qty"] = a.loc[a.qty_r1.notna(), "qty_notice"]
    if name in ("S2_cut_spreads_to_hubs_6_8", "S3_cut_spreads_and_nov1_slips"):
        m = a.kestrel & a.qty_notice.isna()
        a.loc[m, "qty"] = np.floor(a.loc[m, "qty_ship"] * notice_ratio)
    if name == "S3_cut_spreads_and_nov1_slips":
        a.loc[a.kestrel & (a.eta_dt == RECEIPT_CUTOFF), "arrives_by_cutoff"] = False
    return a


DESC = {
    "S0_base": "supplier-revised quantities (KCL-2026-118 + R1), ETA <= 2026-11-01",
    "S1_R1_recovery_fails": "R1 partial recovery at HUB-NW-05 does not materialise: NW-05 at KCL-2026-118 quantities",
    "S2_cut_spreads_to_hubs_6_8": f"S1 + Kestrel ASNs at hubs 6-8 (not in the notice) cut to the notice's average ratio {notice_ratio:.3f}",
    "S3_cut_spreads_and_nov1_slips": "S2 + every Kestrel ASN due 2026-11-01 slips one day past the receipt cutoff",
    "S4_demand_upside_p90": "S0 supply; advisory forecast at row-level p90 instead of point forecast",
}


def place_expedite(res, supply, scen_df):
    """LP: put valid-quote units where they close residual firm need (P1 weighted 1000:1). Returns extra supply + receipt."""
    have = res.usable_ea + res.alloc_total
    r1 = np.maximum(0, res.p1_due - np.minimum(res.p1_due, have))
    r2 = np.maximum(0, (res.firm_due - np.minimum(res.firm_due, have)) - r1)
    rr = res.assign(r1=r1, r2=r2).groupby(["hub_id", "item_id", "family_cd"])[["r1", "r2"]].sum().reset_index()
    extra, rec = {}, []
    for q in quotes:
        sub = rr[(rr.family_cd == q["family"]) & ((rr.r1 > 0) | (rr.r2 > 0))].reset_index(drop=True)
        n = len(sub)
        if n == 0:
            rec.append({"doc": q["doc"], "family": q["family"], "units_bought": 0}); continue
        c = np.concatenate([-1000 * np.ones(n), -np.ones(n)])
        Aub = np.ones((1, 2 * n)); bub = [q["units"]]
        bounds = list(zip(np.zeros(2 * n), np.concatenate([sub.r1, sub.r2])))
        r = linprog(c, A_ub=Aub, b_ub=bub, bounds=bounds, method="highs", integrality=np.ones(2 * n))
        assert r.status == 0
        y = np.round(r.x[:n] + r.x[n:])
        for k, (h, i) in enumerate(zip(sub.hub_id, sub.item_id)):
            if y[k] > 0:
                extra[(h, i)] = extra.get((h, i), 0) + y[k]
        bought = int(y.sum())
        rec.append({"doc": q["doc"], "supplier": q["supplier"], "family": q["family"], "quote_units": q["units"], "usd_per_unit": q["usd_per_unit"],
                    "units_bought": bought, "usd": bought * q["usd_per_unit"], "p1_units_targeted": int(np.round(r.x[:n]).sum()),
                    "hub_items": int((y > 0).sum()), "solver": f"{LP_BACKEND} (MILP, integrality on)", "status": r.message})
    sup2 = dict(supply)
    for k, v in extra.items():
        sup2[k] = sup2.get(k, 0) + v
    return sup2, rec, extra


rows, detail = [], {}
for name in DESC:
    a = scen_arrivals("S0_base" if name == "S4_demand_upside_p90" else name)
    supply = supply_of(a)
    fcol = "p90" if name == "S4_demand_upside_p90" else "fcst_qty"
    prop, info, _ = allocate_proposed(df, supply, fcst_col=fcol)
    cur = allocate_current_rule(df, supply)
    for pol, r in [("proposed", prop), ("current_rule", cur)]:
        rows.append({"scenario": name, "policy": pol, "expedite": False, "supply_units": int(sum(supply.values())), **evaluate(r, fcst_col=fcol)})
    if name in ("S0_base", "S3_cut_spreads_and_nov1_slips"):
        sup2, rec, extra = place_expedite(prop, supply, df)
        prop2, _, _ = allocate_proposed(df, sup2, fcst_col=fcol)
        cur2 = allocate_current_rule(df, sup2)
        cost = sum(x.get("usd", 0) for x in rec)
        for pol, r in [("proposed", prop2), ("current_rule", cur2)]:
            rows.append({"scenario": name, "policy": pol, "expedite": True, "supply_units": int(sum(sup2.values())), "expedite_usd": cost,
                         **evaluate(r, fcst_col=fcol)})
        detail[name] = {"expedite_receipts": rec, "expedite_by_hub_item": [{"hub_id": k[0], "item_id": k[1], "units": int(v)} for k, v in extra.items()]}
        if name == "S0_base":
            write_csv("proposed_allocation_with_expedite.csv", prop2[["site_id", "site_nm", "hub_id", "item_id", "item_cd", "family_cd", "usable_ea", "firm_due",
                                                                      "p1_due", "fcst_qty", "alloc_p1_firm", "alloc_other_firm", "alloc_fcst_cover",
                                                                      "alloc_beyond_need_week", "alloc_total"]].assign(status="PROPOSED_FOR_REVIEW"), LP_BACKEND, t.s())
R = pd.DataFrame(rows)
# expedite value: firm units closed per USD (vs same scenario without expedite, same policy)
for (sc, pol), g in R.groupby(["scenario", "policy"]):
    if g.expedite.any():
        b = g[~g.expedite].iloc[0]; e = g[g.expedite].iloc[0]
        R.loc[e.name, "firm_units_closed_by_expedite"] = int(e.firm_covered_units - b.firm_covered_units)
        R.loc[e.name, "p1_units_closed_by_expedite"] = int(e.p1_covered_units - b.p1_covered_units)
        R.loc[e.name, "usd_per_firm_unit_closed"] = round(e.expedite_usd / max(1, e.firm_covered_units - b.firm_covered_units), 2)

# ---- option (not a plan): lateral rebalancing of usable stock within a hub to cover remaining firm shortfalls ----
prop0, _, _ = allocate_proposed(df, supply_of(scen_arrivals("S0_base")))
have = prop0.usable_ea + prop0.alloc_total
prop0["short"] = prop0.firm_due - np.minimum(prop0.firm_due, have)
prop0["p1_short"] = prop0.p1_due - np.minimum(prop0.p1_due, have)
prop0["surplus_after_firm"] = np.maximum(0, have - prop0.firm_due)
prop0["surplus_after_firm_and_fcst"] = np.maximum(0, have - prop0.firm_due - np.ceil(prop0.fcst_qty))
lat = prop0.groupby(["hub_id", "item_id"]).agg(short=("short", "sum"), p1_short=("p1_short", "sum"), s1=("surplus_after_firm", "sum"),
                                               s2=("surplus_after_firm_and_fcst", "sum")).reset_index()
lat = lat[lat.short > 0]
lat_opt = {"firm_short_units": int(lat.short.sum()), "p1_short_units": int(lat.p1_short.sum()),
           "closable_from_sister_sites_surplus_after_their_firm_orders": int(np.minimum(lat.short, lat.s1).sum()),
           "p1_closable_same_basis": int(np.minimum(lat.p1_short, lat.s1).sum()),
           "closable_without_cutting_sister_sites_forecast_week_cover": int(np.minimum(lat.short, lat.s2).sum()),
           "note": "feasibility only: no transfer lanes, lead times or costs exist in the approved source; requires owner approval"}
s = t.s()
write_csv("scenario_comparison.csv", R, LP_BACKEND + "; " + DF_BACKEND, s)
write_json("q5_scenarios.json", {"scenarios": DESC, "fixed_across_scenarios": "usable stock, firm due orders, P1 list, forecast (point unless S4), allocation policies",
                                 "valid_quotes": quotes, "excluded_quotes(expired before need-by)": expired,
                                 "results": R.to_dict("records"), "expedite": detail, "lateral_rebalancing_option": lat_opt}, LP_BACKEND + "; " + DF_BACKEND, s)
pd.set_option("display.width", 250)
print(R[["scenario", "policy", "expedite", "supply_units", "firm_coverage_pct", "firm_short_units", "p1_short_units", "fcst_wk_coverage_pct",
         "site_items_projected_stockout_in_need_by_week", "expedite_usd" if "expedite_usd" in R else "policy", "firm_units_closed_by_expedite", "p1_units_closed_by_expedite", "usd_per_firm_unit_closed"]].to_string())
print(json.dumps(detail, indent=1, default=str)[:3000]); print(lat_opt)
