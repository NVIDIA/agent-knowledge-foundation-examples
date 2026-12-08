# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4: advisory next-period demand forecasts (3 methods, one-origin backtest) and the candidate allocation.

Forecasts are ADVISORY model estimates; firm orders_due remain the allocation basis.
scikit-learn LinearRegression is a CPU control for cuML. Kumo not used: 3 periods/site, no held-out labels.
"""
import json
import numpy as np, pandas as pd, sklearn
from sklearn.linear_model import LinearRegression
from common import load, sites_frame, dump, OUT, BACKEND_DF
from allocate import allocate, metrics, enumerate_check, BACKEND_OPT, equal_share

s, sha = load(); df = sites_frame(s)
hist = {r["id"]: r["history"] for r in s["sites"]}
sites = list(df.site); stock = dict(zip(df.site, df.stock.astype(int))); orders = dict(zip(df.site, df.orders_due.astype(int)))


def f_naive(h): return float(h[-1])
def f_mean(h): return float(np.mean(h))
def f_trend(h):
    t = np.arange(len(h)).reshape(-1, 1)
    m = LinearRegression().fit(t, np.array(h, float))
    return float(m.predict([[len(h)]])[0])
METHODS = {"naive_last": f_naive, "mean": f_mean, "linear_trend": f_trend}

# One-origin rolling backtest: fit on periods 1-2, predict period 3 (only point available; illustrative, not accuracy evidence)
bt = []
for site, h in hist.items():
    for mname, f in METHODS.items():
        p = f(h[:2]); bt.append({"site": site, "method": mname, "pred_p3": p, "actual_p3": h[2], "abs_err": abs(p - h[2])})
bt = pd.DataFrame(bt)
mae = bt.groupby("method").abs_err.mean().to_dict()
fc_rows = []
for site, h in hist.items():
    for mname, f in METHODS.items():
        fc_rows.append({"site": site, "target_period": "next (ending need_by 2026-11-02)", "prediction_origin": s["as_of"],
                        "method": mname, "forecast_units": f(h), "firm_orders_due": orders[site],
                        "forecast_minus_firm": f(h) - orders[site]})
fc = pd.DataFrame(fc_rows)
assert not fc.duplicated(["site", "method"]).any() and np.isfinite(fc.forecast_units).all() and (fc.forecast_units >= 0).all()
selected = min(mae, key=mae.get)  # lowest one-origin error; trend is exact on 2 points of a linear series -> weak evidence
fsel = {r.site: r.forecast_units for r in fc[fc.method == selected].itertuples()}

S = s["cases"]["baseline"]["supply"]
cand, receipts = allocate(sites, stock, orders, S, forecast=fsel, save_prefix="s04_baseline", outdir=OUT)
cm, ct = metrics(sites, stock, orders, cand, fsel)
check = enumerate_check(sites, stock, orders, S, fsel, cand)
cur = equal_share(sites, S); assert cur == s["current_plan"]
um, ut = metrics(sites, stock, orders, cur, fsel)
# Sensitivity: tie-break forecast method swapped; and a forecast-led variant (forecast replaces firm orders - NOT adopted)
sens = {}
for mname in METHODS:
    fm = {r.site: r.forecast_units for r in fc[fc.method == mname].itertuples()}
    a, _ = allocate(sites, stock, orders, S, forecast=fm)
    sens[mname] = a
fl_orders = {k: int(round(v)) for k, v in fsel.items()}
fl, _ = allocate(sites, stock, fl_orders, S)
flm, flt = metrics(sites, stock, orders, fl)
prop = {k: S * max(0, orders[k] - stock[k]) / sum(max(0, orders[j] - stock[j]) for j in sites) for k in sites}
out = {"backend": {"forecast": f"scikit-learn {sklearn.__version__} LinearRegression + numpy, CPU control for cuML",
                   "optimisation": BACKEND_OPT, "tables": BACKEND_DF,
                   "not_used": "Kumo (kumo-relational-client 1.0.2 installed) not run: 3 periods/site and no held-out labels cannot support a relational model or its evaluation"},
       "scenario_sha256": sha, "history": hist, "history_scope": s["history_scope"],
       "backtest_one_origin": bt.to_dict("records"), "backtest_mae": mae,
       "backtest_caveat": "single held-out point per site (period 3); linear trend fit on 2 points is exact for these perfectly linear histories, so MAE=0 is not accuracy evidence",
       "forecasts": fc.to_dict("records"), "selected_advisory_method": selected, "selected_forecast": fsel,
       "candidate": {"case": "baseline", "supply": S, "allocation": cand, "by_site": cm, "totals": ct,
                     "solver_receipts": receipts, "independent_enumeration_check": check},
       "current_reference": {"allocation": cur, "by_site": um, "totals": ut},
       "proportional_to_net_firm_need_check": prop,
       "sensitivity_tiebreak_forecast_method": sens,
       "forecast_led_variant_not_adopted": {"demand_used": fl_orders, "allocation": fl, "firm_order_metrics": flm, "firm_totals": flt},
       "rule": "stage1 min total firm-order gap; stage2 min max firm-gap ratio (policy assumption for review); stage3 advisory forecast tie-break"}
dump("s04_forecast_allocate.json", out)
print(fc.pivot(index="site", columns="method", values="forecast_units")); print("MAE", mae, "selected", selected)
print("candidate", cand, ct); print("current", cur, ut); print("check", {k: v for k, v in check.items() if k != "lexicographic_optima"})
print("sens", sens); print("forecast-led", fl, flt); print("prop", prop)
