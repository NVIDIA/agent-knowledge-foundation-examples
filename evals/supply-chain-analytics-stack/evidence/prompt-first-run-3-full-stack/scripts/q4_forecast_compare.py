# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4: next-period (period 4) demand forecasts per site; method comparison on a one-step backtest.

Explicit-feature methods via scikit-learn (cuML analog; GPU rerun: python -m cuml.accel scripts/q4_forecast_compare.py)
and pandas (cuDF analog). Kumo relational predictions are read from outputs/q4_kumo_forecast.json (separate run,
separate evidence class) and compared on the same held-out key set.

Data limit: 3 completed periods per site (9 rows). Backtest = fit on periods 1-2, predict period 3 (3 keyed points
total). This is NOT accuracy evidence for deployment; it only screens methods. Forecasts are advisory and are not
firm orders.
Run: python3.12 scripts/q4_forecast_compare.py
"""
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from common import scenario, scenario_sha256, site_frame, pandas_backend, dump, OUT

sc = scenario()
sites = site_frame(sc)
long = sites.melt(id_vars="site_id", value_vars=["hist_p1", "hist_p2", "hist_p3"], var_name="p", value_name="units")
long["period"] = long["p"].str[-1].astype(int)
long = long.drop(columns="p").sort_values(["site_id", "period"]).reset_index(drop=True)
assert not long.duplicated(["site_id", "period"]).any() and len(long) == 9


def forecast(train: pd.DataFrame, target_period: int) -> pd.DataFrame:
    """Return keyed forecasts (site_id, method) for target_period using only rows in `train`."""
    rows = []
    for s, g in train.groupby("site_id", sort=True):
        y = g.sort_values("period")["units"].to_numpy(float)
        X = g.sort_values("period")[["period"]].to_numpy(float)
        rows.append({"site_id": s, "method": "naive_last", "forecast": y[-1]})
        rows.append({"site_id": s, "method": "mean_all", "forecast": y.mean()})
        lr = LinearRegression().fit(X, y)  # per-site linear trend
        rows.append({"site_id": s, "method": "linear_trend_per_site", "forecast": float(lr.predict([[target_period]])[0])})
    # pooled model: shared slope, site intercepts (one-hot), fitted on training rows only
    Xp = pd.get_dummies(train["site_id"]).astype(float); Xp["period"] = train["period"].astype(float)
    lr = LinearRegression().fit(Xp.to_numpy(), train["units"].to_numpy(float))
    for s in sorted(train["site_id"].unique()):
        x = pd.DataFrame([{c: (1.0 if c == s else 0.0) for c in Xp.columns if c != "period"}]); x["period"] = float(target_period)
        rows.append({"site_id": s, "method": "pooled_trend_site_intercepts", "forecast": float(lr.predict(x[Xp.columns].to_numpy())[0])})
    out = pd.DataFrame(rows)
    out["target_period"] = target_period
    assert not out.duplicated(["site_id", "method"]).any()
    return out


# ---- one-step backtest (periods 1-2 -> 3) ----------------------------------------------
bt = forecast(long[long["period"] <= 2], 3)
kumo = json.loads((OUT / "q4_kumo_forecast.json").read_text())
kb = kumo.get("runs", {}).get("backtest_predict_p3", {})
if kb.get("status") == "OK":
    bt = pd.concat([bt, pd.DataFrame([{"site_id": s, "method": "kumo_relational", "forecast": v, "target_period": 3}
                                      for s, v in kb["predictions"].items()])], ignore_index=True)
actual = long[long["period"] == 3][["site_id", "units"]].rename(columns={"units": "actual"})
bt = bt.merge(actual, on="site_id", how="left", validate="many_to_one")
assert bt["actual"].notna().all()
bt["abs_err"] = (bt["forecast"] - bt["actual"]).abs()
metrics = bt.groupby("method", sort=True).agg(mae=("abs_err", "mean"), max_abs_err=("abs_err", "max"),
                                              bias=("forecast", lambda f: 0)).reset_index()
metrics["bias"] = bt.assign(e=bt["forecast"] - bt["actual"]).groupby("method", sort=True)["e"].mean().values
metrics["n_heldout_points"] = 3

# ---- next-period forecasts (periods 1-3 -> 4) -------------------------------------------
fc = forecast(long, 4)
kf = kumo.get("runs", {}).get("forecast_p4", {})
if kf.get("status") == "OK":
    fc = pd.concat([fc, pd.DataFrame([{"site_id": s, "method": "kumo_relational", "forecast": v, "target_period": 4}
                                      for s, v in kf["predictions"].items()])], ignore_index=True)
fc = fc.merge(sites[["site_id", "stock_units", "orders_due_units"]], on="site_id", how="left", validate="many_to_one")
fc["forecast_minus_firm_orders"] = fc["forecast"] - fc["orders_due_units"]
assert np.isfinite(fc["forecast"]).all() and (fc["forecast"] >= 0).all()
wide = fc.pivot(index="site_id", columns="method", values="forecast")

# selected advisory forecast: baseline-beating method on the backtest; ties -> simplest (per-site trend)
SIMPLICITY_ORDER = ["naive_last", "mean_all", "linear_trend_per_site", "pooled_trend_site_intercepts", "kumo_relational"]
best = metrics["mae"].min()
tied = [m for m in SIMPLICITY_ORDER if m in set(metrics.loc[metrics["mae"] <= best + 1e-9, "method"])]
selected_method = tied[0]  # lowest backtest MAE; ties broken toward the simpler method
selection_rule = f"lowest one-step backtest MAE; ties (<=1e-9) broken by simplicity order {SIMPLICITY_ORDER}; tied={tied}"
sel = fc[fc["method"] == selected_method][["site_id", "forecast"]].copy()
sel["forecast_units_rounded"] = sel["forecast"].round().astype(int)
sel["prediction_origin"] = sc["as_of"]; sel["target"] = "period 4 demand (next period), units"
sel["evidence_class"] = "advisory forecast (model estimate), not firm orders"

bt.to_csv(OUT / "q4_backtest_by_site_method.csv", index=False)
fc.to_csv(OUT / "q4_forecast_p4_by_site_method.csv", index=False)
sel.to_csv(OUT / "q4_selected_forecast.csv", index=False)
rec = {"script": "scripts/q4_forecast_compare.py", "scenario_sha256": scenario_sha256(), **pandas_backend(),
       "ml_backend": {"library": "scikit-learn (CPU analog of cuML via cuml.accel)", "sklearn_version": sklearn.__version__,
                      "note": "Executed on CPU; no cuML/GPU execution claimed."},
       "kumo_source": "outputs/q4_kumo_forecast.json", "kumo_status": kumo.get("status"),
       "split": "one-step temporal backtest: train periods 1-2, held-out period 3 (3 keyed points); final fit periods 1-3",
       "backtest_metrics": metrics.to_dict(orient="records"),
       "forecast_p4_wide": wide.round(4).reset_index().to_dict(orient="records"),
       "selected_method": selected_method, "selection_rule": selection_rule, "selected_forecast": sel.to_dict(orient="records"),
       "caveats": ["Only 3 held-out points; history is perfectly linear (+1/period/site) and synthetic, so the trend method's "
                   "zero backtest error is not deployment accuracy evidence.",
                   "Period calendar for Kumo is an assumption (weekly).",
                   "Forecasts are advisory; firm orders_due drive coverage."]}
dump("q4_forecast_compare.json", rec)
print(metrics.to_string(index=False)); print(wide.round(2)); print(sel)
