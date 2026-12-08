# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: forecast next-period demand per site from the three completed history periods.

Backend: scikit-learn (CPU analog of cuML); run on GPU as
`python -m cuml.accel scripts/q4_forecast.py` (LinearRegression is cuml.accel-supported;
fallback evidence must be captured with --profile on the GPU host).
Evaluation: one rolling-origin fold only (fit periods 1-2, predict period 3) -- the only
held-out check the 3-point history permits. This is weak evidence, not forecast accuracy.
Forecasts are ADVISORY; they never replace firm orders_due in the coverage measure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from common import load_scenario, scenario_identity, runtime_identity, write_json, OUT, now_utc

s = load_scenario()
hist = pd.DataFrame([{"site": x["id"], "period": i + 1, "demand": v}
                     for x in s["sites"] for i, v in enumerate(x["history"])])
assert not hist.duplicated(["site", "period"]).any()
orders = {x["id"]: x["orders_due"] for x in s["sites"]}


def f_naive(h: pd.DataFrame, target_period: int) -> float:
    return float(h.sort_values("period").demand.iloc[-1])


def f_mean(h: pd.DataFrame, target_period: int) -> float:
    return float(h.demand.mean())


def f_trend(h: pd.DataFrame, target_period: int) -> float:
    m = LinearRegression().fit(h[["period"]].to_numpy(float), h.demand.to_numpy(float))
    return float(m.predict(np.array([[target_period]], float))[0])


METHODS = {"naive_last": f_naive, "mean_all": f_mean, "linear_trend_per_site": f_trend}

# --- one-fold rolling-origin backtest: train periods <=2, predict period 3 (labels held out) ---
bt_rows = []
for site, h in hist.groupby("site", sort=True):
    train, test = h[h.period <= 2], h[h.period == 3]
    assert len(test) == 1 and (train.period < 3).all()
    for name, fn in METHODS.items():
        bt_rows.append({"site": site, "origin_after_period": 2, "target_period": 3, "method": name,
                        "prediction": fn(train, 3), "actual": float(test.demand.iloc[0])})
bt = pd.DataFrame(bt_rows)
bt["abs_error"] = (bt.prediction - bt.actual).abs()
bt_summary = (bt.groupby("method").apply(lambda g: mean_absolute_error(g.actual, g.prediction), include_groups=False)
              .rename("mae_items").reset_index())

# --- next-period forecasts from all three periods ---
fc_rows = []
for site, h in hist.groupby("site", sort=True):
    for name, fn in METHODS.items():
        v = fn(h, 4)
        assert np.isfinite(v) and v >= 0
        fc_rows.append({"site": site, "target_period": "next (period 4)", "prediction_origin": s["as_of"],
                        "context_cutoff": "periods 1-3 (completed, available by as_of)", "method": name,
                        "forecast_items": round(v, 6), "unit": "items per period",
                        "firm_orders_due": orders[site], "evidence_class": "advisory forecast (modeled, not observed)"})
fc = pd.DataFrame(fc_rows)
wide = fc.pivot(index="site", columns="method", values="forecast_items")
wide["method_min"] = wide.min(axis=1); wide["method_max"] = wide.max(axis=1)
wide["firm_orders_due"] = pd.Series(orders)
wide["trend_minus_orders"] = wide["linear_trend_per_site"] - wide["firm_orders_due"]

fc.to_csv(OUT / "q4_forecast.csv", index=False)
bt.to_csv(OUT / "q4_backtest.csv", index=False)
write_json("q4_forecast.json", {
    "backend": "scikit-learn %s (CPU analog of cuML; cuml.accel not run)" % sklearn.__version__,
    "generated_at": now_utc(), "source": scenario_identity(), "runtime": runtime_identity(),
    "history_scope": s["history_scope"],
    "task": {"entity": "site", "target": "demand items in next period", "origin": s["as_of"],
             "horizon": "1 period (period length not stated in scenario)", "features": ["period index"],
             "split": "temporal; one rolling-origin fold (train 1-2, test 3)"},
    "backtest": bt.to_dict("records"), "backtest_mae": bt_summary.to_dict("records"),
    "backtest_caveat": "3 sites x 1 fold; history is perfectly linear (synthetic), so trend's zero error is "
                       "expected by construction and is not evidence of production accuracy.",
    "forecasts": fc.to_dict("records"), "forecast_table": wide.reset_index().to_dict("records"),
})
print(bt_summary.to_string(index=False)); print(wide.to_string())
