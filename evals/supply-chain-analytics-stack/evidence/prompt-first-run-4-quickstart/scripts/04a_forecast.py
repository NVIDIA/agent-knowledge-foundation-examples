# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a - advisory next-period demand forecasts per site from 3 completed periods.
Backend: scikit-learn LinearRegression on CPU (CPU analog of cuML LinearRegression; cuML not installed,
no GPU) + numpy baselines. Kumo not run: 9 rows in one table with no relational context beyond the
site key and no held-out labels - a relational foundation model is not justified (kumo-prediction skill).
Evaluation: one rolling-origin backtest fold per site (fit p1-p2, predict p3). This is a historical
backtest on 3 points, NOT held-out future accuracy evidence.
Outputs: outputs/q4_forecasts.csv, outputs/q4_backtest.csv, outputs/q4_forecast.json
"""
import json
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from common import S, SITES, ORDERS, HISTORY, OUT


def naive(h): return float(h[-1])
def mean(h): return float(np.mean(h))
def trend(h):
    X = np.arange(1, len(h) + 1).reshape(-1, 1)
    m = LinearRegression().fit(X, np.asarray(h, float))
    return float(m.predict([[len(h) + 1]])[0])

METHODS = {"naive_last": naive, "mean_all": mean, "linear_trend_sklearn": trend}

fc, bt = [], []
for k in SITES:
    h = HISTORY[k]
    row = {"site": k, "target_period": "next (period 4, due at need_by " + S["need_by"] + ")",
           "prediction_origin": S["as_of"], "history": h, "firm_orders_due": ORDERS[k], "unit": "items"}
    for name, f in METHODS.items():
        row[name] = round(f(h), 4)
        p = f(h[:2]); bt.append({"site": k, "method": name, "train": h[:2], "actual_p3": h[2],
                                 "pred_p3": round(p, 4), "abs_err": round(abs(p - h[2]), 4)})
    fc.append(row)
fc = pd.DataFrame(fc); bt = pd.DataFrame(bt)
mae = bt.groupby("method")["abs_err"].mean().round(4).to_dict()
# pooled check: residual of trend on full history (in-sample) - all three series are exactly +1/period
insample_resid = {k: float(np.round(np.asarray(HISTORY[k]) - (np.mean(HISTORY[k]) + (np.arange(3) - 1) * 1.0), 6).__abs__().max()) for k in SITES}
for name in METHODS:
    fc[f"{name}_minus_firm"] = (fc[name] - fc["firm_orders_due"]).round(4)
fc.drop(columns="history").to_csv(OUT / "q4_forecasts.csv", index=False)
bt.to_csv(OUT / "q4_backtest.csv", index=False)
(OUT / "q4_forecast.json").write_text(json.dumps({
    "backend": f"scikit-learn {sklearn.__version__} LinearRegression (CPU analog of cuML) + numpy baselines",
    "kumo": "not run - not justified for 9-row single-table history with no held-out labels",
    "evidence_class": "advisory model estimate; NOT firm orders and NOT a decision coefficient for the candidate",
    "backtest": {"design": "one rolling-origin fold per site: fit p1-p2, predict p3", "n_points": len(SITES),
                 "mae_by_method": mae, "caveat": "3 points; histories are exactly linear (+1/period), so trend "
                 "trivially wins; not evidence of future accuracy"},
    "insample_max_abs_resid_unit_slope": insample_resid,
    "forecasts": fc.drop(columns="history").to_dict(orient="records")}, indent=2))
print(fc.drop(columns="history").to_string(index=False)); print(bt.to_string(index=False)); print("MAE", mae)
