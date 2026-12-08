# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4 forecasting. Run with the kumo-latest venv (pandas + kumo-relational-client).
- CPU CONTROL baselines: naive-last, mean, linear drift; rolling-origin backtest (origin after period 2 -> period 3).
- Kumo Relational (hosted, CPU client) regression on a sites<-demand graph; same backtest origin + next-period forecast.
ASSUMPTION: history has no dates; periods are mapped to placeholder weekly period-end anchors
2026-10-12, 10-19, 10-26 (as_of) with next period ending 2026-11-02 (need_by). Ordinal only."""
import os, sys, json, time, hashlib, importlib.metadata
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import load, write
import pandas as pd

sc, sha = load()
sites = sc["sites"]; ids = [s["id"] for s in sites]
ANCH = pd.to_datetime(["2026-10-12", "2026-10-19", "2026-10-26"]); NEXT = pd.Timestamp("2026-11-02")

def naive(h): return float(h[-1])
def mean(h): return sum(h) / len(h)
def drift(h): return float(h[-1] + (h[-1] - h[0]) / (len(h) - 1)) if len(h) > 1 else float(h[-1])
METHODS = {"naive_last": naive, "mean": mean, "linear_drift": drift}

cpu = {"execution": "CPU control (python), not cuML", "methods": {}}
for m, f in METHODS.items():
    bt = {s["id"]: {"pred_p3_from_p1p2": f(s["history"][:2]), "actual_p3": s["history"][2]} for s in sites}
    for v in bt.values(): v["abs_err"] = abs(v["pred_p3_from_p1p2"] - v["actual_p3"])
    cpu["methods"][m] = {"backtest_origin_p2": bt, "backtest_MAE": sum(v["abs_err"] for v in bt.values()) / len(bt),
                         "next_period_forecast": {s["id"]: f(s["history"]) for s in sites}}
cpu["backtest_caveat"] = "1 in-sample rolling-origin point per site (n=3 total); not held-out accuracy evidence"

# ---- Kumo hosted ----
kumo = {"backend": "Kumo Relational via kumo-relational-client (hosted API Catalog, loopback adapter)",
        "execution": "CPU client; hosted inference", "credential_recorded": False,
        "timestamp_assumption": [str(a.date()) for a in ANCH] + ["next=" + str(NEXT.date())]}
def demand_frame(upto):
    rows = [{"demand_id": f"{s['id']}-{i}", "site_id": s["id"], "period_end": ANCH[i], "qty": float(q)}
            for s in sites for i, q in enumerate(s["history"]) if ANCH[i] <= upto]
    return pd.DataFrame(rows)
try:
    sys.path[:0] = ["/tmp/analytics-prompt-runbook", "/tmp/analytics-prompt-runbook/scripts"]
    from run_kumo_relbench import HostedKumoRouteAdapter
    from kumo_relational_client import RelationalClient, relational
    os.environ["KUMO_RELATIONAL_DISABLE_SESSIONS"] = "1"
    kumo["client_version"] = importlib.metadata.version("kumo-relational-client")
    def run(client, upto, ctx_rows, pred_rows):
        dem = demand_frame(upto)
        g = relational.Graph([relational.LocalTable(pd.DataFrame({"site_id": ids}), "sites", primary_key="site_id"),
                              relational.LocalTable(dem, "demand", primary_key="demand_id", time_column="period_end")],
                             edges=[("demand", "site_id", "sites")])
        ctx = pd.DataFrame(ctx_rows); pr = pd.DataFrame(pred_rows)
        res = client.relational(g).predict_task(context=ctx, predict=pr, task_type="regression",
                                                entity_table="sites", time_column="ANCHOR_TIMESTAMP", random_seed=0, verbose=False)
        df = res if isinstance(res, pd.DataFrame) else getattr(res, "frame", None) or res.to_pandas()
        return df, hashlib.sha256(dem.to_csv(index=False).encode()).hexdigest()[:16]
    hist = {s["id"]: s["history"] for s in sites}
    with HostedKumoRouteAdapter(os.environ["NV_DEV_KEY"]) as route:
        with RelationalClient(url=route.url, timeout=300) as client:
            t = time.perf_counter()
            # Backtest: graph cut at anchor 10-19; context anchor 10-12 -> target p2; predict anchor 10-19 (truth p3 held out of inputs)
            bt_df, bt_h = run(client, ANCH[1],
                              [{"ENTITY": s, "ANCHOR_TIMESTAMP": ANCH[0], "TARGET": float(hist[s][1])} for s in ids],
                              [{"ENTITY": s, "ANCHOR_TIMESTAMP": ANCH[1]} for s in ids])
            # Next-period forecast: graph up to as_of; context anchors 10-12, 10-19 -> targets p2, p3
            nx_df, nx_h = run(client, ANCH[2],
                              [{"ENTITY": s, "ANCHOR_TIMESTAMP": ANCH[i], "TARGET": float(hist[s][i + 1])} for s in ids for i in (0, 1)],
                              [{"ENTITY": s, "ANCHOR_TIMESTAMP": ANCH[2]} for s in ids])
            kumo["latency_s"] = round(time.perf_counter() - t, 3)
        kumo["hosted_calls"] = list(route.calls)
    def keyed(df):
        assert not df.duplicated(["ENTITY"]).any(), "duplicate keys"
        assert set(df["ENTITY"]) == set(ids), "missing/extra keys"
        out = {r.ENTITY: float(r.PREDICTION) for r in df.itertuples()}
        assert all(pd.notna(v) and abs(v) < 1e9 for v in out.values())
        return out
    btp = keyed(bt_df)
    kumo["backtest_origin_p2"] = {s: {"pred_p3": btp[s], "actual_p3": hist[s][2], "abs_err": abs(btp[s] - hist[s][2])} for s in ids}
    kumo["backtest_MAE"] = sum(v["abs_err"] for v in kumo["backtest_origin_p2"].values()) / len(ids)
    kumo["next_period_forecast"] = keyed(nx_df)
    kumo["graph_fingerprints"] = {"backtest_demand_sha16": bt_h, "forecast_demand_sha16": nx_h}
    kumo["output_columns"] = list(nx_df.columns)
    kumo["status"] = "pass"
except Exception as e:
    kumo["status"] = "blocked_or_failed"; kumo["error"] = f"{type(e).__name__}: {str(e)[:500]}"

out = {"scenario_sha256": sha, "evidence_class": "advisory forecast (modeled), not firm orders",
       "target": "site demand units in the period ending need_by (placeholder anchor)",
       "firm_orders_due_for_reference": {s["id"]: s["orders_due"] for s in sites}, "cpu": cpu, "kumo": kumo}
print(write("q4_forecasts.json", out))
print(json.dumps({m: (v["backtest_MAE"], v["next_period_forecast"]) for m, v in cpu["methods"].items()}))
print(kumo.get("status"), kumo.get("error"), kumo.get("backtest_MAE"), kumo.get("next_period_forecast"))
