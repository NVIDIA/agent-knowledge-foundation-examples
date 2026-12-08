# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4 (relational prediction arm): hosted NVIDIA Kumo relational regression of next-period site demand.

Run: /Users/cafzal/Documents/nvidia-libraries/.envs/kumo-latest/bin/python scripts/q4_kumo_forecast.py
Client: kumo-relational-client (RelationalClient) through the loopback HostedKumoRouteAdapter.
Graph: sites(site_id PK) <- demand(demand_id PK, site_id FK, period_end time column, units).
Task: regression, entity_table=sites, TARGET = units in the period that follows ANCHOR_TIMESTAMP.
ASSUMED synthetic calendar (scenario gives only period indices): weekly periods, row timestamp = Sunday
before the period-end Monday; period 3 ends at as_of 2026-10-26, period 4 ends 2026-11-02 (need_by).
Two runs: (a) one-step backtest predicting period 3 with context targets from periods 1-2 only;
(b) next-period (period 4) prediction at anchor = as_of with context targets periods 1-3.
Kumo output is modeled evidence, joined by ENTITY, never by row position.
"""
import hashlib, importlib.metadata, json, os, sys, time, traceback
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WT = "/Users/cafzal/Documents/analytics-mvp-worktree"
sys.path[:0] = [WT, WT + "/scripts"]
sc = json.loads((ROOT / "scenario.json").read_text())

PERIOD_END = {1: "2026-10-12", 2: "2026-10-19", 3: "2026-10-26", 4: "2026-11-02"}  # assumption, see docstring
row_ts = {p: pd.Timestamp(d) - pd.Timedelta(days=1) for p, d in PERIOD_END.items()}
anchor_for = {p: pd.Timestamp(PERIOD_END[p - 1]) if p > 1 else pd.Timestamp("2026-10-05") for p in PERIOD_END}

sites = pd.DataFrame({"site_id": [s["id"] for s in sc["sites"]]})
demand = pd.DataFrame([{"demand_id": f"{s['id']}-p{i+1}", "site_id": s["id"], "period": i + 1,
                        "period_ts": row_ts[i + 1], "units": float(u)}
                       for s in sc["sites"] for i, u in enumerate(s["history"])])
hist = demand.set_index(["site_id", "period"])["units"]


def frames(target_periods, predict_period):
    ctx = pd.DataFrame([{"ENTITY": s, "ANCHOR_TIMESTAMP": anchor_for[p], "TARGET": float(hist[(s, p)])}
                        for p in target_periods for s in sites["site_id"]])
    prd = pd.DataFrame([{"ENTITY": s, "ANCHOR_TIMESTAMP": anchor_for[predict_period]} for s in sites["site_id"]])
    return ctx, prd


def fid(df):
    return hashlib.sha256(df.to_json(orient="records", date_format="iso").encode()).hexdigest()


rec = {"script": "scripts/q4_kumo_forecast.py", "backend": "hosted NVIDIA Kumo relational (API Catalog) via kumo-relational-client; CPU client",
       "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "calendar_assumption": PERIOD_END, "graph": {"tables": {"sites": len(sites), "demand": len(demand)},
       "edges": [["demand", "site_id", "sites"]], "demand_sha256": fid(demand)}, "runs": {}}
try:
    rec["client_version"] = importlib.metadata.version("kumo-relational-client")
except Exception:
    rec["client_version"] = None

api_key = os.environ.get("NV_DEV_KEY") or os.environ.get("NVIDIA_INFERENCE_API_KEY")
if not api_key:
    rec["status"] = "BLOCKED: no API key in environment"
else:
    try:
        from run_kumo_relbench import HostedKumoRouteAdapter
        from kumo_relational_client import RelationalClient, relational
        os.environ["KUMO_RELATIONAL_DISABLE_SESSIONS"] = "1"
        graph = relational.Graph([relational.LocalTable(sites, "sites", primary_key="site_id"),
                                  relational.LocalTable(demand, "demand", primary_key="demand_id", time_column="period_ts")],
                                 edges=[("demand", "site_id", "sites")])
        with HostedKumoRouteAdapter(api_key) as route:
            with RelationalClient(url=route.url, timeout=300) as client:
                model = client.relational(graph)
                for name, tp, pp in [("backtest_predict_p3", [1, 2], 3), ("forecast_p4", [1, 2, 3], 4)]:
                    ctx, prd = frames(tp, pp)
                    run = {"context_target_periods": tp, "predict_period": pp, "context_rows": len(ctx),
                           "predict_sha256": fid(prd), "anchor": str(anchor_for[pp])}
                    t0 = time.perf_counter()
                    try:
                        out = model.predict_task(context=ctx, predict=prd, task_type="regression", entity_table="sites",
                                                 time_column="ANCHOR_TIMESTAMP", random_seed=0, verbose=False)
                        out = pd.DataFrame(out)
                        assert not out.duplicated(["ENTITY"]).any(), "duplicate ENTITY rows"
                        keyed = prd.merge(out[["ENTITY", "PREDICTION"]], on="ENTITY", how="left", validate="one_to_one")
                        assert keyed["PREDICTION"].notna().all(), "missing prediction for an entity"
                        run["predictions"] = {r.ENTITY: float(r.PREDICTION) for r in keyed.itertuples()}
                        if pp == 3:
                            run["actual"] = {s: float(hist[(s, 3)]) for s in sites["site_id"]}
                            run["mae"] = sum(abs(run["predictions"][s] - run["actual"][s]) for s in run["actual"]) / 3
                        run["status"] = "OK"
                    except Exception as e:
                        run["status"] = f"FAILED: {type(e).__name__}: {str(e)[:800]}"
                    run["latency_s"] = round(time.perf_counter() - t0, 2)
                    rec["runs"][name] = run
            rec["hosted_calls"] = [{k: v for k, v in c.items() if "key" not in k.lower() and "auth" not in k.lower()}
                                   for c in route.calls]
        rec["status"] = "OK" if all(r["status"] == "OK" for r in rec["runs"].values()) else "PARTIAL_OR_FAILED"
    except Exception as e:
        rec["status"] = f"FAILED: {type(e).__name__}: {str(e)[:800]}"
        rec["traceback"] = traceback.format_exc()[-2000:]

rec["credential_recorded"] = False
(ROOT / "outputs" / "q4_kumo_forecast.json").write_text(json.dumps(rec, indent=2, default=str))
print(json.dumps(rec, indent=2, default=str)[:4000])
