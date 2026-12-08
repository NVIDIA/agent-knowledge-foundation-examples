# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4b: hosted Kumo relational regression of next-period site demand (comparison arm).

Run with: /Users/cafzal/Documents/nvidia-libraries/.envs/kumo-latest/bin/python scripts/q4_kumo_forecast.py
Route: kumo-relational-client RelationalClient -> loopback HostedKumoRouteAdapter -> NVIDIA API Catalog.

ASSUMPTION (not in scenario.json): the three history periods are mapped to hypothetical weekly
period-end dates 2026-10-11, 2026-10-18, 2026-10-25 so Kumo has a time column. The scenario gives
no period dates. Target for an anchor t = demand of the period ending t + 7 days.
Only 9 history rows / 6 labelled examples: this is an integration + comparison receipt, not
predictive-quality evidence. Credentials are never written.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import sys
import time
import traceback

import pandas as pd

sys.path[:0] = ["/Users/cafzal/Documents/analytics-mvp-worktree", "/Users/cafzal/Documents/analytics-mvp-worktree/scripts"]
from common import load_scenario, scenario_identity, runtime_identity, write_json, OUT, now_utc  # noqa: E402

s = load_scenario()
PERIOD_END = {1: "2026-10-11", 2: "2026-10-18", 3: "2026-10-25"}
NEXT_END = "2026-11-01"
hist = pd.DataFrame([{"demand_id": f"{x['id']}-p{i+1}", "site_id": x["id"],
                      "period_end": pd.Timestamp(PERIOD_END[i + 1]), "demand": float(v)}
                     for x in s["sites"] for i, v in enumerate(x["history"])])
sites = pd.DataFrame({"site_id": [x["id"] for x in s["sites"]]})


def label_rows(anchor_periods):
    rows = []
    for p in anchor_periods:
        for site, h in hist.groupby("site_id"):
            nxt = h[h.period_end == pd.Timestamp(PERIOD_END[p]) + pd.Timedelta(days=7)]
            rows.append({"ENTITY": site, "ANCHOR_TIMESTAMP": pd.Timestamp(PERIOD_END[p]),
                         "TARGET": float(nxt.demand.iloc[0])})
    return pd.DataFrame(rows)


def ident(df):
    return hashlib.sha256(df.to_json(orient="records", date_format="iso").encode()).hexdigest()


receipt = {"backend": "Kumo relational (hosted NVIDIA API Catalog, kumo-relational-client CPU client)",
           "generated_at": now_utc(), "source": scenario_identity(), "runtime": runtime_identity(),
           "assumption_period_calendar": PERIOD_END, "credential_env": "NV_DEV_KEY", "credential_recorded": False,
           "task_type": "regression", "entity_table": "sites", "runs": []}
try:
    from kumo_relational_client import RelationalClient, relational
    from run_kumo_relbench import HostedKumoRouteAdapter
    receipt["client_version"] = importlib.metadata.version("kumo-relational-client")
    os.environ["KUMO_RELATIONAL_DISABLE_SESSIONS"] = "1"

    def graph_for(cutoff):
        h = hist[hist.period_end <= pd.Timestamp(cutoff)].copy()
        return relational.Graph([relational.LocalTable(sites.copy(), "sites", primary_key="site_id"),
                                 relational.LocalTable(h, "demand", primary_key="demand_id", time_column="period_end")],
                                edges=[("demand", "site_id", "sites")]), len(h)

    runs = {
        # backtest: graph and labels contain nothing after period 2; predict period 3 (held out)
        "backtest_predict_period3": dict(cutoff=PERIOD_END[2], context=label_rows([1]),
                                         predict=pd.DataFrame({"ENTITY": sites.site_id, "ANCHOR_TIMESTAMP": pd.Timestamp(PERIOD_END[2])})),
        "forecast_next_period": dict(cutoff=PERIOD_END[3], context=label_rows([1, 2]),
                                     predict=pd.DataFrame({"ENTITY": sites.site_id, "ANCHOR_TIMESTAMP": pd.Timestamp(PERIOD_END[3])})),
    }
    with HostedKumoRouteAdapter(os.environ["NV_DEV_KEY"]) as route:
        with RelationalClient(url=route.url) as client:
            for name, r in runs.items():
                g, nrows = graph_for(r["cutoff"])
                t0 = time.perf_counter()
                entry = {"run": name, "graph_cutoff": r["cutoff"], "graph_demand_rows": nrows,
                         "context_rows": len(r["context"]), "context_sha256": ident(r["context"]),
                         "predict_sha256": ident(r["predict"])}
                try:
                    out = client.relational(g).predict_task(context=r["context"], predict=r["predict"],
                                                            task_type="regression", entity_table="sites",
                                                            time_column="ANCHOR_TIMESTAMP", random_seed=7)
                    frame = getattr(out, "prediction", out)
                    frame = pd.DataFrame(frame)
                    assert not frame.duplicated(["ENTITY"]).any() and set(frame.ENTITY) == set(sites.site_id)
                    entry["status"] = "pass"
                    entry["predictions"] = [{"site": e, "prediction_items": float(p)} for e, p in
                                            frame.sort_values("ENTITY")[["ENTITY", "PREDICTION"]].itertuples(index=False)]
                    if name.startswith("backtest"):
                        actual = hist[hist.period_end == pd.Timestamp(PERIOD_END[3])].set_index("site_id").demand
                        errs = {d["site"]: abs(d["prediction_items"] - actual[d["site"]]) for d in entry["predictions"]}
                        entry["abs_error"] = errs; entry["mae_items"] = sum(errs.values()) / len(errs)
                except Exception as e:
                    entry["status"] = "blocked"; entry["error"] = f"{type(e).__name__}: {str(e)[:400]}"
                entry["latency_seconds"] = round(time.perf_counter() - t0, 3)
                receipt["runs"].append(entry)
        receipt["hosted_calls"] = list(route.calls)
    receipt["status"] = "pass" if all(r["status"] == "pass" for r in receipt["runs"]) else "partial_or_blocked"
except Exception as e:
    receipt["status"] = "blocked"; receipt["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    receipt["trace_tail"] = traceback.format_exc().splitlines()[-4:]
write_json("q4_kumo_receipt.json", receipt)
print(json.dumps({k: v for k, v in receipt.items() if k in ("status", "runs", "error", "hosted_calls")}, indent=1, default=str))
