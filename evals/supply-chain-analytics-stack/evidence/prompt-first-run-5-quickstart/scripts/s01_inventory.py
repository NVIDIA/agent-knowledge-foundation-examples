# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: gather stock, firm due orders, supply cases and supplier notes; validate; rank notes by relevance (NVIDIA rerank)."""
import json, os, urllib.request
import pandas as pd
from common import load, sites_frame, dump, BACKEND_DF, ROOT
s, sha = load()
sites = sites_frame(s)
# validations at grain site
checks = {
    "rows": len(sites), "distinct_sites": int(sites.site.nunique()),
    "duplicate_site_keys": int(sites.site.duplicated().sum()),
    "null_cells": int(sites.isna().sum().sum()),
    "negative_values": int((sites[["stock", "orders_due"]] < 0).sum().sum()),
    "plan_keys_match_sites": sorted(s["current_plan"]) == sorted(sites.site),
    "edge_site_keys_match": sorted(d for o, d in s["edges"] if o == "hub") == sorted(sites.site),
    "history_lengths": {r["id"]: len(r["history"]) for r in s["sites"]},
    "dates_ordered_asof<receipt<need_by": s["as_of"] < s["receipt_on"] < s["need_by"],
}
assert checks["duplicate_site_keys"] == 0 and checks["null_cells"] == 0 and checks["plan_keys_match_sites"]
cases = pd.DataFrame([{"case": k, **v} for k, v in s["cases"].items()])
totals = {"stock_total": int(sites.stock.sum()), "orders_due_total": int(sites.orders_due.sum()),
          "net_firm_requirement_total": int((sites.orders_due - sites.stock).clip(lower=0).sum()),
          "current_plan_total": sum(s["current_plan"].values())}
# Rerank supplier notes against the questions the decision depends on (evidence retrieval, not a fact source)
ep = os.environ["NVIDIA_INFERENCE_ENDPOINT"].rstrip("/"); key = os.environ["NVIDIA_INFERENCE_API_KEY"]
model = json.load(open(ROOT / "models.json"))["rerank"]["model"]
docs = [f'{d["id"]}: {d["text"]} [authority: {d["authority"]}]' for d in s["documents"]]
queries = ["How many items will the supplier ship next week?",
           "Is there a paid option to get extra items before the due date, and is it confirmed?",
           "Has the supplier formally confirmed the shipment quantity?"]
rerank = []
for q in queries:
    req = urllib.request.Request(ep + "/rerank", data=json.dumps({"model": model, "query": q, "documents": docs}).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            js = json.loads(r.read())
        ranks = sorted(js.get("rankings", js.get("results", js.get("data", []))),
                       key=lambda x: -x.get("logit", x.get("relevance_score", x.get("score", 0))))
        rerank.append({"query": q, "ranking": [{"doc": s["documents"][x["index"]]["id"],
                        "score": x.get("logit", x.get("relevance_score", x.get("score")))} for x in ranks]})
    except Exception as e:
        rerank.append({"query": q, "error": f"{type(e).__name__}: {str(e)[:200]}"})
out = {"backend": BACKEND_DF, "rerank_backend": f"NVIDIA hosted rerank {model} (HTTP /rerank)",
       "source": "scenario.json", "scenario_sha256": sha,
       "dates": {k: s[k] for k in ["as_of", "receipt_on", "need_by"]},
       "sites": sites.to_dict("records"), "history": {r["id"]: r["history"] for r in s["sites"]},
       "current_plan": s["current_plan"], "cases": cases.to_dict("records"), "documents": s["documents"],
       "definitions": s["definitions"], "totals": totals, "validation": checks, "rerank": rerank,
       "evidence_classes": {"observed_inputs": ["stock", "orders_due (firm, sampled)", "history"],
                             "assumptions": ["cases.shortfall", "cases.expedite", "N1 quantity (synthetic note)", "N2 option (synthetic)"],
                             "proposal_not_approved": ["current_plan (equal share)"]}}
print(json.dumps({k: out[k] for k in ["totals", "validation", "rerank"]}, indent=2))
dump("s01_inventory.json", out)
