# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 - inventory of approved inputs (scenario.json) with validation.
Backend: pandas 2.x on CPU (CPU analog of cuDF; same column ops would run under cudf.pandas).
Also ranks scenario passages against Q1 sub-questions with the hosted NVIDIA rerank model (retrieval aid only).
Outputs: outputs/q1_sites.csv, outputs/q1_cases.csv, outputs/q1_documents.csv, outputs/q1_inventory.json,
         outputs/q1_rerank_passages.json
"""
import hashlib, json, os, time, urllib.request
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
OUT = RUN / "outputs"
raw = (RUN / "scenario.json").read_bytes()
S = json.loads(raw)
BACKEND = {"dataframe": f"pandas {pd.__version__} (CPU analog of cuDF; cuDF not installed, no GPU)"}

sites = pd.DataFrame([{"site": s["id"], "stock_units": s["stock"], "orders_due_units": s["orders_due"],
                       "history_p1": s["history"][0], "history_p2": s["history"][1], "history_p3": s["history"][2],
                       "current_plan_units": S["current_plan"].get(s["id"])} for s in S["sites"]])
cases = pd.DataFrame([{"case": k, "supply_units": v["supply"], "premium_usd": v["premium_usd"], "basis": v["basis"]}
                      for k, v in S["cases"].items()])
docs = pd.DataFrame(S["documents"])

# Validation gates (cudf-data-preparation style)
checks = {
    "site_key_unique": bool(not sites["site"].duplicated().any()),
    "site_key_nonnull": bool(sites["site"].notna().all()),
    "plan_keys_match_sites": sorted(S["current_plan"]) == sorted(sites["site"]),
    "no_null_measures": bool(sites.drop(columns="site").notna().all().all()),
    "nonnegative_measures": bool((sites.drop(columns="site") >= 0).all().all()),
    "history_length_3": all(len(s["history"]) == 3 for s in S["sites"]),
    "current_plan_total_equals_baseline_supply": int(sites["current_plan_units"].sum()) == S["cases"]["baseline"]["supply"],
    "dates_ordered_asof_receipt_needby": S["as_of"] < S["receipt_on"] < S["need_by"],
    "case_key_unique": bool(not cases["case"].duplicated().any()),
    "edge_endpoints_known": all(a in {S["vendor"], "hub"} | set(sites["site"]) and b in {"hub"} | set(sites["site"])
                                for a, b in S["edges"]),
}
assert all(checks.values()), checks

totals = {"stock_units": int(sites.stock_units.sum()), "orders_due_units": int(sites.orders_due_units.sum()),
          "net_need_before_new_supply_units": int((sites.orders_due_units - sites.stock_units).clip(lower=0).sum())}

missing = [
    "No real supplier confirmation: N1 (12 units) is a synthetic planning note, not a supplier confirmation.",
    "Expedite (N2) is a synthetic option, not a quote or booking; availability must be confirmed before selection.",
    "Shortfall case (8 units) is an assumption, not a supplier statement.",
    "Orders are 'sampled' firm orders known at as_of; completeness of the order book is not established.",
    "Only 3 history periods per site; no held-out future labels or forecast-accuracy evidence.",
    "No transfers, WIP, yield, production/capacity model, lead-time variability or in-transit data.",
    "No economic value-of-service, penalty or site priority supplied; no operational authorization.",
    "Hub capacity / hub-to-site lead times not given; receipt_on 2026-11-01 vs need_by 2026-11-02 leaves one day, assumed sufficient.",
    "Timing of the 4 expedited units is only 'before due date'; exact date not given.",
]

out = {"source": "scenario.json", "source_sha256": hashlib.sha256(raw).hexdigest(), "backend": BACKEND,
       "dates": {k: S[k] for k in ["as_of", "receipt_on", "need_by"]}, "vendor": S["vendor"], "edges": S["edges"],
       "definitions": S["definitions"], "validation": checks, "totals": totals,
       "evidence_classes": {"stock": "observed source fact (scenario.json sites[].stock)",
                            "orders_due": "firm sampled orders (scenario.json sites[].orders_due)",
                            "history": "observed completed periods; input to advisory forecast only",
                            "current_plan": "equal-share proposal, not approved",
                            "cases": "baseline from synthetic note N1; shortfall and expedite are assumptions",
                            "documents": "synthetic notes; authority as stated"},
       "missing_or_uncertain": missing}
sites.to_csv(OUT / "q1_sites.csv", index=False)
cases.to_csv(OUT / "q1_cases.csv", index=False)
docs.to_csv(OUT / "q1_documents.csv", index=False)
(OUT / "q1_inventory.json").write_text(json.dumps(out, indent=2))

# --- Rerank: which approved passages answer each Q1 sub-question (retrieval aid, not evidence of truth)
passages = [f"{d['id']}: {d['text']} Authority: {d['authority']}" for d in S["documents"]]
passages += [f"definition {k}: {v}" for k, v in S["definitions"].items()]
passages += [f"case {k}: supply {v['supply']}, premium USD {v['premium_usd']}. {v['basis']}" for k, v in S["cases"].items()]
passages += [f"history_scope: {S['history_scope']}"]
queries = ["Is the reduced supplier shipment quantity confirmed by the supplier?",
           "What authority does the expedite option have and what must be confirmed?",
           "What limitations or missing data affect the allocation decision?",
           "Is there evidence about forecast accuracy?"]
model = json.loads((RUN / "models.json").read_text())["rerank"]["model"]
rr = {"backend": f"NVIDIA hosted rerank {model} via {os.environ.get('NVIDIA_INFERENCE_ENDPOINT')}/rerank",
      "purpose": "rank approved scenario passages per Q1 sub-question; retrieval aid only", "results": []}
for q in queries:
    try:
        body = json.dumps({"model": model, "query": q, "documents": passages}).encode()
        req = urllib.request.Request(os.environ["NVIDIA_INFERENCE_ENDPOINT"].rstrip("/") + "/rerank", data=body,
                                     headers={"Authorization": "Bearer " + os.environ["NVIDIA_INFERENCE_API_KEY"],
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read())
        ranked = sorted(resp["results"], key=lambda x: -x.get("relevance_score", x.get("score", 0)))
        rr["results"].append({"query": q, "top3": [{"rank": i + 1, "passage": passages[x["index"]],
                                                     "score": x.get("relevance_score", x.get("score"))}
                                                    for i, x in enumerate(ranked[:3])], "response_id": resp.get("id")})
    except Exception as e:
        rr["results"].append({"query": q, "error": f"{type(e).__name__}: {str(e)[:200]}"})
(OUT / "q1_rerank_passages.json").write_text(json.dumps(rr, indent=2))
print(sites.to_string(index=False)); print(cases.to_string(index=False)); print(json.dumps(totals))
for r in rr["results"]:
    print(r["query"], "->", [t["passage"][:60] for t in r.get("top3", [])] or r.get("error"))
