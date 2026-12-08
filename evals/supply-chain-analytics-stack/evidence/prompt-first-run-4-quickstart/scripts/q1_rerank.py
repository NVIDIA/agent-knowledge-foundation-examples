# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: rank the scenario's supplier notes and definitions against each analysis question using the
hosted NVIDIA rerank model (plain HTTP). This is retrieval evidence only; numbers come from scenario.json.
Credentials are read from the environment and never written.
Output: outputs/q1_rerank.json
"""
import json
import os
import time
import urllib.request

from common import RUN_DIR, load_scenario, sha256_obj, write_json

sc = load_scenario()
models = json.loads((RUN_DIR / "models.json").read_text())
model = models["rerank"]["model"]
endpoint = os.environ["NVIDIA_INFERENCE_ENDPOINT"].rstrip("/")

passages = [{"id": d["id"], "text": f"{d['text']} Authority: {d['authority']}"} for d in sc["documents"]]
passages += [{"id": f"def:{k}", "text": f"{k}: {v}"} for k, v in sc["definitions"].items()]
passages.append({"id": "history_scope", "text": sc["history_scope"]})

queries = {
    "q1": "What supply, stock and orders do we have, and how authoritative is the supplier information?",
    "q3": "Which sites fall short of due orders and why?",
    "q4": "Can the demand history support a forecast with known accuracy?",
    "q5": "What if the supplier cut is deeper, or we pay to expedite?",
    "q6": "What must a human confirm before acting on the allocation?",
}

results, calls = {}, []
for qid, q in queries.items():
    body = json.dumps({"model": model, "query": q, "documents": [p["text"] for p in passages]}).encode()
    req = urllib.request.Request(
        f"{endpoint}/rerank",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['NVIDIA_INFERENCE_API_KEY']}"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            payload = json.loads(r.read())
        status = "ok"
    except Exception as exc:  # noqa: BLE001
        payload, status = {"error": f"{type(exc).__name__}: {exc}"}, "error"
    calls.append({"query_id": qid, "status": status, "latency_s": round(time.perf_counter() - t0, 3)})
    if status != "ok":
        results[qid] = payload
        continue
    ranked = payload.get("rankings") or payload.get("results") or payload.get("data") or []
    rows = []
    for item in ranked:
        idx = item.get("index")
        score = item.get("logit", item.get("relevance_score", item.get("score")))
        rows.append({"passage_id": passages[idx]["id"], "score": score})
    results[qid] = {"query": q, "ranking": rows, "raw_keys": sorted(payload.keys())}

write_json(
    "q1_rerank.json",
    {
        "backend": {"service": "NVIDIA hosted inference /rerank", "model": model, "endpoint_host": endpoint.split("//")[-1].split("/")[0], "credential_recorded": False},
        "passages": passages,
        "passages_sha256": sha256_obj(passages),
        "calls": calls,
        "results": results,
        "note": "Ranking orders evidence for reading; it does not change any quantity or authority label.",
    },
)
for qid, r in results.items():
    print(qid, [(x["passage_id"], round(x["score"], 2)) for x in r.get("ranking", [])[:4]] if "ranking" in r else r)
