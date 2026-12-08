# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: hosted NeMo Retriever rerank (CPU client -> NVIDIA hosted endpoint) over scenario text passages.
Run with the auto-ontology venv. Scores rank passage relevance only; they do not establish truth/authority."""
import json, os, sys, time, hashlib, importlib.metadata
sys.path.insert(0, os.path.dirname(__file__))
from common import load, write
from nemo_retriever.operators.rerank import rerank_hits

URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-nemotron-rerank-vl-1b-v2/reranking"
MODEL = "nvidia/llama-nemotron-rerank-vl-1b-v2"
sc, sha = load()
hits = [{"id": d["id"], "text": d["text"] + " Authority: " + d["authority"]} for d in sc["documents"]]
hits += [{"id": f"definition:{k}", "text": f"{k}: {v}"} for k, v in sc["definitions"].items()]
hits += [{"id": f"case:{k}", "text": f"Case {k}: supply {v['supply']}, premium USD {v['premium_usd']}. {v['basis']}"} for k, v in sc["cases"].items()]
hits.append({"id": "history_scope", "text": sc["history_scope"]})
queries = {
    "supply_signal": "How many items will the supplier ship next week and is that confirmed?",
    "expedite": "What does expediting cost and is the extra supply available?",
    "forecast_evidence": "What demand history and accuracy evidence is available for forecasting?",
}
receipt = {"backend": "NeMo Retriever hosted rerank", "endpoint": URL, "model": MODEL,
           "client": "nemo-retriever " + importlib.metadata.version("nemo-retriever"),
           "execution": "CPU client; hosted inference", "scenario_sha256": sha,
           "passages": len(hits), "credential_recorded": False, "results": {}}
try:
    for name, q in queries.items():
        t = time.perf_counter()
        ranked = rerank_hits(q, [dict(h) for h in hits], rerank_invoke_url=URL, model_name=MODEL,
                             api_key=os.environ["NV_DEV_KEY"])
        receipt["results"][name] = {"query": q, "latency_s": round(time.perf_counter() - t, 3),
                                    "ranking": [{"id": h["id"], "score": h["_rerank_score"]} for h in ranked]}
    receipt["status"] = "pass"
except Exception as e:  # report as blocker, never invent
    receipt["status"] = "blocked"; receipt["error"] = f"{type(e).__name__}: {str(e)[:300]}"
print(write("q1_rerank_receipt.json", receipt))
print(json.dumps({k: [r["id"] for r in v["ranking"][:3]] for k, v in receipt["results"].items()}, indent=1), receipt["status"])
