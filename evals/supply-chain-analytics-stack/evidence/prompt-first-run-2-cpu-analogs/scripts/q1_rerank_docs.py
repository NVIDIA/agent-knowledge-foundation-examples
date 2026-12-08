# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 (supporting): rank the two supplier notes by relevance to the decision questions
using hosted NeMo Retriever rerank (CPU client calling a hosted NVIDIA endpoint).

Run with: /Users/cafzal/Documents/nvidia-libraries/auto-ontology/.venv/bin/python scripts/q1_rerank_docs.py
Relevance scores are retrieval evidence only; they do not change the authority of a note.
"""
from __future__ import annotations

import importlib.metadata
import os
import time
import traceback

from common import load_scenario, scenario_identity, runtime_identity, write_json, now_utc

URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/llama-nemotron-rerank-vl-1b-v2/reranking"
MODEL = "nvidia/llama-nemotron-rerank-vl-1b-v2"
QUERIES = [
    "How many items will the supplier ship next week?",
    "Can we pay to get extra items before the due date, and is it confirmed?",
]
s = load_scenario()
hits = [{"id": d["id"], "text": d["text"], "authority": d["authority"]} for d in s["documents"]]
receipt = {"backend": "NeMo Retriever rerank (hosted NVIDIA endpoint, CPU client)", "endpoint": URL, "model": MODEL,
           "generated_at": now_utc(), "source": scenario_identity(), "runtime": runtime_identity(),
           "credential_env": "NV_DEV_KEY", "credential_recorded": False, "results": []}
try:
    receipt["nemo_retriever_version"] = importlib.metadata.version("nemo-retriever")
    from nemo_retriever.operators.rerank import rerank_hits
    for q in QUERIES:
        t0 = time.perf_counter()
        ranked = rerank_hits(q, [dict(h) for h in hits], rerank_invoke_url=URL, model_name=MODEL,
                             api_key=os.environ["NV_DEV_KEY"])
        receipt["results"].append({
            "query": q, "latency_seconds": round(time.perf_counter() - t0, 3),
            "ranking": [{k: v for k, v in r.items() if k in ("id", "authority") or "score" in k.lower() or "logit" in k.lower()}
                        for r in ranked]})
    receipt["status"] = "pass"
except Exception as e:  # report as blocker, never invent a ranking
    receipt["status"] = "blocked"
    receipt["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    receipt["trace_tail"] = traceback.format_exc().splitlines()[-3:]
write_json("q1_rerank_receipt.json", receipt)
print(receipt["status"], receipt.get("results") or receipt.get("error"))
