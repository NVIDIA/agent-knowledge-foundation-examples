# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: parse the approved supplier-update images (documents/N1.png, N2.png) with
NVIDIA Nemotron Parse via the NeMo Retriever SDK, then compare to scenario.json text.

Run with: /Users/cafzal/Documents/nvidia-libraries/auto-ontology/.venv/bin/python scripts/q1_parse_documents.py
Backend: hosted NVIDIA inference endpoint (nvidia/nvidia/nemotron-3.5-parse). Credentials read from env, never written.
"""
import base64, hashlib, json, os, re, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "q1_document_parse.json"
scenario = json.loads((ROOT / "scenario.json").read_text())

endpoint = os.environ.get("NVIDIA_INFERENCE_ENDPOINT", "").rstrip("/")
api_key = os.environ.get("NVIDIA_INFERENCE_API_KEY", "")
MODEL = "nvidia/nvidia/nemotron-3.5-parse"


def norm(s: str) -> str:
    s = re.sub(r"[*_#`\\]", "", s or "")
    return re.sub(r"\s+", " ", s).strip().lower()


receipt = {"script": "scripts/q1_parse_documents.py", "model": MODEL,
           "backend": "hosted NVIDIA inference endpoint via nemo_retriever nemotron_parse_pages (remote)",
           "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "documents": []}

if not endpoint or not api_key:
    receipt["status"] = "BLOCKED: NVIDIA_INFERENCE_ENDPOINT / NVIDIA_INFERENCE_API_KEY missing"
    OUT.write_text(json.dumps(receipt, indent=2)); sys.exit(1)

from nemo_retriever.operators.extract.parse.nemotron_parse import nemotron_parse_pages

for doc in scenario["documents"]:
    p = ROOT / "documents" / f"{doc['id']}.png"
    raw = p.read_bytes()
    df = pd.DataFrame([{"page_image": {"image_b64": base64.b64encode(raw).decode()}, "page_number": 1}])
    t0 = time.perf_counter()
    rec = {"id": doc["id"], "path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest()}
    try:
        res = nemotron_parse_pages(df, invoke_url=endpoint + "/chat/completions", api_key=api_key,
                                   nemotron_parse_model=MODEL, extract_text=True)
        text = res["text"].iloc[0] if "text" in res.columns else None
        meta = res["metadata"].iloc[0] if "metadata" in res.columns else None
        rec["parsed_text"] = text
        rec["error"] = (meta or {}).get("error") if isinstance(meta, dict) else None
    except Exception as e:  # keep failure as evidence
        rec["parsed_text"] = None
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["latency_s"] = round(time.perf_counter() - t0, 2)
    pt = norm(rec.get("parsed_text") or "")
    rec["scenario_text"] = doc["text"]
    rec["scenario_authority"] = doc["authority"]
    rec["text_match"] = norm(doc["text"]) in pt
    rec["authority_match"] = norm(doc["authority"]) in pt
    # numbers stated in the parsed document
    rec["numbers_in_parse"] = re.findall(r"\d+", rec.get("parsed_text") or "")
    receipt["documents"].append(rec)

receipt["status"] = "OK" if all(d["text_match"] and d["authority_match"] for d in receipt["documents"]) else "MISMATCH_OR_ERROR"
OUT.write_text(json.dumps(receipt, indent=2, default=str))
print(json.dumps({k: v for k, v in receipt.items()}, indent=2, default=str))
