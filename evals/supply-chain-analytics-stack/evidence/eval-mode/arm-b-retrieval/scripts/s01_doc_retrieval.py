# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find decision-relevant documents and extract their facts.

Retrieval: NVIDIA nemotron embed (cosine top-k) -> nemotron rerank, per query.
Control: deterministic full scan of all 1212 docs (template filter: 'Routine ...' boilerplate),
so retrieval recall can be checked rather than trusted.
Extraction: deterministic regex parsing of the retrieved documents (no LLM-generated facts)."""
import json, os, re, time, urllib.request
import numpy as np
from common import DATA, Timer, write_json

EP = os.environ.get("NVIDIA_INFERENCE_ENDPOINT", "").rstrip("/")
KEY = os.environ.get("NVIDIA_INFERENCE_API_KEY", "")
models = json.loads((DATA.parent / "models.json").read_text())
EMBED, RERANK = models["embed"]["model"], models["rerank"]["model"]

docs = {}
for p in sorted((DATA / "docs").glob("*.md")):
    docs[p.stem] = p.read_text()
ids = list(docs)


def post(route, body):
    req = urllib.request.Request(EP + route, data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as f:
                return json.load(f)
        except Exception as e:  # retry transient errors
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


QUERIES = {
    "supplier_revision": "formal supplier notice revising advance shipment notice (ASN) quantities due to an outage",
    "supplier_correction": "correction to an earlier supplier notice revising shipment quantities again",
    "expedite_quote": "expedite quotation: units, price per unit, delivery before need-by date, validity date",
    "priority_contract": "contract amendment designating a customer as a priority-one account",
    "data_definitions": "SOP data definitions for usable stock, firm demand, order status and current allocation plan",
    "informal_warning": "informal email from supplier warning about shortages next week",
}

t = Timer()
receipt = {"embed_model": EMBED, "rerank_model": RERANK, "endpoint": EP, "status": "ok"}
retrieved = {}
try:
    te = Timer()
    vecs = []
    for i in range(0, len(ids), 32):
        batch = ["passage: " + docs[d][:2000] for d in ids[i:i + 32]]
        r = post("/embeddings", {"model": EMBED, "input": batch})
        vecs += [x["embedding"] for x in sorted(r["data"], key=lambda x: x["index"])]
    D = np.array(vecs, dtype=np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    receipt["embed_seconds"] = te.s()
    tr = Timer()
    for qn, q in QUERIES.items():
        qv = np.array(post("/embeddings", {"model": EMBED, "input": ["query: " + q]})["data"][0]["embedding"], dtype=np.float32)
        qv /= np.linalg.norm(qv)
        sims = D @ qv
        top = np.argsort(-sims)[:25]
        cand = [ids[j] for j in top]
        rr = post("/rerank", {"model": RERANK, "query": q, "documents": [docs[c][:3000] for c in cand]})
        ranked = sorted(rr["results"], key=lambda x: -x["relevance_score"])
        retrieved[qn] = [{"doc": cand[x["index"]], "title": docs[cand[x["index"]]].splitlines()[0][2:],
                          "rerank_score": round(x["relevance_score"], 3),
                          "cosine": round(float(sims[top[x["index"]]]), 4)} for x in ranked[:5]]
    receipt["rerank_seconds"] = tr.s()
except Exception as e:
    receipt["status"] = f"BLOCKED: {type(e).__name__}: {e}"

# ---- deterministic full-scan control ----
nonroutine = [d for d in ids if not re.search(r"^Routine ", docs[d], re.M)]
top1 = {qn: v[0]["doc"] for qn, v in retrieved.items()}
top5 = set(x["doc"] for v in retrieved.values() for x in v)
recall = {"nonroutine_docs": len(nonroutine), "found_in_any_top5": len(set(nonroutine) & top5),
          "missed": sorted(set(nonroutine) - top5)}

# ---- extraction ----
def meta(d):
    txt = docs[d]
    return {"doc": d, "title": txt.splitlines()[0][2:],
            "from": re.search(r"^From: (.*)$", txt, re.M).group(1),
            "date": re.search(r"^Date: (.*)$", txt, re.M).group(1)}

facts = {"asn_revisions": [], "asn_corrections": [], "quotes": [], "priority_amendments": [], "definitions": [], "other": []}
for d in nonroutine:
    txt, m = docs[d], meta(d)
    if "Formal notice" in m["title"]:
        rows = re.findall(r"ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units", txt)
        facts["asn_revisions"].append({**m, "authority": "formal supplier notice; states 'Quantities are binding for planning'",
                                        "rows": [{"asn_id": int(a), "hub_cd": h, "item_cd": i, "qty_before": int(b), "qty_after": int(c)} for a, h, i, b, c in rows]})
    elif m["title"].startswith("Correction"):
        rows = re.findall(r"ASN (\d+): (\d+) units", txt)
        facts["asn_corrections"].append({**m, "authority": "formal supplier correction R1 to KCL-2026-118 (later-dated, supersedes for listed ASNs; 'All other revisions stand')",
                                          "rows": [{"asn_id": int(a), "qty_after": int(q)} for a, q in rows]})
    elif "Expedite quotation" in m["title"]:
        g = re.search(r"expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d{2}-\d{2})", txt, re.S)
        facts["quotes"].append({**m, "units": int(g.group(1)), "family": g.group(2).upper(), "usd_per_unit": int(g.group(3)),
                                "valid_until": g.group(4), "supplier": m["from"].replace(" Sales", ""),
                                "valid_on_need_by": g.group(4) >= "2026-11-02"})
    elif "Amendment" in m["title"]:
        g = re.search(r"Effective (\d{4}-\d{2}-\d{2}), (.+?) (?:is designated|becomes) a priority-one account", txt)
        facts["priority_amendments"].append({**m, "customer": g.group(2), "effective": g.group(1),
                                             "in_force_on_need_by": g.group(1) <= "2026-11-02", "text": txt.split("\n\n", 2)[-1].strip()})
    elif m["title"].startswith("SOP"):
        facts["definitions"].append({**m, "text": txt.split("\n\n", 2)[-1].strip()})
    else:
        facts["other"].append({**m, "text": txt.split("\n\n", 2)[-1].strip()})

backend = f"NVIDIA inference API ({EMBED} embed + {RERANK} rerank) for retrieval; numpy cosine on CPU; regex extraction on CPU"
write_json("doc_retrieval.json", {"receipt": receipt, "queries": QUERIES, "top5": retrieved, "top1": top1,
                                   "full_scan_control": recall}, backend, t.s())
write_json("doc_facts.json", facts, "python re (CPU) over full-scan of data/docs", t.s())
print(json.dumps({"receipt": receipt, "top1": top1, "recall": recall}, indent=1))
