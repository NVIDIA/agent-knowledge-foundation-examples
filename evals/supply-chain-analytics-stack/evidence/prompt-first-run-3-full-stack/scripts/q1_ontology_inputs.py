# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: gather inputs from the Auto-Ontology catalog (database supply_mvp) and reconcile with scenario.json.

Run (Auto-Ontology native CPU runtime):
  cd /Users/cafzal/Documents/analytics-mvp-runs/ose-latest && set -a && . ./.env && set +a && \
  .venv/bin/python /Users/cafzal/Documents/analytics-mvp-runs/run3-full-stack/scripts/q1_ontology_inputs.py

Two evidence paths, kept separate:
  A. read-only SELECT * of every catalog table through the supply_mvp connector (deterministic rows);
  B. native text-to-SQL answers (stream_agent_response) -> SQL + answer, treated as proposals to verify.
scenario.json remains the approved source; any disagreement is reported, not resolved silently.
"""
import json, time, traceback
from pathlib import Path

ROOT = Path("/Users/cafzal/Documents/analytics-mvp-runs/run3-full-stack")
OUT = ROOT / "outputs"
scenario = json.loads((ROOT / "scenario.json").read_text())

from auto_ontology.connectors import get_connectors
from auto_ontology.utils import get_data_objects_retriever, get_semantic_objects_retriever
from auto_ontology.retrieval.text_to_sql.main import stream_agent_response

conns = [c for c in get_connectors() if getattr(c, "database_name", None) == "supply_mvp"]
receipt = {"script": "scripts/q1_ontology_inputs.py", "backend": "Auto-Ontology native (CPU), connector supply_mvp",
           "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
if not conns:
    receipt["status"] = "BLOCKED: supply_mvp connector not found"
    (OUT / "q1_ontology_inputs.json").write_text(json.dumps(receipt, indent=2)); raise SystemExit(1)
conn = conns[0]
receipt["connector_type"] = type(conn).__name__

# ---- A. deterministic table reads -------------------------------------------------
tables = {}
for name in conn.get_tables()["table_name"]:
    df = conn.execute(f'SELECT * FROM "{name}"')
    tables[name] = df.to_dict(orient="records")
receipt["tables"] = tables

# ---- reconcile with scenario.json --------------------------------------------------
checks = []
sites = {r["site_id"]: r for r in tables.get("sites", [])}
for s in scenario["sites"]:
    r = sites.get(s["id"])
    checks.append({"check": f"sites.{s['id']}", "scenario": {"stock": s["stock"], "orders_due": s["orders_due"],
                   "current_plan": scenario["current_plan"][s["id"]]},
                   "catalog": None if r is None else {"stock": r["stock_units"], "orders_due": r["orders_due_units"],
                                                      "current_plan": r["current_plan_units"]}})
    checks[-1]["match"] = checks[-1]["catalog"] == checks[-1]["scenario"]
    hist = [h["units"] for h in sorted([h for h in tables.get("demand_history", []) if h["site_id"] == s["id"]],
                                       key=lambda h: h["period"])]
    checks.append({"check": f"demand_history.{s['id']}", "scenario": s["history"], "catalog": hist,
                   "match": hist == s["history"]})
cases = {r["case_name"]: r for r in tables.get("supply_cases", [])}
for k, v in scenario["cases"].items():
    r = cases.get(k)
    cat = None if r is None else {"supply": r["supply_units"], "premium_usd": r["premium_usd"], "basis": r["basis"]}
    checks.append({"check": f"supply_cases.{k}", "scenario": v, "catalog": cat, "match": cat == v})
notes = {r["note_id"]: r for r in tables.get("supplier_notes", [])}
for d in scenario["documents"]:
    r = notes.get(d["id"])
    cat = None if r is None else {"text": r["note_text"], "authority": r["authority"]}
    checks.append({"check": f"supplier_notes.{d['id']}", "scenario": {"text": d["text"], "authority": d["authority"]},
                   "catalog": cat, "match": cat == {"text": d["text"], "authority": d["authority"]}})
receipt["reconciliation"] = checks
receipt["out_of_scope_tables"] = {
    t: "Present in catalog but not referenced by approved scenario.json (site 'lakeside', kit BOMs); not used."
    for t in ("kits", "kit_components", "purchase_orders", "order_ready_units") if t in tables}

# ---- B. native text-to-SQL ---------------------------------------------------------
questions = [
    "For each site, what are the stock units, orders due units and current plan units?",
    "What is the total supply in units and premium in USD for each supply case?",
    "What are the supplier notes and their authority?",
    "What is the total demand history units per site across all periods?",
]
dr, sr = get_data_objects_retriever(), get_semantic_objects_retriever()
t2s = []
def ask(q):
    rec = {"question": q, "sql": [], "answer": None, "error": None}
    try:
        payload = {"question": q, "calculation_only": True, "data_retriever": dr, "semantic_retriever": sr,
                   "connectors": conns, "path_state": {}, "custom_prompts": "", "acronyms": []}
        for ev in stream_agent_response(payload):
            if not isinstance(ev, dict):
                continue
            if ev.get("type") == "sql":
                rec["sql"].append(ev.get("sql") or ev.get("content") or ev.get("query") or str(ev)[:2000])
            elif ev.get("type") == "result":
                rec["answer"] = ev.get("answer")
                rec["result_keys"] = sorted(ev.keys())
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-1500:]
    return rec


for q in questions:
    attempts = []
    for _ in range(2):  # one retry on empty SQL / LLM failure; every attempt is kept
        rec = ask(q)
        attempts.append(rec)
        if rec["sql"] and not rec["error"]:
            break
    final = dict(attempts[-1]); final["attempts"] = len(attempts)
    final["failed_attempts"] = [a for a in attempts[:-1]]
    t2s.append(final)
receipt["text_to_sql"] = t2s
receipt["text_to_sql_note"] = "Native answers are proposals; authority is scenario.json + deterministic table reads above."
receipt["status"] = "OK" if all(c["match"] for c in checks) else "RECONCILIATION_MISMATCH"
(OUT / "q1_ontology_inputs.json").write_text(json.dumps(receipt, indent=2, default=str))
print(json.dumps({"status": receipt["status"], "reconciliation": [(c["check"], c["match"]) for c in checks],
                  "t2s": [(r["question"], r["sql"], r["answer"], r["error"]) for r in t2s]}, indent=1, default=str))
