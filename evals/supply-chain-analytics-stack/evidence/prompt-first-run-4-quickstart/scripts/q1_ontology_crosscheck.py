# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 optional: ask the Auto-Ontology native text-to-SQL agent (supply_mvp catalog) for stock and
firm due orders by site, then check its rows against scenario.json. Its answer is a proposal only.
Run as:
  cd $AUTO_ONTOLOGY_DIR && set -a && . ./.env && set +a && .venv/bin/python <abs>/scripts/q1_ontology_crosscheck.py
Output: outputs/q1_ontology_crosscheck.json
"""
import json
import sys
import time
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parent.parent
OUT = RUN_DIR / "outputs"
scenario = json.loads((RUN_DIR / "scenario.json").read_text())

receipt = {"backend": "Auto-Ontology native text-to-SQL (stream_agent_response)", "catalog": "supply_mvp", "events": [], "status": "not_run"}
try:
    from auto_ontology.connectors.registry import get_connectors
    from auto_ontology.retrieval.text_to_sql.main import stream_agent_response
    from auto_ontology.retrieval.text_to_sql.state import TextToSQLPayload
    from auto_ontology.utils.retriever import get_data_objects_retriever, get_semantic_objects_retriever

    connectors = get_connectors()
    names = [getattr(c, "database_name", None) or getattr(c, "name", repr(c)) for c in connectors]
    receipt["connectors_seen"] = [str(n) for n in names]
    chosen = [c for c, n in zip(connectors, names) if "supply_mvp" in str(n)]
    if not chosen:
        raise RuntimeError(f"supply_mvp connector not found among {names}")
    question = "For each site, what is the usable stock and the quantity of firm orders due? Return site, stock, orders due."
    payload = TextToSQLPayload(
        question=question, calculation_only=True,
        data_retriever=get_data_objects_retriever(), semantic_retriever=get_semantic_objects_retriever(),
        connectors=chosen[:1], path_state={}, custom_prompts="", acronyms=[],
    )
    receipt["question"] = question
    t0 = time.perf_counter()
    for ev in stream_agent_response(payload):
        if ev.get("type") in ("sql", "result", "error"):
            receipt["events"].append({k: (v if isinstance(v, (str, int, float, list, dict, type(None))) else str(v)) for k, v in ev.items()})
    receipt["latency_s"] = round(time.perf_counter() - t0, 2)
    kinds = [e["type"] for e in receipt["events"]]
    receipt["status"] = "error" if "error" in kinds and "result" not in kinds else ("ok" if "result" in kinds else "no_result")
except Exception as exc:  # noqa: BLE001
    receipt["status"] = "blocked"
    receipt["error"] = f"{type(exc).__name__}: {exc}"

receipt["reference_from_scenario"] = {s["id"]: {"stock": s["stock"], "orders_due": s["orders_due"]} for s in scenario["sites"]}
parity = {"status": "not_checked"}
for e in receipt["events"]:
    ans = e.get("answer") if e.get("type") == "result" else None
    if isinstance(ans, dict) and ans.get("sql_response_from_db"):
        try:
            rows = json.loads(ans["sql_response_from_db"][0])
            got = {r["site"]: {"stock": r["stock"], "orders_due": r["orders_due"]} for r in rows}
            parity = {"status": "match" if got == receipt["reference_from_scenario"] else "mismatch", "rows": got}
        except Exception as exc:  # noqa: BLE001
            parity = {"status": f"unparseable ({type(exc).__name__})"}
receipt["parity_vs_scenario"] = parity
receipt["note"] = "Answer is a proposal; numbers used downstream come from scenario.json. Parity compares returned rows with scenario.json."
(OUT / "q1_ontology_crosscheck.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n")
print(json.dumps({k: receipt[k] for k in ("status",)}), file=sys.stderr)
for e in receipt["events"]:
    print(e.get("type"), str(e.get("sql") or e.get("answer") or e.get("message"))[:1500])
