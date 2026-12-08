# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional semantic-layer cross-check: ask Auto-Ontology (catalog supply_mvp) for the Q1 facts,
then compare its rows against scenario.json. Run from $AUTO_ONTOLOGY_DIR per RUNTIMES.md.
Output: outputs/auto_ontology_receipt.json (SQL, answer text, comparison). Answers are proposals.
"""
import json, time, traceback
from pathlib import Path

RUN = Path("/Users/cafzal/Documents/analytics-example-walkthrough/examples/analytics-stack-mvp/runs/demo")
QUESTIONS = [
    "For each site, list the usable stock, the firm orders due at need_by, and the current plan allocation.",
    "What supply cases exist, with their supply quantity and premium in USD?",
]
rec = {"backend": "Auto-Ontology text-to-SQL (catalog supply_mvp), calculation_only=True", "queries": []}
try:
    from auto_ontology.connectors import get_connectors
    from auto_ontology.retrieval.text_to_sql.main import stream_agent_response
    from auto_ontology.retrieval.text_to_sql.state import TextToSQLPayload
    from auto_ontology.utils import get_data_objects_retriever, get_semantic_objects_retriever
    conn = {c.database_name: c for c in get_connectors()}["supply_mvp"]
    for q in QUESTIONS:
        t = time.time(); item = {"question": q, "sql": [], "answer": None, "event_types": []}
        payload = TextToSQLPayload(question=q, calculation_only=True, connectors=[conn], path_state={},
                                   custom_prompts="", acronyms=[], data_retriever=get_data_objects_retriever(),
                                   semantic_retriever=get_semantic_objects_retriever())
        for ev in stream_agent_response(payload):
            if not isinstance(ev, dict):
                continue
            item["event_types"].append(ev.get("type"))
            if ev.get("type") == "sql":
                item["sql"].append(ev.get("sql"))
            if ev.get("type") == "result":
                item["answer"] = ev.get("answer")
        item["elapsed_s"] = round(time.time() - t, 1)
        item["event_types"] = sorted(set(map(str, item["event_types"])))
        rec["queries"].append(item)
    rec["status"] = "completed"
except Exception as e:
    rec["status"] = "failed"
    rec["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    rec["trace_tail"] = traceback.format_exc()[-1500:]
(RUN / "outputs" / "auto_ontology_receipt.json").write_text(json.dumps(rec, indent=2, default=str))
print(json.dumps(rec, indent=2, default=str)[:4000])
