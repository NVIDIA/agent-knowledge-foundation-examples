# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional cross-check of Q1 facts via the Auto-Ontology text-to-SQL catalog (supply_mvp).
Answers are proposals; they are compared to scenario.json in s01c_crosscheck.py."""
import json, time, traceback
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "outputs"
QUESTIONS = [
    "For each site, list the usable stock and the firm orders due, ordered by site.",
    "For each supply case, list the supply quantity and the premium in USD.",
]
rec = {"backend": "Auto-Ontology text-to-SQL (supply_mvp catalog), hosted chat model per models.json auto_ontology_env",
       "queries": []}
try:
    from auto_ontology.connectors import get_connectors
    from auto_ontology.retrieval.text_to_sql.main import stream_agent_response
    from auto_ontology.retrieval.text_to_sql.state import TextToSQLPayload
    from auto_ontology.utils import get_data_objects_retriever, get_semantic_objects_retriever
    conn = {c.database_name: c for c in get_connectors()}['supply_mvp']
    for q in QUESTIONS:
        t = time.time(); entry = {"question": q, "sql": [], "answer": None}
        try:
            payload = TextToSQLPayload(question=q, calculation_only=True, connectors=[conn], path_state={},
                custom_prompts='', acronyms=[], data_retriever=get_data_objects_retriever(),
                semantic_retriever=get_semantic_objects_retriever())
            for ev in stream_agent_response(payload):
                if not isinstance(ev, dict): continue
                if ev.get("type") == "sql": entry["sql"].append(ev.get("sql"))
                elif ev.get("type") == "result": entry["answer"] = ev.get("answer")
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        entry["seconds"] = round(time.time() - t, 1)
        rec["queries"].append(entry)
except Exception as e:
    rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"; rec["trace"] = traceback.format_exc()[-800:]
(OUT / "s01b_auto_ontology.json").write_text(json.dumps(rec, indent=2, default=str))
print(json.dumps(rec, indent=2, default=str)[:4000])
