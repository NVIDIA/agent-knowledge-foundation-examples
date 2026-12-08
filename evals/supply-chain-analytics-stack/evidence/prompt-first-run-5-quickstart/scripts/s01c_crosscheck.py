# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare Auto-Ontology rows with scenario.json (the approved source)."""
import json
from common import load, sites_frame, dump, OUT, BACKEND_DF
s, sha = load(); sites = sites_frame(s)
ao = json.load(open(OUT / "s01b_auto_ontology.json"))
res = []
for q in ao.get("queries", []):
    a = q.get("answer") or {}; rows = a.get("sql_response_from_db")
    entry = {"question": q["question"], "sql": a.get("sql_code") or None}
    if not rows:
        entry["status"] = "FAILED_NO_ROWS (unknown, not zero)"; res.append(entry); continue
    data = json.loads(rows[0])
    ref = {r.site: (int(r.stock), int(r.orders_due)) for r in sites.itertuples()}
    got = {d["site_id"]: (int(d["stock_units"]), int(d["orders_due_units"])) for d in data}
    entry["rows"] = data; entry["matches_scenario_json"] = got == ref
    entry["status"] = "MATCH" if got == ref else "MISMATCH"; res.append(entry)
out = {"backend": BACKEND_DF + " (comparison); Auto-Ontology text-to-SQL for queried rows",
       "scenario_sha256": sha, "results": res}
dump("s01c_crosscheck.json", out); print(json.dumps(out, indent=2))
