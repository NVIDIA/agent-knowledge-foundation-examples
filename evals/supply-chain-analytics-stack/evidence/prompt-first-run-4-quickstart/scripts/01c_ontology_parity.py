# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1c - compare Auto-Ontology SQL result rows (outputs/auto_ontology_receipt.json) with scenario.json.
Output: outputs/q1_ontology_parity.json
"""
import json
from common import S, SITES, STOCK, ORDERS, OUT

rec = json.loads((OUT / "auto_ontology_receipt.json").read_text())
res = {"receipt_status": rec.get("status"), "checks": []}
if rec.get("status") == "completed":
    site_rows = json.loads(rec["queries"][0]["answer"]["sql_response_from_db"][0])
    case_rows = json.loads(rec["queries"][1]["answer"]["sql_response_from_db"][0])
    sm = {r["site_id"]: r for r in site_rows}
    res["checks"].append({"what": "sites stock/orders/current_plan", "sql": rec["queries"][0]["sql"],
        "match": sorted(sm) == sorted(SITES) and all(sm[k]["stock_units"] == STOCK[k] and sm[k]["orders_due_units"] == ORDERS[k]
                  and sm[k]["current_plan_units"] == S["current_plan"][k] for k in SITES), "rows": site_rows})
    cm = {r["case_name"]: r for r in case_rows}
    res["checks"].append({"what": "supply cases", "sql": rec["queries"][1]["sql"],
        "match": sorted(cm) == sorted(S["cases"]) and all(cm[c]["supply_units"] == v["supply"] and cm[c]["premium_usd"] == v["premium_usd"]
                  for c, v in S["cases"].items()), "rows": case_rows})
res["all_match"] = bool(res["checks"]) and all(c["match"] for c in res["checks"])
(OUT / "q1_ontology_parity.json").write_text(json.dumps(res, indent=2))
print(json.dumps({"all_match": res["all_match"], "checks": [(c["what"], c["match"]) for c in res["checks"]]}))
