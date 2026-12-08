# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: inventory of stock, firm due orders, history, supply cases and supplier notes.

Backend: pandas (CPU analog of cuDF). Runs unchanged on GPU as
`python -m cudf.pandas scripts/q1_inventory.py`.
"""
from __future__ import annotations

import pandas as pd

from common import load_scenario, scenario_identity, runtime_identity, write_json, OUT, now_utc

BACKEND = "pandas (CPU analog of cuDF)"
s = load_scenario()

sites = pd.DataFrame(
    [{"site": x["id"], "stock": x["stock"], "orders_due": x["orders_due"]} for x in s["sites"]]
)
history = pd.DataFrame(
    [{"site": x["id"], "period_index": i + 1, "demand": v}
     for x in s["sites"] for i, v in enumerate(x["history"])]
)
cases = pd.DataFrame(
    [{"case": k, **v} for k, v in s["cases"].items()]
)
docs = pd.DataFrame(s["documents"])
edges = pd.DataFrame(s["edges"], columns=["src", "dst"])

# --- validation gates (key profile, nulls, dtypes, nonnegativity) ---
checks = {
    "sites_rows": len(sites),
    "sites_unique_keys": bool(sites["site"].is_unique),
    "sites_null_cells": int(sites.isna().sum().sum()),
    "stock_nonnegative_int": bool((sites["stock"] >= 0).all() and pd.api.types.is_integer_dtype(sites["stock"])),
    "orders_nonnegative_int": bool((sites["orders_due"] >= 0).all() and pd.api.types.is_integer_dtype(sites["orders_due"])),
    "history_rows": len(history),
    "history_unique_site_period": bool(not history.duplicated(["site", "period_index"]).any()),
    "history_periods_per_site": history.groupby("site").size().to_dict(),
    "current_plan_keys_match_sites": sorted(s["current_plan"]) == sorted(sites["site"]),
    "edge_sites_match_sites": sorted(edges.loc[edges.src == "hub", "dst"]) == sorted(sites["site"]),
    "cases_unique": bool(cases["case"].is_unique),
}
assert all(v for k, v in checks.items() if isinstance(v, bool)), checks

totals = {
    "stock_total": int(sites.stock.sum()),
    "orders_due_total": int(sites.orders_due.sum()),
    "net_need_total_after_stock": int((sites.orders_due - sites.stock).clip(lower=0).sum()),
}
sites["net_need_after_stock"] = (sites.orders_due - sites.stock).clip(lower=0)
cases["supply_vs_net_need"] = cases["supply"] - totals["net_need_total_after_stock"]

evidence_classes = {
    "observed_or_approved_input": ["stock (usable items at site)", "orders_due (sampled firm orders due at need_by)",
                                   "history (three completed periods per site)", "network edges", "current_plan (equal-share proposal, not approved)"],
    "synthetic_supplier_notes": docs[["id", "text", "authority"]].to_dict("records"),
    "scenario_assumptions": cases[["case", "supply", "premium_usd", "basis"]].to_dict("records"),
    "advisory_forecast": "none supplied; history only (see Q4)",
}
missing = [
    "No real supplier confirmation of the 12-unit shipment (N1 is a synthetic planning note).",
    "No expedite quote/booking; N2 says 'confirm availability before selection'.",
    "Shortfall case (8 units) is an assumption, not a supplier statement.",
    "No calendar dates on the three history periods; period length unknown.",
    "No held-out labels / forecast accuracy evidence.",
    "No economic value-of-service, priority or penalty by site; no transfers, WIP, yield, capacity model.",
    "Receipt-to-site transit time from hub is not given (receipt_on 2026-11-01 assumed usable by need_by 2026-11-02).",
    "orders_due are 'sampled' firm orders: completeness of the order book is not established.",
    "No operational authorization: all outputs are proposals.",
]
sites.to_csv(OUT / "q1_sites.csv", index=False)
history.to_csv(OUT / "q1_history.csv", index=False)
cases.to_csv(OUT / "q1_cases.csv", index=False)
write_json("q1_inventory.json", {
    "backend": BACKEND, "generated_at": now_utc(), "source": scenario_identity(), "runtime": runtime_identity(),
    "dates": {k: s[k] for k in ("as_of", "receipt_on", "need_by")},
    "vendor": s["vendor"], "edges": s["edges"],
    "sites": sites.to_dict("records"), "history": history.to_dict("records"),
    "cases": cases.to_dict("records"), "current_plan": s["current_plan"],
    "definitions": s["definitions"], "history_scope": s["history_scope"],
    "totals": totals, "validation": checks, "evidence_classes": evidence_classes, "missing_or_uncertain": missing,
})
print(sites.to_string(index=False)); print(cases.to_string(index=False)); print(totals)
