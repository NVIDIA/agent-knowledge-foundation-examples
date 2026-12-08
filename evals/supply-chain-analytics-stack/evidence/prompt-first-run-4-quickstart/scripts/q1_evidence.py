# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: gather stock, firm due orders, supply cases and supplier notes into keyed, validated tables.

CPU control: pandas stands in for cuDF (same column/ groupby / merge operations; no cudf-only APIs).
Outputs: outputs/q1_*.csv, outputs/q1_evidence.json
"""
import pandas as pd

from common import OUT, backend_receipt, load_scenario, sha256_obj, write_json

sc = load_scenario()

# ---- keyed tables (one row per business key) -------------------------------------------
sites = pd.DataFrame(
    [{"site": s["id"], "stock_units": s["stock"], "orders_due_units": s["orders_due"]} for s in sc["sites"]]
)
history = pd.DataFrame(
    [
        {"site": s["id"], "period_offset": k - len(s["history"]), "completed_demand_units": v}
        for s in sc["sites"]
        for k, v in enumerate(s["history"])
    ]
)  # period_offset -3,-2,-1 relative to the planning period (no calendar dates supplied)
cases = pd.DataFrame(
    [{"case": k, "supply_units": v["supply"], "premium_usd": v["premium_usd"], "basis": v["basis"]} for k, v in sc["cases"].items()]
)
docs = pd.DataFrame(sc["documents"])
edges = pd.DataFrame(sc["edges"], columns=["src", "dst"])
plan = pd.DataFrame([{"site": k, "current_plan_units": v} for k, v in sc["current_plan"].items()])

# ---- validation gates (cuDF data-preparation checklist) --------------------------------
checks = {}
checks["sites_key_unique"] = bool(not sites["site"].duplicated().any())
checks["history_key_unique"] = bool(not history.duplicated(["site", "period_offset"]).any())
checks["history_periods_per_site"] = history.groupby("site")["period_offset"].count().to_dict()
checks["nulls"] = int(sites.isna().sum().sum() + history.isna().sum().sum() + cases.isna().sum().sum())
checks["nonnegative_quantities"] = bool(
    (sites[["stock_units", "orders_due_units"]] >= 0).all().all() and (history["completed_demand_units"] >= 0).all()
)
plan_join = sites.merge(plan, on="site", how="outer", indicator=True)
checks["plan_site_coverage"] = plan_join["_merge"].value_counts().to_dict()
checks["plan_covers_all_sites"] = bool((plan_join["_merge"] == "both").all())
edge_nodes = set(edges["src"]) | set(edges["dst"])
checks["all_sites_in_network"] = bool(set(sites["site"]) <= edge_nodes)
checks["vendor_in_network"] = sc["vendor"] in edge_nodes
checks["plan_total_units"] = int(plan["current_plan_units"].sum())
checks["plan_total_equals_baseline_supply"] = int(plan["current_plan_units"].sum()) == sc["cases"]["baseline"]["supply"]
checks["dates_ordered_as_of<receipt_on<need_by"] = sc["as_of"] < sc["receipt_on"] < sc["need_by"]
assert checks["sites_key_unique"] and checks["history_key_unique"] and checks["nulls"] == 0
assert checks["plan_covers_all_sites"] and checks["all_sites_in_network"]

totals = {
    "stock_units": int(sites["stock_units"].sum()),
    "orders_due_units": int(sites["orders_due_units"].sum()),
    "net_requirement_units": int((sites["orders_due_units"] - sites["stock_units"]).clip(lower=0).sum()),
}
for _, c in cases.iterrows():
    totals[f"min_possible_order_gap_{c['case']}"] = max(0, totals["net_requirement_units"] - int(c["supply_units"]))

# ---- evidence register: each item with class and authority -----------------------------
register = [
    {"item": "stock by site", "value": sites.set_index("site")["stock_units"].to_dict(), "class": "observed input (approved synthetic)", "source": "scenario.json sites[].stock", "authority": "approved scenario; definition: usable items already at site"},
    {"item": "firm orders due 2026-11-02", "value": sites.set_index("site")["orders_due_units"].to_dict(), "class": "firm due orders (sampled)", "source": "scenario.json sites[].orders_due", "authority": "approved scenario; 'sampled firm orders known at as_of'"},
    {"item": "completed demand history", "value": {s["id"]: s["history"] for s in sc["sites"]}, "class": "observed history (3 periods/site)", "source": "scenario.json sites[].history, history_scope", "authority": "approved scenario; no held-out labels or accuracy evidence"},
    {"item": "current plan", "value": sc["current_plan"], "class": "proposal (not an approved order)", "source": "scenario.json current_plan, definitions.current_plan", "authority": "equal-share proposal"},
    {"item": "baseline supply 12", "value": 12, "class": "assumption from planning note", "source": "N1 / cases.baseline", "authority": "Synthetic planning note, not a real supplier confirmation"},
    {"item": "shortfall supply 8", "value": 8, "class": "scenario assumption", "source": "cases.shortfall", "authority": "assumed deeper cut"},
    {"item": "expedite supply 16 for USD 40", "value": {"supply": 16, "premium_usd": 40}, "class": "hypothetical option", "source": "N2 / cases.expedite", "authority": "Synthetic option, not a quote or booking; confirm availability before selection"},
    {"item": "network", "value": sc["edges"], "class": "structural input", "source": "scenario.json edges", "authority": "approved scenario"},
]

gaps = [
    "Supplier quantity (12) is a synthetic planning note, not a supplier confirmation (N1).",
    "Expedite availability and USD 40 fee are unconfirmed; N2 is not a quote or booking.",
    "Order book is 'sampled' firm orders: completeness of orders due by 2026-11-02 is not established.",
    "No value-of-service / penalty per unit short, and no site priority policy: the cost-benefit of expedite and any site weighting cannot be priced.",
    "History has 3 periods per site, no calendar dates, no held-out labels: forecast accuracy cannot be established.",
    "No transfers between sites, no WIP/yield/capacity model, no hub handling limits (scenario limits).",
    "Receipt 2026-11-01 vs need-by 2026-11-02 leaves a one-day hub-to-site window; transit time is not supplied.",
    "No operational authorization: all allocations are proposals.",
]

for name, df in {"q1_sites.csv": sites, "q1_history.csv": history, "q1_cases.csv": cases, "q1_documents.csv": docs, "q1_edges.csv": edges, "q1_current_plan.csv": plan}.items():
    df.to_csv(OUT / name, index=False)

write_json(
    "q1_evidence.json",
    {
        "backend": backend_receipt("cuDF (data preparation/validation)", "pandas (CPU control)"),
        "dates": {k: sc[k] for k in ["as_of", "receipt_on", "need_by"]},
        "vendor": sc["vendor"],
        "validation_checks": checks,
        "totals": totals,
        "evidence_register": register,
        "gaps_and_uncertainty": gaps,
        "table_hashes": {n: sha256_obj(df.to_dict(orient="records")) for n, df in {"sites": sites, "history": history, "cases": cases}.items()},
    },
)
print(sites.to_string(index=False))
print(totals)
print({k: v for k, v in checks.items()})
