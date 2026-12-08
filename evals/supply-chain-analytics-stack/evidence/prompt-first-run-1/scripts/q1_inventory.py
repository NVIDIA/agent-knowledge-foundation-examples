# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: inventory of approved inputs with evidence class and integrity checks (python3.12 stdlib/pandas-free)."""
from common import load, write

sc, sha = load()
sites = sc["sites"]
checks = {
    "unique_site_ids": len({s["id"] for s in sites}) == len(sites),
    "nonneg_integers": all(isinstance(s[k], int) and s[k] >= 0 for s in sites for k in ("stock", "orders_due")),
    "history_len_3": all(len(s["history"]) == 3 for s in sites),
    "current_plan_keys_match_sites": set(sc["current_plan"]) == {s["id"] for s in sites},
    "current_plan_total": sum(sc["current_plan"].values()),
    "baseline_supply": sc["cases"]["baseline"]["supply"],
    "current_plan_equals_baseline_supply": sum(sc["current_plan"].values()) == sc["cases"]["baseline"]["supply"],
    "dates_ordered": sc["as_of"] < sc["receipt_on"] < sc["need_by"],
}
inv = {
    "source": "scenario.json", "sha256": sha,
    "dates": {k: sc[k] for k in ("as_of", "receipt_on", "need_by")},
    "observed_stock": {s["id"]: s["stock"] for s in sites},
    "firm_orders_due_at_need_by": {s["id"]: s["orders_due"] for s in sites},
    "history_completed_periods": {s["id"]: s["history"] for s in sites},
    "totals": {"stock": sum(s["stock"] for s in sites), "orders_due": sum(s["orders_due"] for s in sites),
               "net_need_after_stock": sum(max(0, s["orders_due"] - s["stock"]) for s in sites)},
    "current_plan_proposal": sc["current_plan"],
    "cases_assumptions": sc["cases"],
    "documents": sc["documents"],
    "network_edges": sc["edges"], "vendor": sc["vendor"],
    "definitions": sc["definitions"], "history_scope": sc["history_scope"],
    "checks": checks,
    "missing_or_uncertain": [
        "N1 supply cut (16->12) is a synthetic planning note, not a supplier confirmation",
        "N2 expedite (+4 for USD 40) is a synthetic option, not a quote/booking; availability unconfirmed",
        "History periods have no dates/period length; only 3 points per site; no held-out labels",
        "No value-of-service / penalty per unmet order: cannot price USD 40 against coverage",
        "No allocation priority/fairness policy supplied beyond equal-share current plan",
        "No transfers, WIP, yield, capacity, lead-time variability; receipt_on assumed certain",
        "Only one vendor in network; no alternate supply source data",
        "Shortfall case (supply 8) is an assumption, not a supplier signal",
    ],
}
print(write("q1_inventory.json", inv))
print(checks)
