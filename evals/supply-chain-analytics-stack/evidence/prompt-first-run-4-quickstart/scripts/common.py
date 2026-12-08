# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared, deterministic helpers. Keyed by site id (never row position)."""
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
OUT = RUN / "outputs"
S = json.loads((RUN / "scenario.json").read_text())
SITES = [s["id"] for s in S["sites"]]                      # stable key order from scenario.json
STOCK = {s["id"]: s["stock"] for s in S["sites"]}
ORDERS = {s["id"]: s["orders_due"] for s in S["sites"]}
HISTORY = {s["id"]: s["history"] for s in S["sites"]}


def coverage(alloc: dict, orders: dict = ORDERS) -> dict:
    """Single-period coverage at need_by: stock + allocated receipt vs firm orders due (scenario 'coverage')."""
    rows = {}
    for k in SITES:
        avail = STOCK[k] + alloc[k]
        rows[k] = {"stock": STOCK[k], "allocated": alloc[k], "available_at_need_by": avail,
                   "orders_due": orders[k], "covered_units": min(avail, orders[k]),
                   "order_gap": max(orders[k] - avail, 0), "surplus_vs_orders": max(avail - orders[k], 0),
                   "fill_rate": round(min(avail, orders[k]) / orders[k], 4)}
    return rows


def equal_share(supply: int) -> dict:
    """Matched 'current rules' reference: equal integer share; remainder one unit each to sites in
    scenario.json order. Reproduces current_plan (4/4/4) at supply 12. The remainder rule is an
    assumption (scenario says only 'equal-share')."""
    base, rem = divmod(supply, len(SITES))
    return {k: base + (1 if i < rem else 0) for i, k in enumerate(SITES)}
