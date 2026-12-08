# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared loaders for the approved scenario.json (single source of truth)."""
import hashlib, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "scenario.json"
OUT = ROOT / "outputs"


def load():
    raw = SCENARIO.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def write(name, obj):
    OUT.mkdir(exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    return p


def equal_share(supply, site_ids):
    """Matched 'current rules' reference: equal share; integer remainder given
    one unit each in scenario site order (disclosed rounding assumption)."""
    base, rem = divmod(supply, len(site_ids))
    return {s: base + (1 if i < rem else 0) for i, s in enumerate(site_ids)}


def coverage(alloc, sites):
    rows = {}
    for s in sites:
        avail = s["stock"] + alloc[s["id"]]
        covered = min(avail, s["orders_due"])
        rows[s["id"]] = {
            "stock": s["stock"], "allocation": alloc[s["id"]], "available_by_need_by": avail,
            "orders_due": s["orders_due"], "covered_orders": covered,
            "order_gap": s["orders_due"] - covered, "unused_units": avail - covered,
            "coverage_ratio": covered / s["orders_due"],
        }
    return rows
