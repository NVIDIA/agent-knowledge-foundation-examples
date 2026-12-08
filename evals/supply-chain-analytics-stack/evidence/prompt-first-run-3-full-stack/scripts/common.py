# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers: load the approved scenario.json into a keyed pandas frame (cuDF analog).

GPU rerun: python -m cudf.pandas scripts/<script>.py  (pandas calls dispatch to cuDF where supported).
"""
import hashlib, json, platform, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
SCENARIO_PATH = ROOT / "scenario.json"


def scenario():
    return json.loads(SCENARIO_PATH.read_text())


def scenario_sha256():
    return hashlib.sha256(SCENARIO_PATH.read_bytes()).hexdigest()


def pandas_backend():
    """Report what actually executed: cudf.pandas proxy if active, else plain pandas (CPU)."""
    mod = type(pd.DataFrame()).__module__
    active = "cudf" in mod or "cudf.pandas" in sys.modules
    return {"dataframe_backend": "cudf.pandas (GPU accelerator active)" if active else "pandas (CPU analog of cuDF)",
            "pandas_version": pd.__version__, "python": platform.python_version(), "machine": platform.machine()}


def site_frame(sc=None):
    """One row per site_id; firm orders, stock, current plan kept as separate columns."""
    sc = sc or scenario()
    df = pd.DataFrame([{"site_id": s["id"], "stock_units": s["stock"], "orders_due_units": s["orders_due"],
                        "current_plan_units": sc["current_plan"][s["id"]],
                        "hist_p1": s["history"][0], "hist_p2": s["history"][1], "hist_p3": s["history"][2]}
                       for s in sc["sites"]])
    assert df["site_id"].is_unique and df["site_id"].notna().all()
    num = ["stock_units", "orders_due_units", "current_plan_units", "hist_p1", "hist_p2", "hist_p3"]
    assert (df[num] >= 0).all().all()
    return df.sort_values("site_id").reset_index(drop=True)


def order_gap(stock, orders, alloc):
    """Unfilled firm due orders at need_by for one site: max(0, orders - stock - alloc). Single period, no backlog."""
    return max(0, int(orders) - int(stock) - int(alloc))


def equal_share(supply, sites):
    """Matched reference for the current equal-share rule at any supply level.
    floor(supply/n) each; remainder units go one each in listed site order (north, south, west).
    For supply=12 this reproduces scenario current_plan {4,4,4} exactly."""
    n = len(sites)
    base, rem = divmod(int(supply), n)
    return {s: base + (1 if i < rem else 0) for i, s in enumerate(sites)}


def dump(name, obj):
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p
