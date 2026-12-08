# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic coverage evaluator shared by Q2-Q5 (pandas; CPU analog of cuDF).

coverage (approved definition): single-period stock + receipts available by need_by,
compared with firm orders_due. Not observed delivery or backlog.
"""
from __future__ import annotations

import pandas as pd


def sites_frame(s: dict) -> pd.DataFrame:
    return pd.DataFrame([{"site": x["id"], "stock": x["stock"], "orders_due": x["orders_due"]}
                         for x in s["sites"]]).set_index("site")


def evaluate(s: dict, allocation: dict[str, int], supply: int) -> dict:
    df = sites_frame(s)
    alloc = pd.Series(allocation, dtype="int64").reindex(df.index)
    if alloc.isna().any():
        raise ValueError("allocation missing a site key")
    if set(allocation) - set(df.index):
        raise ValueError("allocation has unknown site key")
    if (alloc < 0).any():
        raise ValueError("negative allocation")
    if int(alloc.sum()) > supply:
        raise ValueError(f"allocation {int(alloc.sum())} exceeds supply {supply}")
    df["allocation"] = alloc.astype(int)
    df["available_by_need_by"] = df.stock + df.allocation
    df["order_gap"] = (df.orders_due - df.available_by_need_by).clip(lower=0)
    df["surplus_over_orders"] = (df.available_by_need_by - df.orders_due).clip(lower=0)
    df["coverage_ratio"] = (df.available_by_need_by.clip(upper=df.orders_due) / df.orders_due).round(6)
    return {
        "by_site": df.reset_index().to_dict("records"),
        "allocated_total": int(df.allocation.sum()),
        "unallocated_supply": int(supply - df.allocation.sum()),
        "order_gap_total": int(df.order_gap.sum()),
        "surplus_total": int(df.surplus_over_orders.sum()),
        "orders_covered_total": int((df.orders_due - df.order_gap).sum()),
        "orders_due_total": int(df.orders_due.sum()),
        "min_site_coverage_ratio": float(df.coverage_ratio.min()),
        "max_site_order_gap": int(df.order_gap.max()),
    }


def equal_share(s: dict, supply: int) -> tuple[dict[str, int], list[dict[str, int]]]:
    """Matched equal-share reference for a case. Floor share each; remainder units
    go one each in scenario site order (north, south, west). Also returns every
    alternative remainder placement so the sensitivity to that tie rule is visible."""
    from itertools import combinations
    ids = [x["id"] for x in s["sites"]]
    base, rem = divmod(supply, len(ids))
    primary = {i: base + (1 if k < rem else 0) for k, i in enumerate(ids)}
    alts = []
    for combo in combinations(ids, rem):
        alts.append({i: base + (1 if i in combo else 0) for i in ids})
    return primary, alts
