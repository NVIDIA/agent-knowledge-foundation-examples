# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current equal-share plan (proposal, not approved) and projected firm-order coverage at need_by."""
import json
from common import load, sites_frame, dump, BACKEND_DF
s, sha = load(); df = sites_frame(s)
df["current_alloc"] = df.site.map(s["current_plan"]).astype(int)
assert df.current_alloc.notna().all() and len(df) == 3
df["available_by_need_by"] = df.stock + df.current_alloc          # stock + receipt on 2026-11-01
df["covered"] = df[["available_by_need_by", "orders_due"]].min(axis=1)
df["order_gap"] = (df.orders_due - df.available_by_need_by).clip(lower=0)
df["excess_over_firm_orders"] = (df.available_by_need_by - df.orders_due).clip(lower=0)
df["coverage_ratio"] = df.covered / df.orders_due
tot = {"supply": s["cases"]["baseline"]["supply"], "allocated": int(df.current_alloc.sum()),
       "orders_due": int(df.orders_due.sum()), "covered": int(df.covered.sum()),
       "order_gap": int(df.order_gap.sum()), "excess_over_firm_orders": int(df.excess_over_firm_orders.sum()),
       "coverage_ratio_of_totals": float(df.covered.sum() / df.orders_due.sum())}
assert tot["allocated"] == tot["supply"]
assert tot["covered"] + tot["order_gap"] == tot["orders_due"]   # reconciliation
out = {"backend": BACKEND_DF, "scenario_sha256": sha, "case": "baseline (N1: supply 12)",
       "coverage_definition": s["definitions"]["coverage"], "need_by": s["need_by"], "receipt_on": s["receipt_on"],
       "by_site": df.to_dict("records"), "totals": tot}
dump("s02_current_plan.json", out); print(df.to_string(index=False)); print(tot)
