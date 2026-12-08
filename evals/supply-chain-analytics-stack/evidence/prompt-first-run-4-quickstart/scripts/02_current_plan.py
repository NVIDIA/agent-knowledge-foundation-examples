# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2 - current equal-share plan and projected due-order coverage at need_by (baseline supply 12).
Backend: pure Python / pandas on CPU (deterministic arithmetic; cuDF analog not required at this size).
Output: outputs/q2_current_plan_coverage.csv, outputs/q2_coverage.json
"""
import json
import pandas as pd
from common import S, SITES, OUT, coverage, equal_share

plan = S["current_plan"]
assert equal_share(S["cases"]["baseline"]["supply"]) == plan, "equal-share rule must reproduce current_plan"
cov = coverage(plan)
df = pd.DataFrame([{"site": k, **v} for k, v in cov.items()])
tot = {c: int(df[c].sum()) for c in ["stock", "allocated", "available_at_need_by", "orders_due",
                                     "covered_units", "order_gap", "surplus_vs_orders"]}
tot["fill_rate_total"] = round(tot["covered_units"] / tot["orders_due"], 4)
# reconciliation: total = sum of breakdown
assert tot["allocated"] == S["cases"]["baseline"]["supply"]
assert tot["covered_units"] + tot["order_gap"] == tot["orders_due"]
df.to_csv(OUT / "q2_current_plan_coverage.csv", index=False)
(OUT / "q2_coverage.json").write_text(json.dumps({
    "case": "baseline", "supply": S["cases"]["baseline"]["supply"], "need_by": S["need_by"],
    "receipt_on": S["receipt_on"], "plan_status": "equal-share proposal, not approved",
    "backend": "python3.12 + pandas (CPU)", "by_site": cov, "totals": tot}, indent=2))
print(df.to_string(index=False)); print(tot)
