# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: current equal-share plan (scenario.current_plan) and its projected firm due-order coverage at need_by.

Coverage definition (scenario.definitions.coverage): single-period stock + receipts available by due date,
vs firm orders_due. Not observed delivery or backlog. Run: python3.12 scripts/q2_current_plan.py
"""
from common import scenario, scenario_sha256, site_frame, pandas_backend, dump, OUT

sc = scenario()
df = site_frame(sc)
supply = sc["cases"]["baseline"]["supply"]
assert df["current_plan_units"].sum() == supply, "current plan must allocate exactly the baseline supply"

df["available_at_need_by"] = df["stock_units"] + df["current_plan_units"]
df["order_gap_units"] = (df["orders_due_units"] - df["available_at_need_by"]).clip(lower=0)
df["surplus_units"] = (df["available_at_need_by"] - df["orders_due_units"]).clip(lower=0)
df["coverage_ratio"] = df["available_at_need_by"].clip(upper=df["orders_due_units"]) / df["orders_due_units"]
df["net_firm_need_units"] = (df["orders_due_units"] - df["stock_units"]).clip(lower=0)

tot = {"stock_units": int(df["stock_units"].sum()), "orders_due_units": int(df["orders_due_units"].sum()),
       "current_plan_units": int(df["current_plan_units"].sum()),
       "available_at_need_by": int(df["available_at_need_by"].sum()),
       "order_gap_units": int(df["order_gap_units"].sum()), "surplus_units": int(df["surplus_units"].sum()),
       "net_firm_need_units": int(df["net_firm_need_units"].sum())}
tot["covered_units"] = tot["orders_due_units"] - tot["order_gap_units"]
tot["coverage_ratio_units"] = tot["covered_units"] / tot["orders_due_units"]
# reconcile aggregate vs breakdown
assert tot["available_at_need_by"] == tot["stock_units"] + supply
assert tot["available_at_need_by"] - tot["surplus_units"] + tot["order_gap_units"] == tot["orders_due_units"]

df.to_csv(OUT / "q2_current_plan_by_site.csv", index=False)
rec = {"script": "scripts/q2_current_plan.py", "scenario_sha256": scenario_sha256(), **pandas_backend(),
       "as_of": sc["as_of"], "receipt_on": sc["receipt_on"], "need_by": sc["need_by"], "case": "baseline",
       "supply_units": supply, "evidence_class": "deterministic computation on approved inputs; plan is a proposal, not approved",
       "by_site": df.to_dict(orient="records"), "totals": tot}
dump("q2_current_plan.json", rec)
print(df.to_string(index=False)); print(tot)
