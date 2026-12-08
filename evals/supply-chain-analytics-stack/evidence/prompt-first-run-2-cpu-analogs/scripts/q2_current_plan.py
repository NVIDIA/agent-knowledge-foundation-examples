# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: evaluate today's equal-share plan (scenario.current_plan) under the baseline case.
Backend: pandas (CPU analog of cuDF); run on GPU as `python -m cudf.pandas scripts/q2_current_plan.py`."""
from __future__ import annotations

import pandas as pd

from common import load_scenario, scenario_identity, runtime_identity, write_json, OUT, now_utc
from coverage import evaluate, equal_share

s = load_scenario()
supply = s["cases"]["baseline"]["supply"]
plan = s["current_plan"]
res = evaluate(s, plan, supply)
primary, alts = equal_share(s, supply)
assert primary == plan, "scenario current_plan should equal recomputed equal share for baseline"
# independent arithmetic check (no pandas)
manual = {x["id"]: max(0, x["orders_due"] - x["stock"] - plan[x["id"]]) for x in s["sites"]}
assert manual == {r["site"]: r["order_gap"] for r in res["by_site"]}
pd.DataFrame(res["by_site"]).to_csv(OUT / "q2_current_plan.csv", index=False)
write_json("q2_current_plan.json", {
    "backend": "pandas (CPU analog of cuDF)", "generated_at": now_utc(), "source": scenario_identity(),
    "runtime": runtime_identity(), "case": "baseline", "supply": supply, "need_by": s["need_by"],
    "receipt_on": s["receipt_on"], "plan_status": "equal-share proposal, not an approved order",
    "allocation": plan, "recomputed_equal_share_matches": True, "independent_check": "pass", **res,
})
print(pd.DataFrame(res["by_site"]).to_string(index=False)); print({k: v for k, v in res.items() if k != "by_site"})
