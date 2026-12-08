# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: what today's equal-share plan does at the need-by date (baseline supply 12).
CPU control: pandas (cuDF analog). Output: outputs/q2_current_plan.json, outputs/q2_current_plan.csv
"""
import pandas as pd

from alloc import equal_share, evaluate
from common import OUT, backend_receipt, load_scenario, write_json

sc = load_scenario()
ids = [s["id"] for s in sc["sites"]]
supply = sc["cases"]["baseline"]["supply"]
ref = equal_share(supply, ids)
assert ref == sc["current_plan"], "equal-share reference must reproduce the scenario current_plan"
ev = evaluate(sc["current_plan"], sc["sites"])
df = pd.DataFrame.from_dict(ev["by_site"], orient="index").rename_axis("site").reset_index()
df.to_csv(OUT / "q2_current_plan.csv", index=False)
write_json("q2_current_plan.json", {
    "backend": backend_receipt("cuDF (coverage arithmetic)", "pandas/python (CPU control)"),
    "case": "baseline", "supply": supply, "need_by": sc["need_by"],
    "current_plan": sc["current_plan"], "equal_share_reference_reproduces_plan": True,
    "coverage": ev,
    "definition": sc["definitions"]["coverage"],
})
print(df.to_string(index=False)); print({k: v for k, v in ev.items() if k != "by_site"})
