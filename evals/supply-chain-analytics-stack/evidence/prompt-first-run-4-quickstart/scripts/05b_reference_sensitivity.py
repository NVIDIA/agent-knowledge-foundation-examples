# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5b - sensitivity of the matched equal-share reference to the (unstated) remainder rule.
Enumerates every way to hand the integer remainder one unit each to distinct sites.
Output: outputs/q5_reference_sensitivity.json
"""
import itertools, json
from common import S, SITES, ORDERS, OUT, coverage

out = {}
for case, spec in S["cases"].items():
    base, rem = divmod(spec["supply"], len(SITES))
    variants = []
    for chosen in itertools.combinations(SITES, rem):
        a = {k: base + (k in chosen) for k in SITES}
        cov = coverage(a)
        variants.append({"remainder_to": list(chosen), "allocation": a,
                         "total_gap": sum(v["order_gap"] for v in cov.values()),
                         "surplus": sum(v["surplus_vs_orders"] for v in cov.values())})
    out[case] = {"supply": spec["supply"], "variants": variants,
                 "gap_range": [min(v["total_gap"] for v in variants), max(v["total_gap"] for v in variants)]}
(OUT / "q5_reference_sensitivity.json").write_text(json.dumps(out, indent=2))
for c, v in out.items(): print(c, v["gap_range"], [(x["remainder_to"], x["total_gap"]) for x in v["variants"]])
