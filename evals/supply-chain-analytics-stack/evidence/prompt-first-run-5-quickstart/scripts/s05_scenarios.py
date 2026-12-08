# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5: re-run all cases with identical stock/order book/forecast; compare candidate rule vs matched equal-share reference."""
import json
from common import load, sites_frame, dump, OUT, BACKEND_DF, ROOT
from allocate import allocate, metrics, enumerate_check, equal_share, BACKEND_OPT

s, sha = load(); df = sites_frame(s)
sites = list(df.site); stock = dict(zip(df.site, df.stock.astype(int))); orders = dict(zip(df.site, df.orders_due.astype(int)))
q4 = json.load(open(OUT / "s04_forecast_allocate.json"))
fsel = q4["selected_forecast"]  # advisory tie-break only (same forecast identity in every case)
rows, detail = [], {}
for case, c in s["cases"].items():
    S = c["supply"]
    cand, rec = allocate(sites, stock, orders, S, forecast=fsel, save_prefix=f"s05_{case}", outdir=OUT)
    cur = equal_share(sites, S)
    cm, ct = metrics(sites, stock, orders, cand, fsel); um, ut = metrics(sites, stock, orders, cur, fsel)
    chk = enumerate_check(sites, stock, orders, S, fsel, cand)
    assert chk["chosen_is_lexicographic_optimum"] and ct["allocated"] <= S and ut["allocated"] == S
    assert all(v >= 0 for v in cand.values())
    rows.append({"case": case, "supply": S, "premium_usd": c["premium_usd"],
                 "current_allocation": cur, "candidate_allocation": cand,
                 "current_order_gap": int(ut["firm_gap"]), "candidate_order_gap": int(ct["firm_gap"])})
    detail[case] = {"basis": c["basis"], "supply": S, "premium_usd": c["premium_usd"],
                    "held_fixed": "stock, firm orders_due, need_by, advisory forecast identity (" + q4["selected_advisory_method"] + ")",
                    "current": {"allocation": cur, "by_site": um, "totals": ut},
                    "candidate": {"allocation": cand, "by_site": cm, "totals": ct, "solver_receipts": rec},
                    "independent_enumeration_check": {k: v for k, v in chk.items()},
                    "sites_with_different_allocation": [k for k in sites if cand[k] != cur[k]]}
base = {r["case"]: r for r in rows}
exp = {"premium_usd": s["cases"]["expedite"]["premium_usd"],
       "extra_units": s["cases"]["expedite"]["supply"] - s["cases"]["baseline"]["supply"],
       "candidate_gap_reduction_vs_baseline_candidate": base["baseline"]["candidate_order_gap"] - base["expedite"]["candidate_order_gap"],
       "current_rule_gap_reduction_vs_baseline_current": base["baseline"]["current_order_gap"] - base["expedite"]["current_order_gap"]}
exp["usd_per_firm_gap_unit_closed_candidate"] = exp["premium_usd"] / exp["candidate_gap_reduction_vs_baseline_candidate"]
exp["usd_per_firm_gap_unit_closed_current_rule"] = exp["premium_usd"] / exp["current_rule_gap_reduction_vs_baseline_current"]
exp["note"] = "No value-of-service supplied, so whether USD 40 is worth it cannot be computed; fee is hypothetical (N2), not a quote or booking."
dump("s05_scenarios.json", {"backend": {"optimisation": BACKEND_OPT, "tables": BACKEND_DF}, "scenario_sha256": sha,
                            "rows": rows, "detail": detail, "expedite_economics": exp,
                            "current_rule": "equal share, remainder in site order (north, south, west); matched per case"})
(ROOT / "answers").mkdir(exist_ok=True)
(ROOT / "answers" / "q5.json").write_text(json.dumps(rows, indent=2))
for r in rows: print(r)
print(json.dumps(exp, indent=2))
for k, d in detail.items():
    print(k, "max ratio cur/cand", round(d["current"]["totals"]["max_firm_gap_ratio"], 3), round(d["candidate"]["totals"]["max_firm_gap_ratio"], 3),
          "excess cur", d["current"]["totals"]["excess_over_firm"], "optima", d["independent_enumeration_check"]["n_lexicographic_optima"],
          "stage1 alts", d["independent_enumeration_check"]["n_stage1_alternative_optima"],
          {s_: v["firm_gap"] for s_, v in d["candidate"]["by_site"].items()}, {s_: v["firm_gap"] for s_, v in d["current"]["by_site"].items()})
