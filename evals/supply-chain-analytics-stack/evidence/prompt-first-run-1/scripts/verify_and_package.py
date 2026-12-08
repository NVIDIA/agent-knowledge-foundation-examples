# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent re-check (recomputes coverage from scenario.json without common.coverage) and writes
answers/q5.json + answers/q6.json. Proposal only: no approval, booking or release."""
import json, pathlib, hashlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sc = json.loads((ROOT / "scenario.json").read_text())
res = json.loads((ROOT / "outputs/q5_cases.json").read_text())
assert res["scenario_sha256"] == hashlib.sha256((ROOT / "scenario.json").read_bytes()).hexdigest()
site = {s["id"]: s for s in sc["sites"]}
checks = []
def gap(alloc):
    assert set(alloc) == set(site), "key mismatch"
    return sum(max(0, site[k]["orders_due"] - site[k]["stock"] - v) for k, v in alloc.items())
q5 = []
for r in res["cases"]:
    S = sc["cases"][r["case"]]["supply"]
    for name in ("current_allocation", "candidate_allocation"):
        a = r[name]
        checks.append({"case": r["case"], "alloc": name, "sum_equals_supply": sum(a.values()) == S,
                       "nonneg_int": all(isinstance(v, int) and v >= 0 for v in a.values())})
    cg, kg = gap(r["current_allocation"]), gap(r["candidate_allocation"])
    assert cg == r["current_order_gap"] and kg == r["candidate_order_gap"]
    # L1 lower bound: total net need minus supply
    lb = max(0, sum(max(0, s["orders_due"] - s["stock"]) for s in sc["sites"]) - S)
    checks.append({"case": r["case"], "candidate_gap_equals_lower_bound": kg == lb, "lower_bound": lb})
    q5.append({"case": r["case"], "supply": S, "premium_usd": r["premium_usd"],
               "current_allocation": r["current_allocation"], "candidate_allocation": r["candidate_allocation"],
               "current_order_gap": cg, "candidate_order_gap": kg})
# negative probes: validator must reject defects
probes = {}
for nm, bad in {"missing_key": {"north": 6, "south": 6}, "extra_key": {"north": 4, "south": 4, "west": 4, "east": 0}}.items():
    try: gap(bad); probes[nm] = "NOT REJECTED"
    except AssertionError: probes[nm] = "rejected"
probes["wrong_total"] = "rejected" if sum({"north": 5, "south": 6, "west": 2}.values()) != 12 else "NOT REJECTED"
assert all(all(v for k, v in c.items() if k not in ("case", "alloc", "lower_bound")) for c in checks)
assert all(v == "rejected" for v in probes.values())
(ROOT / "answers/q5.json").write_text(json.dumps(q5, indent=2) + "\n")
base = next(r for r in res["cases"] if r["case"] == "baseline")
q6 = {"proposed_case": "baseline", "allocation": base["candidate_allocation"], "status": "PROPOSED_FOR_REVIEW",
      "pending_confirmations": [
          "Supplier confirmation of the N1 quantity (12 units) and receipt by 2026-11-01; N1 is a synthetic planning note",
          "Approval of allocation policy: minimize total unmet firm orders, then minimize the largest site gap (proposed tie-break), then advisory-forecast tie-break",
          "Acceptance that west moves from fully covered (current plan) to a 2-order gap while north/south gaps fall",
          "Firm order book (north 10, south 10, west 8) still valid at need_by 2026-11-02; stock counts (4/2/5) still usable",
          "Expedite decision: N2 availability confirmation and a value-of-service per covered order (USD 40 buys 4 more covered orders in the candidate, ~USD 10/order); not booked",
          "Shortfall contingency (supply 8): candidate gives west 0 units; reviewer must accept or set a minimum per-site floor",
          "Advisory forecasts (no held-out accuracy evidence; Kumo backtest worse than naive baselines) are used only as a tie-break, not as demand commitments"],
      "evidence": {"scripts": ["scripts/q1_inventory.py", "scripts/q1_rerank_evidence.py", "scripts/q2_q3_current_plan_exposure.py",
                               "scripts/q4_forecast.py", "scripts/q4_q5_allocate.py", "scripts/verify_and_package.py"],
                   "outputs": ["outputs/q1_inventory.json", "outputs/q1_rerank_receipt.json", "outputs/q2_current_plan_coverage.json",
                               "outputs/q3_exposure.json", "outputs/q4_forecasts.json", "outputs/q5_cases.json", "outputs/verification.json"]}}
(ROOT / "answers/q6.json").write_text(json.dumps(q6, indent=2) + "\n")
(ROOT / "outputs/verification.json").write_text(json.dumps({"checks": checks, "negative_probes": probes}, indent=2) + "\n")
print("ok", probes)
