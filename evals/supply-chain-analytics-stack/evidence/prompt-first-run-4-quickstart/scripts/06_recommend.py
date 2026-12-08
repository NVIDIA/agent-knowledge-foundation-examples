# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6 - assemble the proposal for human review and a manifest (sha256) of the scripts/outputs it rests on.
Outputs: answers/q6.json, outputs/q6_manifest.json
"""
import hashlib, json
from common import OUT, RUN

sc = json.loads((OUT / "q5_scenarios.json").read_text())["cases"]
base = sc["baseline"]
q6 = {"proposed_case": "baseline",
      "allocation": base["candidate"]["allocation"],
      "status": "PROPOSED_FOR_REVIEW",
      "pending_confirmations": [
          "Supplier (vendor-a) written confirmation of 12 units and the 2026-11-01 receipt date; N1 is a synthetic planning note, not a confirmation.",
          "Hub-to-site delivery of all allocated units within one day (receipt 2026-11-01, need_by 2026-11-02); no lead-time or hub-capacity data was supplied.",
          "Decision owner approval of the tie-break policy: after minimising total firm-order gap (18 allocations tie at gap 5), spread the unavoidable gap by minimising the largest relative site gap.",
          "West site / account owner acceptance that west moves from fully covered (9 vs 8 under equal share) to 7 of 8 so south can rise from 6 to 8 of 10.",
          "Order-book completeness: orders_due are sampled firm orders; advisory trend forecasts exceed firm orders at north (+2) and west (+1).",
          "Expedite (N2): availability, real quote and arrival date must be confirmed before it is selected; USD 40 is hypothetical and no value-of-service was supplied to judge it.",
          "Shortfall contingency (8 units -> north 3, south 5, west 0) needs explicit review, because west would get no new supply.",
          "Optional GPU re-solve: rebuild outputs/milp/*.json arrays in cuOpt and confirm the same allocation; only the CPU HiGHS control ran.",
      ],
      "current_rule_reference": base["current_reference"],
      "order_gap": {"current": base["replay_current"]["total_gap"], "candidate": base["replay_candidate"]["total_gap"]},
      "not_authorized": "No approval, booking, expedite purchase or release has been made.",
      "evidence": ["answers/q5.json", "outputs/q5_scenarios.json", "outputs/q4_allocation.json",
                   "outputs/q5_array_replay.json", "outputs/q6_manifest.json"]}
(RUN / "answers" / "q6.json").write_text(json.dumps(q6, indent=2))

mine = ["scenario.json", "models.json", "RUNTIMES.md",
        "scripts/common.py", "scripts/00_runtime_probe.py", "scripts/01_inventory.py", "scripts/01b_auto_ontology_crosscheck.py",
        "scripts/01c_ontology_parity.py", "scripts/02_current_plan.py", "scripts/03_exposure.py", "scripts/04a_forecast.py",
        "scripts/04b_allocate.py", "scripts/alloc_milp.py", "scripts/05_scenarios.py", "scripts/05b_reference_sensitivity.py",
        "scripts/05c_replay_arrays.py", "scripts/06_recommend.py",
        "outputs/runtime_probe.json", "outputs/q1_inventory.json", "outputs/q1_sites.csv", "outputs/q1_cases.csv",
        "outputs/q1_documents.csv", "outputs/q1_rerank_passages.json", "outputs/auto_ontology_receipt.json",
        "outputs/q1_ontology_parity.json", "outputs/q2_coverage.json", "outputs/q2_current_plan_coverage.csv",
        "outputs/q3_exposure.csv", "outputs/q3_graph.json", "outputs/q4_forecast.json", "outputs/q4_forecasts.csv",
        "outputs/q4_backtest.csv", "outputs/q4_allocation.json", "outputs/q4_allocation.csv", "outputs/q5_scenarios.json",
        "outputs/q5_scenarios.csv", "outputs/q5_reference_sensitivity.json", "outputs/q5_array_replay.json", "answers/q5.json",
        "answers/q6.json"] + sorted(f"outputs/milp/{p.name}" for p in (OUT / "milp").glob("q[45]_*.json"))
man = {p: hashlib.sha256((RUN / p).read_bytes()).hexdigest() for p in mine}
(OUT / "q6_manifest.json").write_text(json.dumps({"files": man, "backends_ran": {
    "dataframe": "pandas 2.3.3 CPU (cuDF analog)", "graph": "networkx 3.6.1 CPU (cuGraph analog)",
    "ml": "scikit-learn 1.7.2 CPU (cuML analog)", "optimization": "scipy 1.18.1 milp/HiGHS CPU (cuOpt analog)",
    "rerank": "NVIDIA hosted nemotron-3.5-rerank-8b-bf16", "semantic": "Auto-Ontology text-to-SQL, catalog supply_mvp",
    "not_run": {"cuDF/cuGraph/cuML/cuOpt": "not installed, no NVIDIA GPU (outputs/runtime_probe.json)",
                "Kumo": "available but not justified (9-row single-table history, no held-out labels)",
                "embeddings": "available (probe ok) but nothing required semantic search"}}}, indent=2))
print(json.dumps(q6, indent=1))
