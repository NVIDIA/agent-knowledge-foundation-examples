# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the proposal for human review and a hashed manifest of scripts/outputs (backend receipts)."""
import hashlib, json
from common import load, dump, OUT, ROOT
s, sha = load()
q5 = {r["case"]: r for r in json.load(open(ROOT / "answers" / "q5.json"))}
prop = q5["baseline"]
pending = [
    "Supplier confirmation of the 12-unit shipment and the 2026-11-01 receipt date (N1 is a synthetic planning note, not a supplier confirmation)",
    "Physical stock count at north (4), south (2), west (5) as of 2026-10-26",
    "Firm order book re-check at need_by 2026-11-02 (orders_due are sampled: north 10, south 10, west 8)",
    "Approval of the allocation policy: stage 1 minimise total firm-order gap; stage 2 minimise the worst site's unfilled share (policy assumption, not a supplied rule)",
    "Expedite decision owner: confirm availability and a real quote for 4 extra units (N2 is not a quote/booking) and supply a value-of-service to judge USD 40 (~USD 10 per firm-order unit closed)",
    "Shortfall contingency (supply 8): review that the candidate gives west 0 units (west covered 5/8 from stock) vs equal share 3/3/2; same total gap 9, different distribution",
    "Advisory forecasts (linear trend north 12, south 10, west 9) exceed firm orders at north (+2) and west (+1); planner review only, not used to override firm orders",
    "Single-source dependence: all sites depend on vendor-a via hub; no alternate supplier/transfer data supplied",
]
q6 = {"proposed_case": "baseline", "allocation": prop["candidate_allocation"], "status": "PROPOSED_FOR_REVIEW",
      "pending_confirmations": pending}
(ROOT / "answers" / "q6.json").write_text(json.dumps(q6, indent=2))
files = sorted(list((ROOT / "scripts").glob("*.py")) + [p for p in OUT.glob("*") if p.name != "s06_manifest.json"])
manifest = {"scenario_sha256": sha,
            "files": [{"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files],
            "backends_that_ran": [
                "pandas 2.3.3, CPU control for cuDF", "networkx 3.6.1, CPU control for cuGraph",
                "scikit-learn 1.7.2 LinearRegression, CPU control for cuML", "scipy 1.18.1 milp (HiGHS), CPU control for cuOpt",
                "NVIDIA hosted rerank nvidia/nvidia/nemotron-3.5-rerank-8b-bf16 (document ranking only)",
                "Auto-Ontology text-to-SQL on supply_mvp (1 of 2 queries returned rows; matched scenario.json)"],
            "not_run": ["cuDF/cuGraph/cuML/cuOpt GPU: not installed, no NVIDIA GPU on host (s00_runtime_probe.json)",
                        "Kumo: client installed but not used - history too short, no held-out labels",
                        "NVIDIA embeddings: reachable (probe) but not needed - only 2 documents"],
            "authorization": "No approvals, bookings or releases were made. All allocations are proposals."}
dump("s06_manifest.json", manifest); print(json.dumps(q6, indent=2))
