# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the review package -- proposed case/allocation, pending confirmations, and a
manifest (sha256) of every script, output and backend receipt. Writes answers/q6.json and
outputs/q6_manifest.json. Nothing here approves, books or releases anything."""
from __future__ import annotations

import json

from common import ROOT, OUT, load_scenario, scenario_identity, sha256_file, write_json, now_utc
from coverage import evaluate

s = load_scenario()
q5 = json.loads((OUT / "q5_scenarios.json").read_text())
base = q5["cases"]["baseline"]
alloc = base["candidate_allocation"]
check = evaluate(s, alloc, s["cases"]["baseline"]["supply"])  # independent re-check
assert check["order_gap_total"] == base["candidate_eval"]["order_gap_total"]

pending = [
    "Supplier confirmation of the 12-item baseline shipment (N1 is a synthetic planning note, not a supplier confirmation).",
    "Confirmation that receipt on 2026-11-01 can reach north/south/west via hub by need_by 2026-11-02 (transit time not supplied).",
    "Order-book completeness: orders_due are sampled firm orders; confirm no additional firm orders due 2026-11-02.",
    "Usable stock counts at north (4), south (2), west (5) as of 2026-10-26.",
    "Approval (or replacement) of the proposed tie-break policy: max-min site coverage ratio, then advisory-forecast coverage; scenario supplies no site priority or value-of-service.",
    "Expedite (N2): availability and price quote before selection; a value-of-service figure to judge USD 40 for 4 items (candidate: 4 fewer order-gap items, USD 10/item). Not booked.",
    "Shortfall contingency: whether west receiving 0 items (coverage 5/8 from stock) is acceptable if supply falls to 8.",
    "GPU rerun of scripts on the remote host (cuDF/cuGraph/cuML/cuOpt) with parity against these CPU-analog outputs.",
]
answer = {"proposed_case": "baseline", "allocation": alloc, "status": "PROPOSED_FOR_REVIEW",
          "pending_confirmations": pending}
(ROOT / "answers" / "q6.json").write_text(json.dumps(answer, indent=2) + "\n")

files = sorted([*ROOT.glob("scripts/*.py"), *OUT.glob("*.json"), *OUT.glob("*.csv"), *(OUT / "formulations").glob("*.json")])
manifest = []
for p in files:
    if p.name == "q6_manifest.json":
        continue
    entry = {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p)}
    if p.suffix == ".json":
        try:
            b = json.loads(p.read_text()).get("backend")
            if b: entry["backend"] = b
        except Exception:
            pass
    manifest.append(entry)
write_json("q6_manifest.json", {"generated_at": now_utc(), "source": scenario_identity(),
                                "gpu_libraries_run": False,
                                "note": "All analytic backends are CPU analogs (pandas/networkx/scikit-learn/SciPy HiGHS) "
                                        "plus hosted NVIDIA Kumo and NeMo Retriever rerank via CPU clients.",
                                "proposal": answer, "files": manifest})
print(json.dumps(answer, indent=1)); print(len(manifest), "files in manifest")
