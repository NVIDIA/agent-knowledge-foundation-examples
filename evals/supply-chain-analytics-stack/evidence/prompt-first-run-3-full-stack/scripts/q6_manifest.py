# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q6: assemble the review package: artifact hashes, backend receipts, and the proposal (answers/q6.json).

Reads only existing outputs; makes no approvals, bookings or releases. Run: python3.12 scripts/q6_manifest.py
"""
import hashlib, json
from common import ROOT, OUT, scenario, scenario_sha256, dump

sc = scenario()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
files = sorted([p for p in (ROOT / "scripts").glob("*.py")] + [p for p in OUT.glob("*") if p.is_file()]
               + [ROOT / "documents" / "N1.png", ROOT / "documents" / "N2.png", ROOT / "scenario.json"])
arrays = sorted((OUT / "milp_arrays").glob("*.json"))

j = lambda n: json.loads((OUT / n).read_text())
parse, onto, kumo, fcmp, milp = (j("q1_document_parse.json"), j("q1_ontology_inputs.json"), j("q4_kumo_forecast.json"),
                                 j("q4_forecast_compare.json"), j("q45_allocation_milp.json"))
q3 = j("q3_exposure.json")
receipts = [
    {"stage": "document parse (Q1)", "backend": parse["backend"], "model": parse["model"], "status": parse["status"],
     "output": "outputs/q1_document_parse.json"},
    {"stage": "catalog read + text-to-SQL (Q1)", "backend": onto["backend"], "status": onto["status"],
     "text_to_sql": [{"q": t["question"], "sql_returned": bool(t["sql"]), "attempts": t.get("attempts")} for t in onto["text_to_sql"]],
     "output": "outputs/q1_ontology_inputs.json"},
    {"stage": "tabular prep (Q2/Q3)", "backend": j("q2_current_plan.json")["dataframe_backend"], "output": "outputs/q2_current_plan.json"},
    {"stage": "dependency graph (Q3)", "backend": q3["graph_backend"]["library"], "output": "outputs/q3_exposure.json"},
    {"stage": "Kumo relational forecast (Q4)", "backend": kumo["backend"], "status": kumo["status"],
     "request_ids": [c.get("request_id") for c in kumo.get("hosted_calls", [])], "output": "outputs/q4_kumo_forecast.json"},
    {"stage": "explicit-feature forecasts (Q4)", "backend": fcmp["ml_backend"]["library"], "output": "outputs/q4_forecast_compare.json"},
    {"stage": "lexicographic MILP (Q4/Q5)", "backend": milp["solver_backend"]["library"],
     "statuses": {c["case"]: [s["message"].split(".")[0] for s in c["candidate_solver"]["stages"]] for c in milp["cases"]},
     "arrays_for_cuopt": [str(p.relative_to(ROOT)) for p in arrays], "output": "outputs/q45_allocation_milp.json"},
]
gpu_rerun = {"pandas scripts": "python -m cudf.pandas scripts/q2_current_plan.py (also q3, q4_forecast_compare, q45)",
             "sklearn": "python -m cuml.accel scripts/q4_forecast_compare.py",
             "networkx": "NX_CUGRAPH_AUTOCONFIG=True python scripts/q3_exposure.py (nx-cugraph backend)",
             "cuOpt": "load outputs/milp_arrays/*.json (c, A, bounds, integrality) into cuOpt; replay S1..S4 in order"}

base = next(c for c in milp["cases"] if c["case"] == "baseline")
pending = [
    "Supplier confirmation of the reduced shipment quantity (N1 is a synthetic planning note, not a supplier confirmation): 12 units",
    "Receipt date 2026-11-01 at hub and hub->site delivery before need_by 2026-11-02 (1-day buffer; no transit model)",
    "Firm orders_due per site (sampled order book: north 10, south 10, west 8) and usable stock (north 4, south 2, west 5) as of 2026-10-26",
    "Approval of the tie-break policy: equalize worst-site unfilled share of firm orders (assumed; no approved fairness/value-of-service rule)",
    "Site owner review of the shift away from equal share (west 4->2, south 4->6) and of west receiving 0 units in the shortfall case",
    "Expedite (N2): supplier availability of 4 extra units and the USD 40 fee (synthetic, not a quote) plus a value per covered unit to judge it",
    "Forecast use: advisory only (3 periods of synthetic history); confirm it is acceptable as a tie-break input",
    "GPU rerun of scripts on cuDF/cuGraph/cuML/cuOpt to confirm parity with the CPU results recorded here",
]
q6 = {"proposed_case": "baseline", "allocation": base["candidate_allocation"], "status": "PROPOSED_FOR_REVIEW",
      "pending_confirmations": pending}
(ROOT / "answers" / "q6.json").write_text(json.dumps(q6, indent=2))
dump("q6_manifest.json", {"script": "scripts/q6_manifest.py", "scenario_sha256": scenario_sha256(),
                          "artifacts": {str(p.relative_to(ROOT)): sha(p) for p in files},
                          "milp_arrays": {str(p.relative_to(ROOT)): sha(p) for p in arrays},
                          "backend_receipts": receipts, "gpu_rerun_commands": gpu_rerun, "proposal": q6,
                          "authorization": "No approval, booking, release or expedite was performed."})
print(json.dumps(receipts, indent=1)[:3000])
