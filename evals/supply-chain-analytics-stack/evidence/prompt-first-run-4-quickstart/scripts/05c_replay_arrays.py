# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q5c - rebuild each saved final-phase MILP from outputs/milp/*_phase3.json alone, re-solve (HiGHS, CPU)
and compare to the reported allocation. This is the array hand-off that a cuOpt run would consume; cuOpt
itself did not run (not installed, no GPU).
Output: outputs/q5_array_replay.json
"""
import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from common import OUT, SITES

inf = lambda v, d: d if v is None else v
sc = json.loads((OUT / "q5_scenarios.json").read_text())["cases"]
rep = {}
for case, v in sc.items():
    m = json.loads((OUT / "milp" / f"q5_{case}_phase3.json").read_text())
    A = np.array(m["A"]); lo = np.array([inf(x, -np.inf) for x in m["row_lower"]], float)
    hi = np.array([inf(x, np.inf) for x in m["row_upper"]], float)
    lb = np.array(m["var_lower"], float); ub = np.array([inf(x, np.inf) for x in m["var_upper"]], float)
    r = milp(np.array(m["objective"]), constraints=LinearConstraint(A, lo, hi), bounds=Bounds(lb, ub),
             integrality=np.array(m["integrality"]))
    x = {k: int(round(r.x[m["variables"].index(f"x_{k}")])) for k in SITES}
    rep[case] = {"status": r.message, "replayed_allocation": x, "reported_allocation": v["candidate"]["allocation"],
                 "match": x == v["candidate"]["allocation"], "n_vars": len(m["variables"]), "n_rows": len(A)}
(OUT / "q5_array_replay.json").write_text(json.dumps({"backend": "scipy milp (HiGHS) CPU replay from saved arrays", "cases": rep}, indent=2))
print(json.dumps(rep, indent=1))
