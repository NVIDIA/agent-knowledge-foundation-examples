# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record, for every file in outputs/, the script that wrote it and the backend that ran (CSV/NPZ files cannot
carry it inline without changing their required columns). JSON outputs also carry 'backend' inline."""
import json, hashlib
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]; OUT = RUN / 'outputs'
PD = 'pandas 2.3.3, CPU control for cuDF'
LP = 'SciPy 1.18.1 linprog HiGHS, CPU control for cuOpt LP (arrays for cuOpt replay)'
rules = [('doc_', 'q0_retrieve_docs.py', 'NVIDIA hosted embed+rerank (inference-api) with numpy cosine on CPU'),
         ('q1_', 'q1_inputs.py', PD), ('q2_', 'q2_current_plan.py', PD),
         ('q3_', 'q3_exposure.py', PD + '; networkx 3.6.1, CPU control for cuGraph'),
         ('q4_forecast', 'q4_forecast.py', PD + '; scikit-learn 1.7.2 Ridge, CPU control for cuML'),
         ('q4_', 'q4_allocate.py', LP + '; ' + PD), ('lp_q4', 'q4_allocate.py', LP),
         ('lp_q5', 'q5_scenarios.py', LP), ('q5_', 'q5_scenarios.py', LP + '; SciPy milp HiGHS, CPU control for cuOpt MILP; ' + PD),
         ('q6_', 'q6_followups.py', PD)]
m = {}
for p in sorted(OUT.iterdir()):
    if p.name in ('timings.jsonl', 'MANIFEST.json'):
        continue
    for pre, s, b in rules:
        if p.name.startswith(pre):
            m[p.name] = {'script': 'scripts/' + s, 'backend': b, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
            break
    else:
        m[p.name] = {'backend': 'unknown'}
m['doc_recall_check.json']['script'] = 'scripts/q0_recall_check.py'
m['doc_recall_check.json']['backend'] = 'python stdlib (lexical title census)'
json.dump({'backend': 'python stdlib', 'files': m}, open(OUT / 'MANIFEST.json', 'w'), indent=1)
print(json.dumps({k: v.get('script') for k, v in m.items()}, indent=0))
