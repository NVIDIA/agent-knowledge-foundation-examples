# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write outputs/manifest.json: producing script and backend for every file in outputs/ (CSV/NPZ cannot embed it)."""
import json
from common import OUT
B_PD = 'pandas 2.3.3, CPU control for cuDF'
B_LP = 'SciPy 1.18.1 linprog(highs), CPU control for cuOpt LP; ' + B_PD
m = {}
for f in sorted(OUT.iterdir()):
    n = f.name
    if n in ('manifest.json', 'timings.jsonl'):
        continue
    if n.startswith('q1_doc') or n == 'doc_embeddings.npy':
        s, b = 'q1_doc_retrieval.py', 'NVIDIA hosted nemotron-3.5-embed-1b-nvfp4 + nemotron-3.5-rerank-8b-bf16; numpy cosine CPU'
    elif n.startswith('q1'):
        s, b = 'q1_supply_picture.py', B_PD
    elif n.startswith('q2'):
        s, b = 'q2_current_plan.py', B_PD
    elif n.startswith('q3'):
        s, b = 'q3_exposure.py', B_PD + '; networkx 3.6.1, CPU control for cuGraph'
    elif n.startswith('q4_forecast') or n.startswith('q4_backtest'):
        s, b = 'q4_forecast.py', B_PD + '; scikit-learn 1.7.2 Ridge, CPU control for cuML'
    elif n.startswith('q4') or n == 'lp_base.npz':
        s, b = 'q4_allocate.py (alloc_lp.py)', B_LP
    elif n.startswith('q5') or n.startswith('lp_'):
        s, b = 'q5_scenarios.py (alloc_lp.py)', B_LP
    elif n.startswith('q6'):
        s, b = 'q6_package.py', B_PD
    else:
        s, b = 'unknown', 'unknown'
    m[n] = {'script': 'scripts/' + s, 'backend': b}
json.dump(m, open(OUT / 'manifest.json', 'w'), indent=1)
print(len(m), [k for k, v in m.items() if v['script'] == 'scripts/unknown'])
