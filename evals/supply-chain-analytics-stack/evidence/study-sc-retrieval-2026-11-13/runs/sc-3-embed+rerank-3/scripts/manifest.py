# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record producing script and backend for every file in outputs/ (CSV/parquet/npz cannot carry the field inline)."""
import json
from common import OUT, backend
B = backend()
prod = {'q1_': 'scripts/q1_inputs.py', 'doc_emb': 'scripts/q1_retrieve_docs.py', 'q1_doc': 'scripts/q1_retrieve_docs.py',
        'q2_': 'scripts/q2_current_plan.py', 'q3_': 'scripts/q3_exposure.py', 'q4_forecast': 'scripts/q4_forecast.py',
        'q4_': 'scripts/q4_allocate.py', 'q5_': 'scripts/q5_scenarios.py', 'q6_': 'scripts/q6_recommend.py'}
bk = {'scripts/q1_retrieve_docs.py': 'NVIDIA hosted nemotron-3.5-embed-1b-nvfp4 + nemotron-3.5-rerank-8b-bf16; numpy cosine (CPU)',
      'scripts/q4_forecast.py': B + '; scikit-learn HistGradientBoosting, CPU control for cuML',
      'scripts/q4_allocate.py': B + '; SciPy HiGHS linprog, CPU control for cuOpt',
      'scripts/q5_scenarios.py': B + '; SciPy HiGHS linprog, CPU control for cuOpt'}
m = {}
for f in sorted(OUT.iterdir()):
    if f.name in ('timings.jsonl', 'MANIFEST.json'):
        continue
    s = next(v for k, v in prod.items() if f.name.startswith(k))
    m[f.name] = {'script': s, 'backend': bk.get(s, B)}
(OUT / 'MANIFEST.json').write_text(json.dumps({'note': 'no GPU runtime available; nothing ran on cuDF/cuML/cuGraph/cuOpt', 'files': m}, indent=1))
print(len(m))
