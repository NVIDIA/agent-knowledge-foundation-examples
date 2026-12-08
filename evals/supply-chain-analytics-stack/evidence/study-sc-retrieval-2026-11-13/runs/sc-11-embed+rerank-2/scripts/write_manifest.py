# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record producing script and backend for every file in outputs/ (CSV/NPZ cannot carry a backend field)."""
import json
from common import OUT, save_json, backend
prod = {'q1_': 'scripts/q1_inputs.py', 'q2_': 'scripts/q2_current_plan.py', 'q3_': 'scripts/q3_exposure.py',
        'q4_forecast': 'scripts/q4_forecast.py', 'q4_': 'scripts/q4_allocate.py', 'q5_': 'scripts/q5_scenarios.py', 'q6_': 'scripts/q6_package.py',
        'doc_embeddings': 'scripts/q1_retrieve_docs.py', 'q1_doc_retrieval': 'scripts/q1_retrieve_docs.py'}
be = {'scripts/q1_retrieve_docs.py': 'NVIDIA hosted nemotron-3.5-embed-1b-nvfp4 + nemotron-3.5-rerank-8b-bf16; NumPy cosine (CPU)',
      'scripts/q3_exposure.py': backend() + '; networkx, CPU control for cuGraph',
      'scripts/q4_forecast.py': backend() + '; scikit-learn Ridge, CPU control for cuML',
      'scripts/q4_allocate.py': backend() + '; SciPy HiGHS LP, CPU control for cuOpt',
      'scripts/q5_scenarios.py': backend() + '; SciPy HiGHS LP, CPU control for cuOpt'}
man = {}
for p in sorted(OUT.iterdir()):
    if p.name in ('timings.jsonl', 'MANIFEST.json'): continue
    s = next((v for k, v in sorted(prod.items(), key=lambda kv: -len(kv[0])) if p.name.startswith(k)), None)
    man[p.name] = {'script': s, 'backend': be.get(s, backend()), 'gpu_ran': False}
save_json('MANIFEST.json', man)
print(len(man))
