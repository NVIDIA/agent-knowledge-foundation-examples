# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend manifest for every file in outputs/ (CSV/NPZ files cannot carry a backend field without changing their schema)."""
import hashlib
import json

from common import OUT

producer = {'q1_': ('scripts/q1_inputs.py', 'q1_summary.json'), 'q2_': ('scripts/q2_current_plan.py', 'q2_summary.json'),
            'q3_': ('scripts/q3_exposure.py', 'q3_summary.json'), 'q4_forecast': ('scripts/q4a_forecast.py', 'q4_forecast_summary.json'),
            'q4_': ('scripts/q4b_allocate.py', 'q4_allocation_summary.json'), 'q5_': ('scripts/q5_scenarios.py', 'q5_summary.json'),
            'q6_': ('scripts/q6_package.py', 'q6_summary.json')}
files = {}
for p in sorted(OUT.iterdir()):
    if p.name in ('timings.jsonl', 'manifest.json'):
        continue
    key = next(k for k in producer if p.name.startswith(k))
    script, summ = producer[key]
    s = json.load(open(OUT / summ))
    be = {'dataframe': s.get('backend')}
    if 'solver' in s or key in ('q4_', 'q5_'):
        be['optimizer'] = s.get('solver')
    if 'ml_backend' in s:
        be['ml'] = s['ml_backend']
    if key == 'q3_':
        be['graph'] = s['graph']['library']
    files[p.name] = {'script': script, 'backend': be, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
json.dump({'note': 'All backends are CPU controls; no GPU runtime (cuDF/cuML/cuGraph/cuOpt) was available or used.',
           'files': files}, open(OUT / 'manifest.json', 'w'), indent=2)
print(len(files))
