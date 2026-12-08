# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record, for every file in outputs/, the producing script, the backend that actually ran, and a sha256."""
import hashlib, json
from common import OUT, backend
prod = {'q1_': ('scripts/q1_inputs.py', backend('cuDF')), 'q2_': ('scripts/q2_current_plan.py', backend('cuDF')),
        'q3_': ('scripts/q3_exposure.py', backend('cuDF') + '; ' + backend('cuGraph')),
        'q4_forecast': ('scripts/q4_forecast.py', backend('cuDF') + '; ' + backend('cuML')), 'q4_backtest': ('scripts/q4_forecast.py', backend('cuDF') + '; ' + backend('cuML')),
        'q4_': ('scripts/q4_allocate.py', backend('cuDF') + '; ' + backend('cuOpt')), 'q5_': ('scripts/q5_scenarios.py', backend('cuDF') + '; ' + backend('cuOpt')),
        'q6_': ('scripts/q6_recommend.py', backend('cuDF'))}
files = {}
for p in sorted(OUT.iterdir()):
    if p.name in ('MANIFEST.json', 'timings.jsonl') or p.name.startswith('.'): continue
    s, b = next(v for k, v in prod.items() if p.name.startswith(k))
    files[p.name] = dict(script=s, backend=b, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
(OUT / 'MANIFEST.json').write_text(json.dumps(dict(note='No GPU library (cuDF/cuML/cuGraph/cuOpt) ran in this study; all results are CPU controls.',
                                                   files=files), indent=2))
print(len(files))
