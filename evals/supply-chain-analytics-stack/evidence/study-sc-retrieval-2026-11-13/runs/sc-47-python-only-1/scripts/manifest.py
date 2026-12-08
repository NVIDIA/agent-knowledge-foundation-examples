# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record, for every file in outputs/, the script that produced it and the backend that actually ran.
CSV/NPZ files cannot carry a field without changing their contract, so their backend is recorded here; each
*_summary.json also carries its own `backend`."""
import hashlib
import json
from common import OUT, backend

DF = backend('cuDF')
producers = {
    'q1_': ('scripts/q1_inputs.py', DF),
    'q2_': ('scripts/q2_current_plan.py', DF),
    'q3_': ('scripts/q3_exposure.py', DF + '; graph: networkx, CPU control for cuGraph'),
    'q4_forecast': ('scripts/q4_forecast.py', DF + '; model: scikit-learn Ridge, CPU control for cuML'),
    'q4_': ('scripts/q4_allocate.py', DF + '; LP: scipy HiGHS, CPU control for cuOpt (arrays in .npz for cuOpt replay)'),
    'q5_': ('scripts/q5_scenarios.py', DF + '; LP: scipy HiGHS, CPU control for cuOpt'),
    'q6_': ('scripts/q6_takeforward.py', DF),
}
files = {}
for p in sorted(OUT.iterdir()):
    if p.name in ('MANIFEST.json', 'timings.jsonl'):
        continue
    key = next((k for k in producers if p.name.startswith(k)), None)
    script, bk = producers[key] if key else ('unknown', 'unknown')
    files[p.name] = {'script': script, 'backend': bk, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
json.dump({'backend': DF, 'gpu_runtimes_used': 'none (not listed in RUNTIMES.md); all results are CPU controls', 'files': files},
          open(OUT / 'MANIFEST.json', 'w'), indent=2)
print(len(files), 'files')
