# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record, for every file in outputs/, the script that produced it and the backend that actually ran (CSV files
cannot carry a backend field without changing their contract columns, so it is recorded here)."""
from common import *

PRODUCER = {'q1_': ('scripts/q1_inputs.py', backend()),
            'q2_': ('scripts/q2_current_plan.py', backend()),
            'q3_': ('scripts/q3_exposure.py', backend() + '; networkx, CPU control for cuGraph'),
            'q4_forecast': ('scripts/q4a_forecast.py', backend() + '; scikit-learn HistGradientBoosting/Ridge, CPU control for cuML'),
            'q4_backtest': ('scripts/q4a_forecast.py', backend() + '; scikit-learn, CPU control for cuML'),
            'q4_': ('scripts/q4b_allocate.py', backend() + '; scipy linprog HiGHS, CPU control for cuOpt'),
            'q5_': ('scripts/q5_scenarios.py', backend() + '; scipy linprog HiGHS, CPU control for cuOpt'),
            'q6_': ('scripts/q6_recommend.py', backend())}
files = {}
for f in sorted(OUT.iterdir()):
    if f.name in ('timings.jsonl', 'manifest.json'):
        continue
    for p, (s, b) in PRODUCER.items():
        if f.name.startswith(p):
            files[f.name] = {'script': s, 'backend': b, 'bytes': f.stat().st_size}
            break
write_json('manifest.json', {'backend': backend(), 'note': 'No GPU runtime was available (RUNTIMES.md lists Python only); every result is a CPU control.',
                             'files': files})
print(json.dumps(files, indent=1))
