# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record, for every file in outputs/, the producing script, the backend that actually ran (CPU controls), and a sha256.
CSV/parquet/npz outputs cannot carry a backend field inline (the allocation CSV has a fixed schema), so this manifest does."""
import hashlib

from common import OUT, write_json

PRODUCER = {'q1_': 'scripts/q1_inputs.py', 'q2_': 'scripts/q2_current_plan.py', 'q3_': 'scripts/q3_exposure.py',
            'q4_forecast': 'scripts/q4_forecast.py', 'q4_': 'scripts/q4_allocate.py', 'q5_': 'scripts/q5_scenarios.py',
            'q6_': 'scripts/q6_recommend.py'}
BACK = {'scripts/q1_inputs.py': 'pandas 2.3.3, CPU control for cuDF',
        'scripts/q2_current_plan.py': 'pandas 2.3.3, CPU control for cuDF',
        'scripts/q3_exposure.py': 'pandas 2.3.3 (CPU control for cuDF) + networkx 3.6.1 (CPU control for cuGraph)',
        'scripts/q4_forecast.py': 'pandas 2.3.3 (CPU control for cuDF) + scikit-learn 1.7.2 HistGradientBoostingRegressor (CPU control for cuML)',
        'scripts/q4_allocate.py': 'pandas 2.3.3 (CPU control for cuDF) + scipy 1.18.1 linprog HiGHS (CPU control for cuOpt)',
        'scripts/q5_scenarios.py': 'pandas 2.3.3 (CPU control for cuDF) + scipy 1.18.1 linprog HiGHS (CPU control for cuOpt)',
        'scripts/q6_recommend.py': 'pandas 2.3.3, CPU control for cuDF'}
files = []
for p in sorted(OUT.iterdir()):
    if p.name in ('manifest.json', 'timings.jsonl'):
        continue
    prod = next(v for k, v in PRODUCER.items() if p.name.startswith(k))
    files.append(dict(file=f'outputs/{p.name}', producer=prod, backend=BACK[prod], sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                      bytes=p.stat().st_size))
write_json('manifest.json', dict(note='No GPU runtime available; every result is a labeled CPU control. Wall-clock times are in outputs/timings.jsonl (timed.py).',
                                 files=files))
print(len(files))
