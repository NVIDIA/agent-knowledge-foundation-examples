# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record, for every file in outputs/, the script that wrote it and the backend that ran (CPU controls)."""
import hashlib
import json

import networkx
import pandas as pd
import scipy
import sklearn

from common import OUT, write_json

PD = f'pandas {pd.__version__}, CPU control for cuDF'
B = {
    'q1_': ('scripts/q1_inputs.py', PD),
    'q2_': ('scripts/q2_current_plan.py', PD),
    'q3_kestrel': ('scripts/q3_exposure.py', f'networkx {networkx.__version__}, CPU control for cuGraph; ' + PD),
    'q3_': ('scripts/q3_exposure.py', PD),
    'q4_forecast': ('scripts/q4_forecast.py', f'scikit-learn {sklearn.__version__} Ridge, CPU control for cuML; ' + PD),
    'q4_lp': ('scripts/q4_allocate.py', f'scipy {scipy.__version__} HiGHS LP arrays, CPU control for cuOpt'),
    'q4_': ('scripts/q4_allocate.py', PD + f'; scipy {scipy.__version__} HiGHS LP check, CPU control for cuOpt'),
    'q5_expedite_milp': ('scripts/q5_scenarios.py', f'scipy {scipy.__version__} HiGHS MILP arrays, CPU control for cuOpt'),
    'q5_': ('scripts/q5_scenarios.py', PD + f'; scipy {scipy.__version__} HiGHS MILP, CPU control for cuOpt'),
    'q6_': ('scripts/q6_package.py', PD),
}
rows = []
for p in sorted(OUT.iterdir()):
    if p.name in ('timings.jsonl', 'manifest.json'):
        continue
    for pre, (script, bk) in B.items():
        if p.name.startswith(pre):
            rows.append({'file': f'outputs/{p.name}', 'script': script, 'backend': bk,
                         'sha256': hashlib.sha256(p.read_bytes()).hexdigest()[:16]})
            break
write_json('manifest.json', {'note': 'No GPU runtime was available (RUNTIMES.md lists Python only); every result is a '
                             'CPU control. cuDF, cuML, cuGraph and cuOpt did not run.', 'files': rows})
print(len(rows))
