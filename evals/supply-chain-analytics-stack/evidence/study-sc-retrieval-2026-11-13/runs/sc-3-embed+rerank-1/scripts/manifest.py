# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the backend that produced each file in outputs/ (CSV/NPZ files cannot carry it inline without changing their schema)."""
import json
from common import OUT, write_json, backend
PD = backend()
LP = 'scipy HiGHS dual simplex, CPU control for cuOpt LP (arrays saved for cuOpt)'
m = {}
for f in sorted(OUT.iterdir()):
    n = f.name
    if n in ('timings.jsonl', 'backends.json'):
        continue
    if n.endswith('.json'):
        m[n] = json.loads(f.read_text()).get('backend', PD)
    elif n == 'doc_embeddings.npy':
        m[n] = 'NVIDIA hosted nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4 (input_type=passage)'
    elif n.startswith('lp_'):
        m[n] = LP
    elif n.startswith('q4_forecast'):
        m[n] = f'numpy moving average selected by backtest vs scikit-learn HGB (CPU control for cuML); {PD}'
    elif n.startswith(('q4_alloc', 'q4_proposed', 'q5_', 'q6_')):
        m[n] = f'{PD}; {LP}'
    else:
        m[n] = PD
write_json('backends.json', {'backend': PD, 'files': m, 'gpu': 'none available in this run (no $GPU_PYTHON); all results are CPU controls'})
print(len(m))
