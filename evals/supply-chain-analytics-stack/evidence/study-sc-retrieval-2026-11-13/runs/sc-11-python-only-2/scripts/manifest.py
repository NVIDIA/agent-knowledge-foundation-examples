# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record, for every file in outputs/, the backend that produced it (read from that question's JSON summary)."""
import hashlib
import json

from common import OUT

src = {'q1_': 'q1_summary.json', 'q2_': 'q2_current_plan.json', 'q3_': 'q3_exposure.json', 'q4_forecast': 'q4_forecast.json',
       'q4_backtest': 'q4_forecast.json', 'q4_': 'q4_allocation.json', 'lp_q4': 'q4_allocation.json', 'q5_': 'q5_scenarios.json',
       'lp_q5': 'q5_scenarios.json', 'q6_': 'q6_summary.json', 'lp_q6': 'q6_summary.json'}
man = {}
for p in sorted(OUT.iterdir()):
    if p.name in ('timings.jsonl', 'manifest.json'):
        continue
    key = next(k for k in sorted(src, key=len, reverse=True) if p.name.startswith(k))
    man[p.name] = {'backend': json.loads((OUT / src[key]).read_text())['backend'], 'summary': src[key],
                   'sha256': hashlib.sha256(p.read_bytes()).hexdigest()[:16]}
(OUT / 'manifest.json').write_text(json.dumps(man, indent=2))
print(len(man), 'files recorded')
