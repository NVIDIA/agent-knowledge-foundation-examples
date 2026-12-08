# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Breakdown of Q4 proposal vs current rule by family and notice/non-notice hubs (forecast-week coverage with our
forecast), plus an output manifest recording the backend behind every file in outputs/."""
import json
import numpy as np
import pandas as pd
from common import OUT, backend, write_json, read

d = pd.read_csv(OUT / 'q4_allocation_detail.csv')
asn = pd.read_csv(OUT / 'q1_asn_revised.csv')
notice_hubs = set(asn[asn.revised].hub_id)
d['notice_hub'] = d.hub_id.isin(notice_hubs)
rows = []
for (fam, nh), g in d.groupby(['family_cd', 'notice_hub']):
    r = dict(family=fam, notice_hub=bool(nh))
    for tag, col in [('prop', 'units'), ('cur', 'units_current_rule')]:
        avail = g.usable_ea + g[col]
        left = (avail - g.firm_due).clip(lower=0)
        w1 = np.ceil(g['fc_2026-11-02'])
        r[f'{tag}_units'] = int(g[col].sum())
        r[f'{tag}_firm_short'] = int((g.firm_due - np.minimum(g.firm_due, avail)).sum())
        r[f'{tag}_wk1_cov'] = round(float(np.minimum(w1, left).sum() / w1.sum()), 4)
    rows.append(r)
br = pd.DataFrame(rows)
br.to_csv(OUT / 'q4_breakdown_family_noticehub.csv', index=False)
print(br.to_string())

timings = [json.loads(l) for l in open(OUT / 'timings.jsonl')]
B = backend()
man = {
    'doc_embeddings.npz': 'NVIDIA embed nemotron-3.5-embed-1b-nvfp4 (hosted)',
    'doc_register.csv': f'regex parse of embed+rerank retrieved docs; {B}',
    'supplier_revisions.csv': f'{B}', 'expedite_quotes.csv': B, 'priority_accounts.csv': B,
    's01_doc_retrieval.json': 'NVIDIA embed + rerank (hosted); recorded inside',
    'q1_*': B, 'q2_*': B, 'q3_*': B,
    'q4_forecast_*': 'numpy closed-form least squares, CPU control for cuML; ' + B,
    'q4_allocation_*': 'scipy HiGHS LP, CPU control for cuOpt; ' + B,
    'lp_*': 'LP arrays (A_ub, A_eq, c, b, bounds, integrality=0) exported for cuOpt; built with scipy/numpy on CPU',
    'q5_*': 'scipy HiGHS LP, CPU control for cuOpt; ' + B,
    'q6_*': B, 'q4_breakdown_family_noticehub.csv': B,
    'timings.jsonl': 'written by timed.py',
}
write_json('MANIFEST.json', dict(backend=B, gpu_runtimes_used=False,
                                 note='No GPU runtime is listed in RUNTIMES.md for this run; every tabular/ML/LP step is a CPU control.',
                                 files=man, scripts_timed=sorted({t['script'] for t in timings})))
