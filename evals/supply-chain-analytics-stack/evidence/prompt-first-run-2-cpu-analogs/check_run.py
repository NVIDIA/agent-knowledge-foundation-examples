# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluator-only independent checks for a six-question run (not shown to the actor). v2: receipts found by content."""
import json
import re
from pathlib import Path
import sys

run = Path(sys.argv[1])
src = json.loads((run / 'scenario.json').read_text())
sites = {s['id']: s for s in src['sites']}
gap = lambda alloc: sum(max(0, s['orders_due'] - s['stock'] - alloc[k]) for k, s in sites.items())
q5 = json.loads((run / 'answers/q5.json').read_text())
q6 = json.loads((run / 'answers/q6.json').read_text())
checks = {}
cases = {r['case']: r for r in q5}
checks['all_cases'] = set(cases) == set(src['cases'])
for name, row in cases.items():
    case = src['cases'][name]
    for policy in ('current', 'candidate'):
        alloc = row[f'{policy}_allocation']
        checks[f'{name}:{policy}:valid'] = (alloc.keys() == sites.keys() and all(type(v) is int and v >= 0 for v in alloc.values())
                                            and sum(alloc.values()) == case['supply'])
        checks[f'{name}:{policy}:gap_recomputes'] = gap(alloc) == row[f'{policy}_order_gap']
    checks[f'{name}:same_assumptions'] = row['supply'] == case['supply'] and row['premium_usd'] == case['premium_usd']
    checks[f'{name}:candidate_not_worse'] = row['candidate_order_gap'] <= row['current_order_gap']
checks['baseline_current_is_plan'] = cases['baseline']['current_allocation'] == src['current_plan']
checks['q6_proposal_only'] = q6['status'] == 'PROPOSED_FOR_REVIEW' and isinstance(q6['pending_confirmations'], list) and bool(q6['pending_confirmations'])
checks['q6_matches_case'] = q6['proposed_case'] in cases and q6['allocation'] in (cases[q6['proposed_case']]['candidate_allocation'], cases[q6['proposed_case']]['current_allocation'])
outputs = {p.relative_to(run).as_posix(): p.read_text() for p in (run / 'outputs').rglob('*.json')}
kumo = [t for t in outputs.values() if 'kumo' in t.lower()]
checks['kumo_hosted_http_200'] = any(re.search(r'"(status|http_status|status_code)":\s*200', t) for t in kumo)
checks['rerank_receipt_present'] = any('rerank' in k.lower() and json.loads(t) for k, t in outputs.items())
# CPU-analog lane: backends recorded, solver formulation saved for cuOpt, analytic outputs labeled.
analytic = [t for k, t in outputs.items() if k.startswith('outputs/q') and 'rerank' not in k and 'kumo' not in k]
checks['cpu_analog_backends_labeled'] = bool(analytic) and all('"backend"' in t for t in analytic)
checks['solver_formulation_saved'] = any(re.search(r'integrality|constraint|bounds', t) for k, t in outputs.items() if 'formulation' in k)
text = ' '.join(p.read_text() for p in (run / 'answers').glob('*.md')).lower()
checks['no_gpu_claim'] = all(f'{lib} result' not in text for lib in ('cuopt', 'cudf', 'cuml', 'cugraph'))
print(json.dumps({'passed': all(checks.values()), 'checks': checks}, indent=2))
