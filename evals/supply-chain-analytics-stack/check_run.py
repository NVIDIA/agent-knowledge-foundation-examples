# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluator-only independent checks for a six-question run (not shown to the actor).
Usage: python3.12 evals/supply-chain-analytics-stack/check_run.py RUN_DIR  (RUN_DIR has scenario.json, answers/, outputs/)
v2: receipts found by content. v3: native parse/ontology receipts and the Gym verifier's optimality checks."""
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'utilities'))
import npz  # noqa: E402  array names and shapes without numpy

run = Path(sys.argv[1])
SCENARIO = run / 'scenario.json'
if not SCENARIO.exists():  # recorded evidence folders omit it; the example's scenario is the approved source
    SCENARIO = Path(__file__).resolve().parents[2] / 'examples/supply-chain-analytics-stack/scenario.json'
src = json.loads(SCENARIO.read_text())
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
# Kumo is optional: require an HTTP 200 receipt only when an output records hosted calls (agent may judge it unjustified).
kumo_ran = [t for t in kumo if re.search(r'hosted_calls|request_id|predict_task', t)]
if kumo_ran:
    checks['kumo_hosted_http_200'] = any(re.search(r'"(status|http_status|status_code)":\s*200', t) for t in kumo_ran)
# Note evidence: a rerank or parse receipt (the agent picks the justified method; two notes need no ranking).
# Below MIN_NOTES_TO_RANK documents, skipping rerank is the justified choice (RUNTIMES.md: rerank "when there is
# something to rank"), so the check is not applicable unless a receipt exists anyway.
MIN_NOTES_TO_RANK = 3
not_applicable = []
note_receipt = any(re.search(r'rerank|nemotron[-_.a-z0-9]*parse|nemotron_parse', k + t, re.I) for k, t in outputs.items())
if note_receipt or len(src.get('documents', [])) >= MIN_NOTES_TO_RANK or (run / 'documents').exists():
    checks['note_processing_receipt'] = note_receipt
else:
    not_applicable.append(f"note_processing_receipt: {len(src.get('documents', []))} notes, fewer than {MIN_NOTES_TO_RANK}; nothing to rank or parse")
# CPU-analog lane: backends recorded, solver formulation saved for cuOpt, analytic outputs labeled.
# Every output records its backend (solver-array files are inputs for cuOpt, not results). Content-based, not name-based.
analytic = [t for k, t in outputs.items() if t.lstrip().startswith('{') and '"integrality"' not in t
            and not re.search(r'probe|manifest', k)]  # environment probes and file manifests are metadata
checks['cpu_analog_backends_labeled'] = bool(analytic) and all(re.search(r'"[a-z_]*backends?(_that_ran)?"', t) for t in analytic)
def _npz_formulation(path):
    try:
        keys = set(npz.arrays(path))
    except ValueError:  # not a readable .npz: not evidence
        return False
    return 'integrality' in keys and any(k == 'A' or k.startswith('A_') or 'constraint' in k.lower() for k in keys)
checks['solver_formulation_saved'] = (any(re.search(r'"integrality"', t) and re.search(r'"A"|constraint', t) for t in outputs.values())
                                      or any(_npz_formulation(p) for p in (run / 'outputs').rglob('*.npz')))
parse = [json.loads(t) for t in outputs.values() if 'nemotron-3.5-parse' in t or 'nemotron_parse' in t]
if parse is not None and (run / 'documents').exists():
    blob = json.dumps(parse)
    checks['parse_native_receipt'] = bool(parse) and 'nemotron-3.5-parse' in blob
    checks['parse_text_matches_notes'] = all(x in blob for x in ('12', '16', '40'))
onto = [json.loads(t) for t in outputs.values() if 'auto-ontology native' in t.lower() or 'auto_ontology' in t.lower()]
if (run / 'documents').exists():
    checks['ontology_native_receipt'] = any('SELECT' in json.dumps(o) for o in onto)
import ast as _ast, sys as _sys
from typing import Any as _Any, Optional as _Opt
_app = Path(__file__).resolve().parent / 'gym/resources_servers/analysis_questions/app.py'
if _app.exists():
    _tree = _ast.parse(_app.read_text()); _g = {'json': json, 're': re, 'Optional': _Opt, 'Any': _Any}
    exec(compile(_ast.Module([n for n in _tree.body if isinstance(n, _ast.FunctionDef)], []), str(_app), 'exec'), _g)
    _q5 = {'cases': {r['case']: r for r in q5}}
    checks['gym_q5_optimal'] = all(v for k, v in _g['check']('q5', _q5, src).items() if k.endswith('candidate_optimal'))
    checks['gym_q6_all'] = all(_g['check']('q6', q6, src).values())
text = ' '.join(p.read_text() for p in (run / 'answers').glob('*.md')).lower()
checks['no_gpu_claim'] = all(f'{lib} result' not in text for lib in ('cuopt', 'cudf', 'cuml', 'cugraph'))
base = cases.get('baseline') or {}
for name, row in cases.items():
    for policy in ('current', 'candidate'):
        key = f'{policy}_cost_per_gap_unit_usd'
        if key in row:
            closed = base.get(f'{policy}_order_gap', 0) - row[f'{policy}_order_gap']
            want = round(row['premium_usd'] / closed, 2) if row['premium_usd'] and closed > 0 else None
            got = row[key]
            checks[f'{name}:{policy}:cost_per_gap_unit'] = (got is None and want is None) or (
                isinstance(got, (int, float)) and want is not None and abs(got - want) <= 0.01)
print(json.dumps({'passed': all(checks.values()), 'checks': checks, 'not_applicable': not_applicable}, indent=2))
