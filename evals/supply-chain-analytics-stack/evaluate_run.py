#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate one example run: independent checks, then a separate model judge, one summary.

python3.12 evals/supply-chain-analytics-stack/evaluate_run.py RUN_DIR OUT_DIR --judge MODEL [--no-judge]

RUN_DIR is the agent's run directory (scenario.json, PROMPT.md, RUNTIMES.md, answers/, outputs/).
OUT_DIR must not exist. The judge sees the actual prompt, answers and receipts; never gold answers.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT / 'utilities'))
import npz  # noqa: E402  array names and shapes without numpy
p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument('run', type=Path)
p.add_argument('out', type=Path)
p.add_argument('--judge', default=None, help='judge model (prefer one different from the actor)')
p.add_argument('--no-judge', action='store_true', help='checks and episode only (offline)')
p.add_argument('--trace', type=Path, help='optional harness trace (pi --mode json, claude -p stream-json or codex exec --json events, one turn) to summarize skill reads and commands')
a = p.parse_args()
if not a.no_judge and not a.judge:
    p.error('--judge MODEL is required unless --no-judge')
a.out.mkdir(parents=True, exist_ok=False)
run = a.run.resolve()
scenario = run / 'scenario.json'
if not scenario.exists():
    scenario = KIT.parents[1] / 'examples/supply-chain-analytics-stack/scenario.json'

checks = json.loads(subprocess.run([sys.executable, str(KIT / 'check_run.py'), str(run)],
                                   capture_output=True, text=True, check=True).stdout)
(a.out / 'checks.json').write_text(json.dumps({'passed': checks['passed'], 'checks': checks['checks'],
                                               'not_applicable': checks.get('not_applicable', [])}, indent=1) + '\n')

receipts = {}
for f in sorted((run / 'outputs').rglob('*.json')):
    try:
        d = json.loads(f.read_text())
    except ValueError:
        continue
    if isinstance(d, dict) and 'integrality' not in d:
        keep = {k: (v if isinstance(v, (str, int, float, bool)) else json.dumps(v)[:400]) for k, v in d.items()
                if 'backend' in k or k in ('status', 'model', 'hosted_calls') or k.endswith('receipts')}
        if keep:
            receipts[f.relative_to(run).as_posix()] = keep
for f in sorted((run / 'outputs').rglob('*.npz')):
    try:
        shapes = ', '.join(f'{k} {s}' for k, s in npz.arrays(f).items())
        receipts[f.relative_to(run).as_posix()] = {'format': 'npz', 'arrays': shapes[:400]}
    except ValueError:
        receipts[f.relative_to(run).as_posix()] = {'format': 'npz', 'arrays': 'unreadable'}
files = {d: sorted(p.relative_to(run).as_posix() for p in (run / d).rglob('*') if p.is_file())
         for d in ('answers', 'scripts', 'outputs') if (run / d).exists()}
trace = None
if a.trace:
    starts, failed = [], 0
    for line in a.trace.read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get('type') == 'tool_execution_start':  # pi --mode json
            starts.append((e.get('toolName'), e.get('args') or {}))
        elif e.get('type') == 'tool_execution_end' and e.get('isError'):
            failed += 1
        elif e.get('type') in ('assistant', 'user'):  # claude -p --output-format stream-json
            for block in (e.get('message') or {}).get('content') or []:
                if not isinstance(block, dict):
                    continue
                if block.get('type') == 'tool_use':
                    args = block.get('input') or {}
                    starts.append((str(block.get('name', '')).lower(), {'path': args.get('file_path', ''), 'command': args.get('command', '')}))
                elif block.get('type') == 'tool_result' and block.get('is_error'):
                    failed += 1
        elif e.get('type') == 'item.completed' and (e.get('item') or {}).get('type') == 'command_execution':  # codex exec --json
            starts.append(('bash', {'command': e['item'].get('command', '')}))
            failed += e['item'].get('exit_code') not in (0, None) or e['item'].get('status') == 'failed'
    import re as _re
    skill_path = _re.compile(r'\.agents/skills/[\w.-]+(?:/[\w./-]*[\w-])?')  # a skill's directory, or a file in it
    read_files = ({m.group(0) for t, x in starts if t == 'read' for m in [skill_path.search(str(x.get('path', '')))] if m}
                  | {m for t, x in starts if t == 'bash' for m in skill_path.findall(x.get('command', ''))})
    trace = {'tool_calls': len(starts), 'failed_tool_calls': failed,
             'skill_files_read': sorted(read_files),
             'skills_read': sorted({p.split('/')[2] for p in read_files}),  # the skills touched, by directory name
             'commands_run': [x.get('command', '')[:160] for t, x in starts if t == 'bash'][:60]}
episode = {'prompt': (run / 'PROMPT.md').read_text(),
           'result': '\n\n'.join((run / f'answers/q{i}.md').read_text() for i in range(1, 7) if (run / f'answers/q{i}.md').exists()),
           'evidence': {'q5_cases': json.loads((run / 'answers/q5.json').read_text()),
                        'q6_proposal': json.loads((run / 'answers/q6.json').read_text()),
                        'output_receipts': receipts,
                        'files_written': files,
                        'host_trace_summary': trace,
                        'runtimes_available': (run / 'RUNTIMES.md').read_text(),
                        'independent_checks': checks}}
(a.out / 'episode.json').write_text(json.dumps(episode, indent=1) + '\n')

summary = {'checks': f"{sum(checks['checks'].values())}/{len(checks['checks'])}",
           'failed_checks': [k for k, v in checks['checks'].items() if not v],
           'not_applicable': checks.get('not_applicable', [])}
judge_failed = False
if not a.no_judge:
    judged = subprocess.run([sys.executable, str(KIT / 'utilities/evaluate.py'), '--episode', str(a.out / 'episode.json'),
                             '--source', str(scenario), '--checks', str(a.out / 'checks.json'),
                             '--rubric', str(KIT / 'evals.json'), '--model', a.judge, '--output', str(a.out / 'evaluation.json')],
                            capture_output=True, text=True)
    if (a.out / 'evaluation.json').exists():  # exit 1 here only means the verdict did not pass
        ev = json.loads((a.out / 'evaluation.json').read_text())
        aq = ev.get('answer_quality') or {}
        summary |= {'judge': a.judge, 'passed': ev.get('passed'), 'criteria': aq.get('criteria'), 'issues': aq.get('issues')}
    else:  # no verdict was recorded: say why instead of writing a summary that looks like a no-judge run
        judge_failed = True
        summary |= {'judge': a.judge, 'judge_error': (judged.stderr or judged.stdout).strip() or f'exit code {judged.returncode}'}
        print(f"Judge failed: {summary['judge_error']}", file=sys.stderr)
(a.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps(summary, indent=1))
sys.exit(1 if judge_failed else 0)
