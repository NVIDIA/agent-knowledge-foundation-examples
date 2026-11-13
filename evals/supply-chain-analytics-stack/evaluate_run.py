#!/usr/bin/env python3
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
p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument('run', type=Path)
p.add_argument('out', type=Path)
p.add_argument('--judge', default=None, help='judge model (prefer one different from the actor)')
p.add_argument('--no-judge', action='store_true', help='checks and episode only (offline)')
p.add_argument('--trace', type=Path, help='optional host trace (Pi --mode json events) to summarize skill reads and commands')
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
(a.out / 'checks.json').write_text(json.dumps({'passed': checks['passed'], 'checks': checks['checks']}, indent=1) + '\n')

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
        if e.get('type') == 'tool_execution_start':
            starts.append((e.get('toolName'), e.get('args') or {}))
        elif e.get('type') == 'tool_execution_end' and e.get('isError'):
            failed += 1
    trace = {'tool_calls': len(starts), 'failed_tool_calls': failed,
             'skill_files_read': sorted({x.get('path', '') for t, x in starts if t == 'read' and 'skills/' in x.get('path', '')}
                                        | {m for t, x in starts if t == 'bash' for m in __import__('re').findall(r'skills/[\w./-]+\.md', x.get('command', ''))}),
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
           'failed_checks': [k for k, v in checks['checks'].items() if not v]}
if not a.no_judge:
    subprocess.run([sys.executable, str(KIT / 'utilities/evaluate.py'), '--episode', str(a.out / 'episode.json'),
                    '--source', str(scenario), '--checks', str(a.out / 'checks.json'),
                    '--rubric', str(KIT / 'evals.json'), '--model', a.judge, '--output', str(a.out / 'evaluation.json')])
    if (a.out / 'evaluation.json').exists():
        ev = json.loads((a.out / 'evaluation.json').read_text())
        aq = ev.get('answer_quality') or {}
        summary |= {'judge': a.judge, 'passed': ev.get('passed'), 'criteria': aq.get('criteria'), 'issues': aq.get('issues')}
(a.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps(summary, indent=1))
