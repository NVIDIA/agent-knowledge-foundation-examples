#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate one example run, or two that differ in one switch: independent checks, a separate model judge, one summary.

  python3 evals/market-analysis/evaluate_run.py RUN_DIR OUT_DIR --judge MODEL [--result FILE] [--no-judge]
      [--baseline RUN_OFF [--baseline-result FILE]]

RUN_DIR is the agent's run directory (prepare_run.py made it: settings.json, answers/q1..q6.json, answers/environment.json,
scripts/, outputs/, receipts/). OUT_DIR must not exist. `--result` is the agent's final message; without it the judge reads
the answer files. The episode is built from the run itself: the RUNBOOK's questions, the agent's result, and the receipts
each answer carries (Auto Ontology's SQL, the engine each analysis ran on, the Kumo graph, the retrieved passages). The
judge never sees the answer key. A run on scaled data is checked against a key oracle.py builds from that run's data.

Writes checks.json, episode.json, evaluation.json (with --judge) and summary.json. The summary lists the components the
run's settings switched off and the ones the run reported as blocked (or, for the GPU, did not have): the checker accepts
both, so a pass covers what actually ran.

With --baseline, RUN_OFF is evaluated the same way into OUT_DIR/baseline and the summary adds `comparison`: the settings
that differ, each question's checks passed in both runs, the judge's verdicts, the analysis time each run recorded in
outputs/timings.jsonl, and the difference. The two runs should differ in one switch (prepare_run.py --ontology off,
--retrieval none, --gpu off, ...), so the difference is that component's contribution in this one pair of runs. The kit's
uplift and GPU studies are the controlled, repeated versions of the same comparisons.
"""
import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

KIT = Path(__file__).resolve().parent
EXAMPLE = KIT.parents[1] / 'examples' / 'market-analysis'
QUESTIONS = ('q1', 'q2', 'q3', 'q4', 'q5', 'q6')


def questions():
    runbook = (EXAMPLE / 'RUNBOOK.md').read_text()
    return [' '.join(line.lstrip('> ') for line in q.splitlines()) for q in re.findall(r'^> (.+(?:\n> .+)*)', runbook, re.M)][:6]


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def timings(run):
    """outputs/timings.jsonl, one record per `accelerate.py run`: total seconds and the devices used."""
    try:
        records = [r for r in map(json.loads, (run / 'outputs' / 'timings.jsonl').read_text().splitlines()) if isinstance(r, dict)]
    except (OSError, ValueError):
        records = []
    return {'scripts_run': len(records), 'devices': sorted({str(r.get('device')) for r in records}),
            'seconds': round(sum(r.get('seconds', 0) for r in records if isinstance(r.get('seconds'), (int, float))), 3)}


def evidence(answers, run):
    """What each answer says produced it, trimmed so the judge reads receipts, not whole payloads."""
    out = {}
    q1, q5, q6 = answers.get('q1') or {}, answers.get('q5') or {}, answers.get('q6') or {}
    if isinstance(q1, dict):
        out['q1_auto_ontology'] = q1.get('ontology')
    for q in ('q2', 'q3', 'q4'):
        if isinstance(answers.get(q), dict):
            out[f'{q}_engine'] = answers[q].get('engine')
    if isinstance(q5, dict):
        receipt = q5.get('receipt') if isinstance(q5.get('receipt'), dict) else {}
        out['q5_kumo'] = {k: receipt.get(k) for k in ('service', 'endpoint', 'model', 'package_version', 'pql', 'anchor', 'graph', 'http_calls')} \
            if receipt else {k: q5.get(k) for k in ('blocked', 'kind', 'reason')}
    if isinstance(q6, dict):
        retrieval = q6.get('retrieval') if isinstance(q6.get('retrieval'), dict) else {}
        out['q6_retrieval'] = ({k: retrieval.get(k) for k in ('tool', 'method', 'documents', 'embed_model', 'rerank_model', 'query', 'blocked', 'reason')} |
                               {'passages': [{k: p.get(k) for k in ('document', 'chunk', 'score', 'rerank_score')} | {'text': str(p.get('text'))[:600]}
                                             for p in (retrieval.get('passages') or [])[:3] if isinstance(p, dict)]}) if retrieval else None
    out['environment'] = answers.get('environment')
    out['settings'] = load(run / 'settings.json')
    out['timings'] = timings(run)
    out['files'] = {d: sorted(p.relative_to(run).as_posix() for p in (run / d).rglob('*') if p.is_file())[:60]
                    for d in ('scripts', 'outputs', 'receipts') if (run / d).exists()}
    return out


def components(answers, settings):
    """(switched off by settings.json, reported blocked or unavailable by the run)."""
    off = [name for name, hit in (('auto_ontology (Q1)', settings.get('ontology') == 'off'), ('kumo (Q5)', settings.get('kumo') == 'off'),
                                  ('retrieval (Q6)', settings.get('retrieval') == 'none'), ('gpu (Q2-Q4)', settings.get('gpu') == 'off')) if hit]
    part = lambda q, field: answers[q].get(field) if isinstance(answers.get(q), dict) and isinstance(answers[q].get(field), dict) else {}
    blocked = [name for name, hit in (
        ('auto_ontology (Q1)', part('q1', 'ontology').get('blocked') is True),
        ('kumo (Q5)', isinstance(answers.get('q5'), dict) and answers['q5'].get('blocked') is True and settings.get('kumo') != 'off'),
        ('retrieval (Q6)', part('q6', 'retrieval').get('blocked') is True),
        ('gpu (Q2-Q4)', settings.get('gpu') != 'off' and isinstance(answers.get('environment'), dict)
         and answers['environment'].get('gpu_usable') is not True)) if hit]
    return off, blocked


def evaluate(run, out, judge, result_file):
    out.mkdir(parents=True, exist_ok=False)
    settings = load(run / 'settings.json') or {}
    check = [sys.executable, str(KIT / 'check_run.py'), str(run), '--output', str(out / 'checks.json')]
    if (settings.get('scale') or 36) != 36:  # scaled data: key it from the run's own data
        subprocess.run([sys.executable, str(KIT / 'oracle.py'), '--data', str(run / 'data'), '--out', str(out / 'answer-key.json')],
                       check=True, capture_output=True, text=True)
        check += ['--key', str(out / 'answer-key.json')]
    done = subprocess.run(check, capture_output=True, text=True)
    checks = load(out / 'checks.json')
    if checks is None:
        raise SystemExit(f'check_run.py failed on {run}: {(done.stderr or done.stdout).strip()[-500:]}')

    answers = {q: load(run / 'answers' / f'{q}.json') for q in ('environment', *QUESTIONS)}
    result = result_file.read_text() if result_file else json.dumps({q: v for q, v in answers.items() if q != 'environment'}, default=str)[:20000]
    episode = {'prompt': '\n\n'.join(questions()), 'result': result, 'evidence': [evidence(answers, run)]}
    (out / 'episode.json').write_text(json.dumps(episode, indent=2, default=str) + '\n')

    off, blocked = components(answers, settings)
    summary = {'run': str(run), 'settings': settings, 'checks_passed': checks['passed'],
               'components_off': off, 'components_blocked': blocked,  # a pass of what ran, not of every component
               'checks_failed': [k for k, v in checks['checks'].items() if not v], 'judge': None}
    if judge:
        done = subprocess.run([sys.executable, str(KIT / 'utilities' / 'evaluate.py'), '--episode', str(out / 'episode.json'),
                               '--source', str(EXAMPLE / 'scenario.json'), '--checks', str(out / 'checks.json'),
                               '--rubric', str(KIT / 'evals.json'), '--model', judge, '--output', str(out / 'evaluation.json')],
                              capture_output=True, text=True)
        verdict = load(out / 'evaluation.json')
        quality = (verdict or {}).get('answer_quality') or {}
        summary['judge'] = {'model': judge, 'passed': (verdict or {}).get('passed'), 'criteria': quality.get('criteria'),
                            'issues': quality.get('issues'), 'error': None if verdict else (done.stderr or done.stdout).strip()[-300:]}
    summary['passed'] = checks['passed'] and (not judge or bool(summary['judge'] and summary['judge']['passed']))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary, checks, timings(run)


def per_question(checks):
    tally = defaultdict(lambda: [0, 0])
    for name, ok in checks['checks'].items():
        q = name.split('_')[0]
        tally[q][0] += bool(ok)
        tally[q][1] += 1
    return {q: f'{tally[q][0]}/{tally[q][1]}' for q in (*QUESTIONS, 'environment') if q in tally}


def compare(on, off):
    """The difference between a run with a component and the same run without it."""
    (s_on, c_on, t_on), (s_off, c_off, t_off) = on, off
    differ = {k: {'run': s_on['settings'].get(k), 'baseline': s_off['settings'].get(k)}
              for k in sorted(set(s_on['settings']) | set(s_off['settings'])) if s_on['settings'].get(k) != s_off['settings'].get(k)}
    both = sorted(set(c_on['checks']) & set(c_off['checks']))
    judged = lambda s: (s['judge'] or {}).get('passed')
    return {'settings_differ': differ,
            'note': None if len(differ) == 1 else 'the runs differ in more than one switch, so the difference is not one component\'s',
            'checks_passed': {'run': per_question(c_on), 'baseline': per_question(c_off)},
            'gained': [k for k in both if c_on['checks'][k] and not c_off['checks'][k]],
            'lost': [k for k in both if c_off['checks'][k] and not c_on['checks'][k]],
            'judge_passed': {'run': judged(s_on), 'baseline': judged(s_off)},
            'analysis_time': {'run': t_on, 'baseline': t_off,
                              'speedup': round(t_off['seconds'] / t_on['seconds'], 2) if t_on['seconds'] and t_off['seconds'] else None},
            'caveat': 'one pair of runs by one agent: the agent may also have chosen different methods; the kit\'s uplift and GPU '
                      'studies repeat the comparison under control'}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('run', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--judge', help='judge model id (prefer one other than the agent\'s)')
    ap.add_argument('--result', type=Path, help="the agent's final message")
    ap.add_argument('--no-judge', action='store_true', help='checks and episode only (offline)')
    ap.add_argument('--baseline', type=Path, help='the same run with one component switched off, to report the difference')
    ap.add_argument('--baseline-result', type=Path, help="the baseline agent's final message")
    a = ap.parse_args()
    if not a.no_judge and not a.judge:
        ap.error('--judge MODEL is required unless --no-judge')
    judge = None if a.no_judge else a.judge
    first = evaluate(a.run.resolve(), a.out, judge, a.result)
    summary = first[0]
    if a.baseline:
        baseline = evaluate(a.baseline.resolve(), a.out / 'baseline', judge, a.baseline_result)
        summary['comparison'] = compare(first, baseline)
        (a.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
