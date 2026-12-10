#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One sandboxed eval run end to end, with its evidence collected: run_agent -> grade -> check_evidence -> compare (E2E-1).

  set -a; . examples/cyber-exposure-triage/.env; set +a
  ~/akf-venv/bin/python evals/cyber-exposure-triage/smoke_run.py runs/cy-7-small \\
      --arms retrieval=nemotron,ontology=schema,gpu=cpu,model=frontier --run runs/r-7-smoke \\
      --evidence-dir evals/cyber-exposure-triage/evidence/fa-01 [--image IMAGE] [--grade-only] \\
      [--judgments RUN-grade/judgments.json [--judge-model nvidia/nemotron-3-ultra-550b-a55b]]

OUT is a generate_data.py output; its truth sibling OUT-truth is read only by grade.py, never by the run. Steps:
  1. run_agent.py OUT --arms ... --run RUN            the sandboxed run (per-run image layer, OpenShell, Pi under Relay);
                                                      --grade-only skips it and expects RUN and its traces to exist
  2. grade.py RUN OUT-truth RUN-grade --evidence      deterministic tasks graded, rubric episodes written for a judge,
                                                      evidence completeness through check_evidence.py, sandbox audit;
                                                      with --judgments FILE (judge.py's output over an earlier grade's
                                                      judge-episodes.json) the verdicts are folded in through grade.py
                                                      --judgments FILE --judge-model MODEL, the file is copied into the
                                                      grade directory as judgments.json, and the judge must be the OD-01
                                                      judge, never an arm model (judge.py refuses the same)
  3. check_evidence.py RUN --json RUN-evidence.json   every cited item resolved against the run's own data
  4. compare.py RUN-grade --json RUN-compare.json     the arm table for this one run (void and demo runs are listed, not scored)
  5. copies into EVIDENCE_DIR: RUN-meta.json, RUN-policy.yaml, RUN-sandbox.log, RUN-sandbox-rules.json, the grade
     directory, the evidence and compare JSON, and RUN-trace-metrics.json (evals/shared/trace_metrics.py over the Pi and
     ATOF traces; the raw traces, tens of MB with every prompt and response, stay beside the run outside the repository),
     and writes smoke.json with the acceptance checks of FA-01: runner exit 0; every task in questions.json answered
     (answers/<task_id>.json present) plus answers/run.json; Pi trace, ATOF trace and sandbox log present and non-empty;
     audit.switched_off_but_used empty; grade summary present. The copied files are scanned for key material (nvapi-,
     sk-) and the copy is refused if any is found; host paths in them become repository-relative or start with ~.
Exit status 1 when a check fails (the evidence is still written). Standard library only here; the steps need the kit's
own requirements (pandas, pyarrow, pyyaml) in the interpreter that runs this file.
"""
import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

KIT = Path(__file__).resolve().parent
REPO = KIT.parents[1]
EXAMPLE = REPO / 'examples' / 'cyber-exposure-triage'
JUDGE_MODEL = 'nvidia/nemotron-3-ultra-550b-a55b'  # decision OD-01; judge.py reads the same from eval_models.json
COPIED_SUFFIXES = ('-meta.json', '-policy.yaml', '-sandbox.log', '-sandbox-rules.json')
TRACE_SUFFIXES = ('-pi.jsonl', '-atof.jsonl')  # summarized into RUN-trace-metrics.json, not copied
SECRET = re.compile(r'nvapi-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9]{16,}|Bearer [A-Za-z0-9._-]{20,}')


def beside(run: Path, suffix: str) -> Path:
    return run.parent / (run.name + suffix)


def step(argv, log=print, timeout=7200):
    log('$ ' + ' '.join(str(a) for a in argv), flush=True)
    started = time.monotonic()
    proc = subprocess.run([str(a) for a in argv], capture_output=True, text=True, timeout=timeout)
    tail = (proc.stdout or '').strip().splitlines()[-12:]
    for line in tail:
        log('   ' + line[:300])
    if proc.stderr.strip():
        for line in proc.stderr.strip().splitlines()[-8:]:
            log('   ! ' + line[:300])
    return {'argv': [str(a) for a in argv], 'exit_status': proc.returncode, 'seconds': round(time.monotonic() - started, 1),
            'stdout_tail': tail, 'stderr_tail': proc.stderr.strip().splitlines()[-20:]}


def answers_present(run: Path):
    questions = json.loads((run / 'questions.json').read_text())
    ids = [(q.get('task_id') or q.get('id')) if isinstance(q, dict) else q for q in (questions.get('tasks') or questions.get('questions') or questions)]
    present = [t for t in ids if (run / 'answers' / f'{t}.json').is_file()]
    return {'expected': len(ids), 'present': len(present), 'missing': sorted(set(ids) - set(present)),
            'run_json': (run / 'answers' / 'run.json').is_file()}


def local(text):
    """A record without host paths: the checkout becomes repository-relative and the home directory ~."""
    return text.replace(str(REPO) + '/', '').replace(str(REPO), '.').replace(str(Path.home()), '~')


def judge_defaults():
    """(OD-01 judge model, arm model ids) from judge.py's reading of eval_models.json and the example's models.json; the constant when judge.py is absent."""
    try:
        spec = importlib.util.spec_from_file_location('cyber_smoke_judge', KIT / 'judge.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model, _url, _key_env, arms = module.judge_config()
        return model, set(arms)
    except Exception:  # noqa: BLE001  the pass-through must not depend on the judge runner's own imports
        return JUDGE_MODEL, set()


def trace_metrics(traces):
    spec = importlib.util.spec_from_file_location('cyber_smoke_trace_metrics', REPO / 'evals' / 'shared' / 'trace_metrics.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.metrics(traces)


def collect(run: Path, grade_dir: Path, extra, evidence_dir: Path, log=print):
    evidence_dir.mkdir(parents=True, exist_ok=True)
    copied, leaked = [], []
    for src in [beside(run, s) for s in COPIED_SUFFIXES] + list(extra):
        if src.is_file():
            text = src.read_text(errors='replace')
            if SECRET.search(text):
                leaked.append(src.name)
                continue
            (evidence_dir / src.name).write_text(local(text))
            copied.append(src.name)
    for suffix in TRACE_SUFFIXES:  # raw traces an earlier collection stored here
        for stale in (evidence_dir / (run.name + suffix), evidence_dir / (run.name + suffix + '.gz')):
            if stale.exists():
                stale.unlink()
    traces = [beside(run, s) for s in TRACE_SUFFIXES if beside(run, s).is_file()]
    if traces:
        record = {**trace_metrics(traces), 'traces': [p.name for p in traces],
                  'note': 'evals/shared/trace_metrics.py over the traces beside the run; the raw traces are not committed'}
        name = run.name + '-trace-metrics.json'
        (evidence_dir / name).write_text(json.dumps(record, indent=1) + '\n')
        copied.append(name)
    if grade_dir.is_dir():
        target = evidence_dir / 'grade'
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(grade_dir, target)
        for f in target.rglob('*'):
            if f.is_file() and f.suffix in ('.json', '.jsonl', '.md', '.txt', '.yaml'):
                f.write_text(local(f.read_text(errors='replace')))
        copied.append('grade/')
    if leaked:
        log(f'refused to copy (key material found): {leaked}')
    return copied, leaked


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--run', required=True, type=Path)
    ap.add_argument('--evidence-dir', required=True, type=Path)
    ap.add_argument('--image', help='passed to run_agent.py')
    ap.add_argument('--grade-only', action='store_true', help='RUN exists with its traces; skip run_agent.py')
    ap.add_argument('--demo', action='store_true', help='pass --demo to grade.py (laptop exercise of the pipeline; never FA-01 evidence)')
    ap.add_argument('--python', default=sys.executable, help='interpreter for the kit scripts (default: this one)')
    ap.add_argument('--task', default='FA-01', help='the PRD task this run is evidence for (recorded in smoke.json)')
    ap.add_argument('--scenario', default='E2E-1', help='the acceptance scenario (recorded in smoke.json)')
    ap.add_argument('--budget', type=int, metavar='SECONDS', help='wall-clock budget passed to run_agent.py --budget (its default otherwise)')
    ap.add_argument('--judgments', type=Path, metavar='FILE', help='judge.py output over this run\'s judge-episodes.json; passed to grade.py --judgments and copied into the grade directory')
    ap.add_argument('--judge-model', metavar='MODEL', help=f'the judge recorded with --judgments (default the OD-01 judge, {JUDGE_MODEL}); never an arm model')
    a = ap.parse_args(argv)
    py, run, out = a.python, a.run, a.out
    truth = out.parent / f'{out.name}-truth'
    if not truth.is_dir():
        sys.exit(f'{truth} not found: grade.py reads the generator\'s evaluator-only sibling')
    judge_model = None
    if a.judgments:
        default_model, arm_models = judge_defaults()
        judge_model = a.judge_model or default_model
        if judge_model in arm_models:
            sys.exit(f'--judge-model {judge_model} is an arm model; the judge is {default_model} (decision OD-01)')
        if not a.judgments.is_file():
            sys.exit(f'{a.judgments} not found: run judge.py over the grade\'s judge-episodes.json first')
        try:
            judgments = json.loads(a.judgments.read_text())
        except ValueError as e:
            sys.exit(f'{a.judgments} is not JSON: {e}')
        if not isinstance(judgments, dict) or not all(isinstance(v, dict) and 'verdict' in v for v in judgments.values()):
            sys.exit(f'{a.judgments} is not a judgments file ({{task_id: {{"verdict": ...}}}})')
        if SECRET.search(a.judgments.read_text()):
            sys.exit(f'{a.judgments} holds key material; refusing to copy it into the evidence')
    started_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    record = {'tool': 'smoke_run.py', 'task': a.task, 'scenario': a.scenario, 'started_utc': started_utc, 'out': str(out), 'run': str(run),
              'arms': a.arms, 'demo': a.demo, 'budget_s': a.budget, 'steps': {}}
    if a.judgments:
        verdicts = [v.get('verdict') for v in judgments.values()]
        record['judge'] = {'judgments': str(a.judgments), 'model': judge_model, 'episodes': len(judgments),
                           'verdicts': {k: verdicts.count(k) for k in ('pass', 'fail', 'blocked')}}
    if not a.grade_only:
        cmd = [py, KIT / 'run_agent.py', out, '--arms', a.arms, '--run', run] + (['--image', a.image] if a.image else [])
        cmd += ['--budget', str(a.budget)] if a.budget else []
        # the runner stops the agent itself at the budget and still downloads and records; this outer limit only guards a hung CLI
        record['steps']['run_agent'] = step(cmd, timeout=(a.budget or 3600) + 1800)
    grade_dir = beside(run, '-grade')
    if grade_dir.exists():
        shutil.rmtree(grade_dir)
    judged = ['--judgments', a.judgments, '--judge-model', judge_model] if a.judgments else []
    record['steps']['grade'] = step([py, KIT / 'grade.py', run, truth, grade_dir, '--evidence'] + (['--demo'] if a.demo else []) + judged)
    if a.judgments and grade_dir.is_dir() and a.judgments.resolve() != (grade_dir / 'judgments.json').resolve():
        shutil.copyfile(a.judgments, grade_dir / 'judgments.json')  # the verdicts travel with the grade into the evidence
    evidence_json = beside(run, '-evidence.json')
    if evidence_json.exists():
        evidence_json.unlink()
    summary = json.loads((grade_dir / 'summary.json').read_text()) if (grade_dir / 'summary.json').is_file() else {}
    if isinstance(summary.get('evidence'), dict):
        # grade.py --evidence resolved every cited item already; a second pass over the large preset's telemetry costs as much again
        evidence_json.write_text(json.dumps(summary['evidence'], indent=1) + '\n')
        record['steps']['check_evidence'] = {'from': 'grade.py --evidence (summary.json "evidence")', 'exit_status': 0 if all(i.get('resolves') for i in summary['evidence'].get('items', [])) else 1, 'seconds': 0.0}
    else:
        record['steps']['check_evidence'] = step([py, KIT / 'check_evidence.py', run, '--json', evidence_json])
    compare_json = beside(run, '-compare.json')
    if summary:
        record['steps']['compare'] = step([py, KIT / 'compare.py', grade_dir, '--json', compare_json])
    else:
        record['steps']['compare'] = {'skipped': 'no grade summary', 'exit_status': None, 'seconds': 0.0}

    meta = json.loads(beside(run, '-meta.json').read_text()) if beside(run, '-meta.json').is_file() else {}
    audit = summary.get('audit') or {}
    answers = answers_present(run) if (run / 'questions.json').is_file() else {'expected': None, 'present': 0, 'missing': [], 'run_json': False}
    traces = {s: (beside(run, s).is_file() and beside(run, s).stat().st_size > 0) for s in ('-pi.jsonl', '-atof.jsonl', '-sandbox.log')}
    checks = {
        'runner_exit_0': (meta.get('exit_status') == 0) if not a.grade_only else True,
        'sandbox_openshell': meta.get('sandbox') == 'openshell',
        'all_answers_present': answers['expected'] is not None and answers['present'] == answers['expected'] and answers['run_json'],
        'traces_present': all(traces.values()),
        'switched_off_but_used_empty': not (audit.get('switched_off_but_used') or []),
        'grade_summary_present': bool(summary),
        'grade_exit_0': record['steps']['grade']['exit_status'] == 0,
        'check_evidence_exit_0': record['steps']['check_evidence']['exit_status'] == 0,
    }
    if a.judgments:
        checks['judge_model_recorded'] = summary.get('judge_model') == judge_model
    record.update(meta_excerpt={k: meta.get(k) for k in ('sandbox', 'exit_status', 'denial_count', 'image', 'run_image_id', 'policy_sha256', 'models', 'usage', 'providers', 'versions',
                                                          'budget_s', 'timed_out', 'started_utc', 'ended_utc')},
                  answers=answers, traces=traces, audit=audit,
                  grade_summary_excerpt={k: summary.get(k) for k in ('accuracy', 'blocked', 'missing', 'ungraded', 'unjudged', 'urgent_metrics',
                                                                     'evidence_completeness', 'void', 'sandbox', 'judge_model', 'backends') if k in summary},
                  checks=checks)
    copied, leaked = collect(run, grade_dir, [evidence_json, compare_json], a.evidence_dir)
    record['evidence_dir'] = {'path': str(a.evidence_dir), 'copied': copied, 'refused_key_material': leaked}
    checks['no_key_material_in_evidence'] = not leaked
    record['pass'] = all(checks.values())
    record['seconds'] = round(sum(s.get('seconds', 0.0) for s in record['steps'].values()), 1)
    (a.evidence_dir / 'smoke.json').write_text(local(json.dumps(record, indent=1)) + '\n')  # no host paths in the record either
    for k, v in checks.items():
        print(f'  {k:30s} {v}')
    print(f"wrote {a.evidence_dir / 'smoke.json'}  pass={record['pass']}  answers {answers['present']}/{answers['expected']}  {record['seconds']}s")
    return 0 if record['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
