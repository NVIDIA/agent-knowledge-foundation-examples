#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The FA-03 arm pilot matrix: one graded, sandboxed run per arm value on one generator output, then the arm comparison (E2E-2).

  ~/akf-venv/bin/python evals/cyber-exposure-triage/arm_matrix.py runs/cy-7-large \\
      --evidence-dir evals/cyber-exposure-triage/evidence/fa-03 [--budget 3600] [--only retrieval=none --only base] [--redo]
      [--skip-preflight] [--plan-only]

Starting from the base configuration (FA-01's: retrieval=nemotron, ontology=schema, gpu=cpu, model=frontier) one arm is varied
at a time over every value arms.json lists, so the matrix is the base run plus one run per other arm value: retrieval none and
bm25, gpu gpu, model nemotron, and ontology auto_ontology last. Each run goes through smoke_run.py (run_agent.py under the
wall-clock budget, grade.py --evidence, check_evidence.py, compare.py; traces and grade copied into EVIDENCE_DIR/<run>/).
A run whose evidence directory already holds a completed smoke.json (status ok, timed_out or void) is kept, not repeated
(--redo repeats it); a failed or incomplete one is repeated, so the matrix resumes. Before a repeat the previous attempt's run
directory and the files beside it are removed (run_agent.py refuses a non-empty RUN; the run's data are hard links to the
generator output) and its smoke.json is kept in the evidence directory as smoke.<started_utc>.json.

The ontology arm depends on a deployment and on the catalog's embedding endpoint, which the deployment calls for every question;
before that run a preflight asks the deployment for its compilation status and the embedding endpoint for three quick answers,
with AUTO_ONTOLOGY_HOST, AUTO_ONTOLOGY_API_TOKEN and NVIDIA_API_KEY from the environment or else the example's .env file
(examples/cyber-exposure-triage/.env, the file the RUNBOOK has the operator fill; values are never printed or recorded).
A failed preflight records the arm as blocked with the reason (the PRD's rule: blocked is recorded, never substituted) and the
matrix goes on; --skip-preflight runs it regardless. Nothing is ever re-run with more time: a run that hits the budget is
timed_out and graded on what it produced (run_agent.py).

Afterwards compare.py runs over every grade directory present and writes EVIDENCE_DIR/arm-comparison.json and rows.jsonl, and
matrix.json records each arm's status (ok, timed_out, void, failed, blocked, incomplete; a run that wrote no answer is failed,
whatever its exit status) with the E2E-2 verdict: pass when every
arm that was not blocked produced a graded run with its traces and none is void. Standard library only; the steps need the kit's
requirements in the interpreter that runs this file.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

KIT = Path(__file__).resolve().parent
EXAMPLE = KIT.parents[1] / 'examples' / 'cyber-exposure-triage'
REPO = KIT.parents[1]
ARMS_FILE = KIT / 'arms.json'
CAPABILITIES = ('retrieval', 'gpu', 'model', 'ontology')  # the order runs happen in: the ontology arm last, behind its preflight
BASE_ARMS = 'retrieval=nemotron,ontology=schema,gpu=cpu,model=frontier'
DEFAULT_BUDGET = 3600
STATUSES = ('ok', 'timed_out', 'void', 'failed', 'blocked', 'incomplete')
KEPT = ('ok', 'timed_out', 'void')  # a completed run is kept on resume; failed and incomplete runs are repeated
ENV_FILE = EXAMPLE / '.env'


def parse_arms(text):
    pairs = [p.split('=', 1) for p in text.split(',') if p]
    arms = {k.strip(): v.strip() for k, v in pairs}
    missing = [c for c in CAPABILITIES if c not in arms]
    if missing:
        raise SystemExit(f'--base lacks {missing}')
    return arms


def arm_string(arms):
    return ','.join(f'{c}={arms[c]}' for c in ('retrieval', 'ontology', 'gpu', 'model'))


def plan(base, arms_json, only=None, prefix='r-7-large'):
    """The matrix: the base run, then one run per other arm value, one capability at a time, ontology last.
    `only` keeps the entries named 'base' or 'cap=value'."""
    entries = [{'name': f'{prefix}-base', 'varies': None, 'arms': dict(base)}]
    for cap in CAPABILITIES:
        for value in arms_json[cap]['arms']:
            if value == base[cap]:
                continue
            entries.append({'name': f'{prefix}-{cap}-{value}', 'varies': [cap, value], 'arms': {**base, cap: value}})
    for e in entries:
        e['arm_string'] = arm_string(e['arms'])
    if only:
        wanted = set(only)
        entries = [e for e in entries if ('base' if e['varies'] is None else '='.join(e['varies'])) in wanted]
    return entries


def embed_probe(url, model, key, attempts=3, timeout=60):
    """Status and seconds of `attempts` one-input embedding requests; the ontology deployment embeds every question this way."""
    results = []
    for _ in range(attempts):
        body = json.dumps({'input': ['probe'], 'model': model, 'input_type': 'query'}).encode()
        req = urllib.request.Request(url, data=body, method='POST',
                                     headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status = r.status
                r.read()
        except urllib.error.HTTPError as e:
            status = e.code
        except Exception as e:  # noqa: BLE001  a timeout or refused connection is the finding
            status = type(e).__name__
        results.append({'status': status, 'seconds': round(time.monotonic() - started, 1)})
    return results


def deployment_status(origin, token, timeout=30):
    req = urllib.request.Request(origin.rstrip('/') + '/api/semantic-compilation/status', headers={'x-api-key': token, 'Accept': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return {'status': r.status, 'body': json.loads(r.read().decode() or '{}')}
    except urllib.error.HTTPError as e:
        return {'status': e.code, 'body': e.read().decode()[:200]}
    except Exception as e:  # noqa: BLE001
        return {'status': type(e).__name__, 'body': str(e)[:200]}


def _runner():
    import importlib.util
    spec = importlib.util.spec_from_file_location('cyber_run_agent_for_matrix', KIT / 'run_agent.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


env_with_file = _runner().env_with_file  # one reader of the example's .env, shared with run_agent.py


def origin_from_env(env):
    raw = (env.get('AUTO_ONTOLOGY_HOST') or '').strip()
    if not raw:
        return None
    return raw if raw.startswith(('http://', 'https://')) else f'http://{raw}'


def ontology_ready(env, models, probe=embed_probe, status=deployment_status):
    """Whether the ontology arm can run now: the deployment is reachable, compiled and not compiling, and the catalog's
    embedding endpoint answered every probe with 200. Returns {ready, reasons, embed, deployment}."""
    reasons = []
    origin, token = origin_from_env(env), env.get('AUTO_ONTOLOGY_API_TOKEN', '')
    dep = None
    if not origin or not token:
        reasons.append('AUTO_ONTOLOGY_HOST or AUTO_ONTOLOGY_API_TOKEN not set')
    else:
        dep = status(origin, token)
        body = dep['body'] if isinstance(dep['body'], dict) else {}
        if dep['status'] != 200:
            reasons.append(f"deployment status {dep['status']}")
        elif not body.get('calculated'):
            reasons.append('semantic layer not compiled')
        elif body.get('running'):
            reasons.append('semantic compilation running')
    key = env.get(models.get('key_env') or 'NVIDIA_API_KEY', '')
    embed = models.get('embed') or {}
    probes = []
    if not key:
        reasons.append('NVIDIA_API_KEY not set')
    else:
        probes = probe(embed.get('url'), embed.get('model'), key)
        bad = [p['status'] for p in probes if p['status'] != 200]
        if bad:
            reasons.append(f"embedding endpoint {embed.get('model')} answered {bad} on {len(bad)} of {len(probes)} probes")
    return {'ready': not reasons, 'reasons': reasons, 'embed': probes, 'deployment': dep}


def status_of(smoke, meta, summary):
    """One of STATUSES for a run from its smoke.json record, RUN-meta excerpt and grade summary."""
    if not smoke:
        return 'incomplete'
    audit = (summary or {}).get('audit') or smoke.get('audit') or {}
    if (summary or {}).get('void') or audit.get('switched_off_but_used'):
        return 'void'
    if not summary or not smoke.get('traces') or not all(smoke['traces'].values()):
        return 'incomplete'
    if meta.get('timed_out'):
        return 'timed_out'
    if meta.get('exit_status') != 0:
        return 'failed'
    answers = smoke.get('answers') or {}
    if answers.get('expected') and not answers.get('present'):
        return 'failed'  # the agent ended without writing one answer (provider 429s, FA-03 2026-11-23): not a result of the arm
    return 'ok'


def verdict(entries):
    """E2E-2: every arm that was not blocked produced a graded run with its traces, and none is void."""
    considered = [e for e in entries if e['status'] != 'blocked']
    return bool(considered) and all(e['status'] in ('ok', 'timed_out') for e in considered)


def merge_entries(on_disk, mine, order):
    """The entries of matrix.json after this invocation writes: its own entries replace those of the same name, every other
    entry already on disk is kept (a --only invocation beside or after a full matrix), in the matrix's plan order."""
    merged = {e['name']: e for e in (on_disk or {}).get('entries', []) if isinstance(e, dict) and e.get('name')}
    merged.update({e['name']: e for e in mine})
    rank = {name: i for i, name in enumerate(order)}
    return sorted(merged.values(), key=lambda e: (rank.get(e['name'], len(rank)), e['name']))


RUN_SUFFIXES = ('-meta.json', '-policy.yaml', '-sandbox.log', '-sandbox-rules.json', '-pi.jsonl', '-atof.jsonl', '-grade',
                '-evidence.json', '-compare.json', '-staged')


def leftovers(run, evidence):
    """Whether a previous attempt left anything a repeat must clear: the run directory, a file beside it, or a smoke.json."""
    run, evidence = Path(run), Path(evidence)
    return run.exists() or (evidence / 'smoke.json').is_file() or any((run.parent / (run.name + s)).exists() for s in RUN_SUFFIXES)


def clear_run(run, evidence, log=print):
    """Make room for repeating a run: the run directory and every file or directory beside it go, the evidence directory's
    smoke.json is renamed smoke.<started_utc>.json (the previous attempt stays on record). Returns the names removed."""
    run, evidence = Path(run), Path(evidence)
    removed = []
    smoke = evidence / 'smoke.json'
    if smoke.is_file():
        stamp = (load(smoke).get('started_utc') or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')).replace(':', '')
        smoke.rename(evidence / f'smoke.{stamp}.json')
    for path in [run] + [run.parent / (run.name + s) for s in RUN_SUFFIXES]:
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(path.name)
        elif path.exists():
            path.unlink()
            removed.append(path.name)
    if removed:
        log(f"  removed the previous attempt: {', '.join(removed)}")
    return removed


def step(argv, timeout, log=print):
    log('$ ' + ' '.join(str(a) for a in argv), flush=True)
    started = time.monotonic()
    try:
        proc = subprocess.run([str(a) for a in argv], capture_output=True, text=True, timeout=timeout)
        code, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        code, out, err = 'timeout', (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or ''), ''
    tail = (out or '').strip().splitlines()[-15:]
    for line in tail:
        log('   ' + line[:300])
    return {'argv': [str(a) for a in argv], 'exit_status': code, 'seconds': round(time.monotonic() - started, 1),
            'stdout_tail': tail, 'stderr_tail': (err or '').strip().splitlines()[-10:]}


def local(text):
    """A record without host paths (as smoke_run.local): the checkout becomes repository-relative, the home directory ~."""
    return text.replace(str(REPO) + '/', '').replace(str(REPO), '.').replace(str(Path.home()), '~')


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, help='generator output (OUT); grade.py reads its OUT-truth sibling')
    ap.add_argument('--evidence-dir', required=True, type=Path)
    ap.add_argument('--runs-dir', type=Path, default=Path('runs'))
    ap.add_argument('--base', default=BASE_ARMS, help=f'the configuration one arm is varied from (default {BASE_ARMS})')
    ap.add_argument('--prefix', default=None, help='run name prefix (default r-<seed>-<preset> from OUT/manifest.json, else r-matrix)')
    ap.add_argument('--budget', type=int, default=DEFAULT_BUDGET, metavar='SECONDS', help='wall-clock budget per run, the same for every arm')
    ap.add_argument('--only', action='append', metavar='ARM', help="run only these entries: 'base' or 'cap=value'; repeatable")
    ap.add_argument('--redo', action='store_true', help='repeat entries whose evidence already exists')
    ap.add_argument('--skip-preflight', action='store_true', help='run the ontology arm without the deployment and embedding checks')
    ap.add_argument('--plan-only', action='store_true', help='print the matrix and exit')
    ap.add_argument('--image', help='sandbox image for the cpu arms (run_agent.py picks the gpu image for gpu=gpu)')
    ap.add_argument('--python', default=sys.executable)
    a = ap.parse_args(argv)
    arms_json = json.loads(ARMS_FILE.read_text())
    models = json.loads((EXAMPLE / 'models.json').read_text())
    base = parse_arms(a.base)
    manifest = load(a.out / 'manifest.json')
    prefix = a.prefix or (f"r-{manifest.get('seed')}-{manifest.get('preset')}" if manifest.get('seed') is not None and manifest.get('preset') else 'r-matrix')
    order = [e['name'] for e in plan(base, arms_json, None, prefix)]
    entries = plan(base, arms_json, a.only, prefix)
    for e in entries:
        print(f"{e['name']:32s} {e['arm_string']}")
    if a.plan_only:
        return 0
    a.evidence_dir.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    matrix = {'tool': 'arm_matrix.py', 'task': 'FA-03', 'scenario': 'E2E-2', 'started_utc': started_utc, 'out': str(a.out), 'base': a.base,
              'budget_s': a.budget, 'only': a.only, 'entries': entries, 'preflight': None}
    matrix_path = a.evidence_dir / 'matrix.json'

    def flush(final=False):
        # merge with the file on disk: another invocation (--only beside a running matrix) owns its own entries
        on_disk = load(matrix_path)
        merged = merge_entries(on_disk, entries, order)
        doc = {**on_disk, **{k: v for k, v in matrix.items() if k not in ('entries', 'statuses', 'pass')}, 'entries': merged}
        if on_disk.get('preflight') and not matrix.get('preflight'):
            doc['preflight'] = on_disk['preflight']
        doc['statuses'] = {e['name']: e.get('status', 'running') for e in merged}
        doc['pass'] = verdict([e for e in merged if e.get('status')]) if final or on_disk.get('pass') is not None else None
        matrix_path.write_text(local(json.dumps(doc, indent=1)) + '\n')
        return doc

    for e in entries:
        evidence = a.evidence_dir / e['name']
        run = a.runs_dir / e['name']
        existing = load(evidence / 'smoke.json')
        if existing and not a.redo:
            status = status_of(existing, existing.get('meta_excerpt') or {}, existing.get('grade_summary_excerpt') or {})
            if status in KEPT:
                e.update(status=status, kept='existing evidence', smoke=str(evidence / 'smoke.json'))
                print(f"{e['name']}: kept ({e['status']})")
                flush()
                continue
            print(f"{e['name']}: existing evidence is {status}; repeating the run")
        if leftovers(run, evidence):  # a repeat, with or without --redo: run_agent refuses a non-empty RUN
            previous = status_of(existing, existing.get('meta_excerpt') or {}, existing.get('grade_summary_excerpt') or {}) if existing else None
            e['previous_attempt'] = {'status': previous, 'removed': clear_run(run, evidence)}
        if e['arms']['ontology'] == 'auto_ontology' and not a.skip_preflight:
            check = ontology_ready(env_with_file(ENV_FILE, os.environ), models)
            matrix['preflight'] = {'utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'env_file': str(ENV_FILE) if ENV_FILE.is_file() else None, **check}
            if not check['ready']:
                e.update(status='blocked', reason='; '.join(check['reasons']))
                print(f"{e['name']}: blocked ({e['reason']})")
                flush()
                continue
        cmd = [a.python, KIT / 'smoke_run.py', a.out, '--arms', e['arm_string'], '--run', run, '--evidence-dir', evidence,
               '--task', 'FA-03', '--scenario', 'E2E-2', '--budget', str(a.budget)]
        if a.image and e['arms']['gpu'] != 'gpu':
            cmd += ['--image', a.image]
        e['step'] = step(cmd, timeout=a.budget + 3600)
        smoke = load(evidence / 'smoke.json')
        e.update(status=status_of(smoke, smoke.get('meta_excerpt') or {}, smoke.get('grade_summary_excerpt') or {}),
                 smoke=str(evidence / 'smoke.json') if smoke else None,
                 grade_excerpt=smoke.get('grade_summary_excerpt'), usage=(smoke.get('meta_excerpt') or {}).get('usage'))
        if e['status'] == 'failed' and not (smoke.get('answers') or {}).get('present'):
            tail = ((smoke.get('steps') or {}).get('run_agent') or {}).get('stderr_tail') or []
            e['reason'] = 'no answers written' + (f"; runner stderr: {tail[-1][:160]}" if tail else '')
        print(f"{e['name']}: {e['status']}" + (f" ({e['reason']})" if e.get('reason') else ''))
        flush()

    grade_dirs = sorted(p.parent for p in a.evidence_dir.glob('*/grade/summary.json'))
    if grade_dirs:
        matrix['compare'] = step([a.python, KIT / 'compare.py', *grade_dirs, '--json', a.evidence_dir / 'arm-comparison.json',
                                  '--rows', a.evidence_dir / 'rows.jsonl'], timeout=600)
    matrix['ended_utc'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    doc = flush(final=True)
    for e in doc['entries']:
        print(f"  {e['name']:32s} {e.get('status', 'running'):10s} {e.get('reason') or ''}")
    print(f"wrote {matrix_path}  pass={doc['pass']}  compared {len(grade_dirs)} run(s)")
    return 0 if doc['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
