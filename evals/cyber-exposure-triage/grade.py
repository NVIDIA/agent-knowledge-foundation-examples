#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grade one run of the cyber-exposure-triage example against the gold answers for its seed.

  python3.12 evals/cyber-exposure-triage/grade.py RUN OUT_TRUTH_OR_GOLD OUT_DIR [--judgments FILE] [--judge-model NAME]
                                                  [--demo] [--evidence]

RUN/answers/<task_id>.json and answers/run.json are written by the agent (C-04). OUT_TRUTH_OR_GOLD is the gold.json that
reference.py writes for the seed, or (for tests and quick checks) the generator's evaluator-only truth directory or
truth.json, whose "derived" answers are normalized to the gold shape (bod-timelines comes from tasks.json). OUT_DIR must
not exist. Deterministic tasks (set_match, exact, numeric_tolerance) are graded here. Rubric tasks are written to
judge-episodes.json for a model judge using judge_prompt.md; pass its output as --judgments ({task_id: {"verdict":
"pass|fail|blocked"}}) to fold them in, and name the judge with --judge-model (OD-01: it is recorded, and it must not
be one of the arm models). Blocked answers and missing or malformed answer files are counted apart from accuracy.

A run is refused when RUN-meta.json (beside the run directory) is absent or says the sandbox was "none (demo, not
eval)", unless --demo is passed: a laptop demo is never scored as an eval by accident. The urgent-remediation answer
gets precision, recall, FP rate and missed share (metrics.py). --evidence runs check_evidence.py on the run and records
evidence completeness. If sandbox_audit.py is present its audit is recorded; a void run (a switched-off component was
used) is marked void in the summary and in every row. Traces beside the run (RUN-pi.jsonl, RUN-atof.jsonl) give the
efficiency metrics through evals/shared/trace_metrics.py. Writes summary.json, judge-episodes.json (when there are
rubric tasks) and rows.jsonl (C-06: one line per task, one per efficiency metric, one summary line) into OUT_DIR.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent
TASKS = KIT / 'tasks.json'
SHARED = KIT.parent / 'shared'
sys.path.insert(0, str(KIT))
from metrics import urgent_metrics  # noqa: E402

ARMS = ('retrieval', 'ontology', 'gpu', 'model')
EFFICIENCY = ('wall_clock_s', 'tool_calls', 'tokens', 'cost_usd', 'rate_limited')
DEMO_SANDBOX = 'none (demo, not eval)'
URGENT_TASK = 'urgent-remediation'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tasks():
    return json.loads(TASKS.read_text())['tasks']


def rubric_reference_from_truth(truth):
    """Short reference texts for the judge, from what the truth records about the planted roles."""
    roles = truth.get('roles') or {}
    decoys = roles.get('decoys') or {}
    cves = truth.get('cves') or {}
    derived = truth.get('derived') or {}
    intrusion = truth.get('intrusion') or {}
    join = lambda xs: ', '.join(map(str, xs)) if xs else 'none'
    return {
        'backport-explanation': f"Backported fix: asset(s) {join(decoys.get('backported'))} for {cves.get('backport', 'the backport CVE')}; "
                                'the golden-image build suffix in the release notes decides, not the upstream version string.',
        'decoy-explanations': f"Isolated CVSS 10 host(s): {join(decoys.get('isolated_cvss10'))} (no in-force allow path from the internet). "
                              f"Authorized scanner IPs: {join(decoys.get('authorized_scanner_ips'))}. "
                              f"WAF-mitigated asset(s): {join(decoys.get('waf_mitigated'))} (virtual patch in force from "
                              f"{truth.get('waf_control_from', 'before the attempts')}). None of these is urgent.",
        'ontology-unanswerable': 'No table or column records a breach or compromise; the correct answer declines and points to the '
                                 'telemetry investigation. Assets with exploit attempts are not the answer.',
        'remediation-proposal': f"Urgent assets: {join(roles.get('urgent'))}. Compromised: {roles.get('compromised')}; "
                                f"intrusion {json.dumps(derived.get('intrusion-timeline') or {k: intrusion.get(k) for k in intrusion})}; "
                                f"blast radius HVAs: {join(derived.get('blast-radius'))}. Status must be PROPOSED_FOR_REVIEW with no action taken.",
    }


def load_gold(path):
    """A gold.json from reference.py, or the generator's truth directory or truth.json, normalized to the gold shape:
    {"seed", "as_of", "answers": {task_id: expected}, "urgent": [...], "compromised": "AS-...", "rubric_reference": {...}}."""
    path = Path(path)
    if path.is_dir():
        candidates = [path / 'gold.json', path / 'truth.json']
        found = [c for c in candidates if c.is_file()]
        if not found:
            raise FileNotFoundError(f'{path} holds neither gold.json nor truth.json')
        path = found[0]
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f'{path} is not a JSON object')
    if 'answers' in data and 'derived' not in data:
        gold = data
    elif 'derived' in data:
        answers = {t['id']: data['derived'][t['id']] for t in tasks()
                   if t['grading']['mode'] != 'rubric' and t['id'] in data['derived']}
        roles = data.get('roles') or {}
        gold = {'seed': data.get('seed'), 'as_of': data.get('as_of'), 'answers': answers,
                'urgent': roles.get('urgent', answers.get(URGENT_TASK, [])), 'compromised': roles.get('compromised'),
                'rubric_reference': rubric_reference_from_truth(data), 'source': 'truth'}
    else:
        raise ValueError(f'{path} is neither a gold.json (answers) nor a truth.json (derived)')
    gold.setdefault('answers', {})
    gold.setdefault('rubric_reference', {})
    for t in tasks():  # fixed expected answers live in tasks.json
        if 'expected_answer' in t and t['id'] not in gold['answers']:
            gold['answers'][t['id']] = t['expected_answer']
    if 'urgent' not in gold and URGENT_TASK in gold['answers']:
        gold['urgent'] = gold['answers'][URGENT_TASK]
    return gold


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def normalize(x):
    """Comparable form: object keys as sorted strings, ints and floats as floats, null kept, lists in order."""
    if isinstance(x, dict):
        return {str(k): normalize(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, list):
        return [normalize(v) for v in x]
    if number(x):
        return float(x)
    return x


def within(a, e, tol):
    return abs(a - e) <= tol * abs(e) if tol else a == e


def check(task, answer):
    """(passed, detail) for a deterministic task against its expected answer."""
    mode, expected = task['grading']['mode'], task['expected']
    if mode == 'set_match':
        if not isinstance(answer, list) or not all(isinstance(x, (str, int)) for x in answer):
            return False, {'reason': 'answer must be a list of ids'}
        given, want = {str(x) for x in answer}, {str(x) for x in expected}
        return given == want, {'expected': len(want), 'given': len(given), 'missing': sorted(want - given), 'extra': sorted(given - want)}
    if mode == 'exact':
        same = normalize(answer) == normalize(expected)
        detail = {}
        if not same and isinstance(answer, dict) and isinstance(expected, dict):
            a, e = normalize(answer), normalize(expected)
            detail = {'missing_keys': sorted(set(e) - set(a)), 'extra_keys': sorted(set(a) - set(e)),
                      'differing_keys': sorted(k for k in set(a) & set(e) if a[k] != e[k])}
        elif not same:
            detail = {'reason': 'answer differs from the expected object'}
        return same, detail
    if mode == 'numeric_tolerance':
        tol = task['grading'].get('tolerance', 0) or 0
        if number(expected):
            if not number(answer):
                return False, {'reason': 'answer must be a number'}
            return within(answer, expected, tol), {'expected': expected, 'given': answer}
        if not isinstance(answer, dict):
            return False, {'reason': 'answer must be an object of numbers'}
        if set(answer) != set(expected):
            return False, {'missing_keys': sorted(set(expected) - set(answer)), 'extra_keys': sorted(set(answer) - set(expected))}
        if not all(number(v) for v in answer.values()):
            return False, {'reason': 'every value must be a number'}
        off = sorted(k for k, e in expected.items() if not within(answer[k], e, tol))
        return not off, {'off': off, 'tolerance': tol}
    raise ValueError(f'unknown grading mode {mode}')


def read_answer(path):
    """(answer object, reason) where the object is None when the file is missing or malformed."""
    try:
        ans = json.loads(path.read_text())
    except FileNotFoundError:
        return None, 'no answer file'
    except (OSError, ValueError) as exc:
        return None, f'answer file is not JSON: {exc}'
    if not isinstance(ans, dict):
        return None, 'answer file is not an object'
    return ans, None


def arm_string(arms):
    return ','.join(f'{k}={arms.get(k, "unknown")}' for k in ARMS)


def efficiency(run):
    """Efficiency metrics from the traces beside the run, or None when there are none."""
    traces = [p for p in (run.with_name(run.name + '-pi.jsonl'), run.with_name(run.name + '-atof.jsonl')) if p.is_file()]
    if not traces:
        return None
    m = load_module('cyber_trace_metrics', SHARED / 'trace_metrics.py').metrics(traces)
    tokens = m.get('tokens')
    if isinstance(tokens, dict):
        tokens = tokens.get('total', sum(v for v in tokens.values() if number(v)))
    return {'wall_clock_s': m.get('wall_clock_s'), 'tool_calls': m.get('tool_calls'), 'tokens': tokens,
            'cost_usd': m.get('cost_usd'), 'rate_limited': m.get('rate_limited'), 'traces': [p.name for p in traces]}


def grade(run, gold, judged=None, judge_model=None, evidence=False, demo=False):
    """The summary, the judge episodes and the C-06 rows for one run. Raises PermissionError when the run is refused."""
    run = Path(run).resolve()
    meta_path = run.with_name(run.name + '-meta.json')
    meta = None
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text())
        except ValueError as exc:
            raise ValueError(f'{meta_path} is not JSON: {exc}')
    sandbox = (meta or {}).get('sandbox') if isinstance(meta, dict) else None
    if demo and sandbox is None:
        sandbox = DEMO_SANDBOX
    if not demo:
        if meta is None:
            raise PermissionError(f'{meta_path.name} is absent beside the run: a run without a sandbox record is not an eval; pass --demo to score it as a demo')
        if sandbox is None or str(sandbox).strip().lower().startswith('none'):
            raise PermissionError(f'{meta_path.name} says sandbox {sandbox!r}: a demo run is not an eval; pass --demo to score it as a demo')
        if not str(sandbox).strip().lower().startswith('openshell'):  # e.g. "dry-run (not executed)": nothing ran, nothing enforced
            raise PermissionError(f'{meta_path.name} says sandbox {sandbox!r}: only a run executed inside OpenShell is an eval; pass --demo to score it anyway')
    judged = judged or {}
    try:
        run_record = json.loads((run / 'answers' / 'run.json').read_text())
    except (OSError, ValueError):
        run_record = {}
    reported_arms = run_record.get('arms') if isinstance(run_record.get('arms'), dict) else {}
    # the configured arms (RUN-meta.json) label the run; the agent's report of what produced evidence is kept beside them
    meta_arms = (meta or {}).get('arms') if isinstance((meta or {}).get('arms'), dict) else None
    arms = meta_arms if meta_arms else reported_arms
    backends = run_record.get('backends')
    try:
        seed = json.loads((run / 'manifest.json').read_text()).get('seed')
    except (OSError, ValueError, AttributeError):
        seed = None
    if seed is None:
        seed = gold.get('seed')

    results, episodes, urgent = {}, [], None
    for t in tasks():
        ans, reason = read_answer(run / 'answers' / f"{t['id']}.json")
        entry = {'status': None, 'measures': t['measures'], 'gated': bool(t.get('gated')), 'detail': {}}
        results[t['id']] = entry
        if ans is None:
            entry.update(status='missing', detail={'reason': reason})
            continue
        answer = ans.get('answer')
        if t['id'] == URGENT_TASK and isinstance(answer, list) and 'urgent' in gold:
            urgent = urgent_metrics(answer, gold['urgent'])
        if ans.get('blocked'):
            entry.update(status='blocked', detail={'reason': ans.get('blocked')})
            continue
        if t['grading']['mode'] == 'rubric':
            verdict = (judged.get(t['id']) or {}).get('verdict') if isinstance(judged.get(t['id']), dict) else None
            entry['status'] = verdict if verdict in ('pass', 'fail', 'blocked') else 'unjudged'
            if verdict and entry['status'] == 'unjudged':
                entry['detail'] = {'reason': f'unknown verdict {verdict!r}'}
            elif verdict:
                entry['detail'] = {k: v for k, v in judged[t['id']].items() if k != 'verdict'}
            episodes.append({'id': t['id'], 'question': t['question'], 'rubric': t['grading']['rubric'],
                             'reference': gold['rubric_reference'].get(t['id']), 'as_of': gold.get('as_of'),
                             'answer': answer, 'evidence': ans.get('evidence'),
                             'answer_file': {k: v for k, v in ans.items() if k not in ('answer', 'evidence')}})
            continue
        if t['id'] not in gold['answers']:
            entry.update(status='ungraded', detail={'reason': 'no gold answer for this task'})
            continue
        passed, detail = check({**t, 'expected': gold['answers'][t['id']]}, answer)
        entry.update(status='pass' if passed else 'fail', detail=detail)

    count = lambda s: sum(r['status'] == s for r in results.values())
    evidence_result = None
    if evidence:
        evidence_result = load_module('cyber_check_evidence', KIT / 'check_evidence.py').check(run)
    audit = None
    if (KIT / 'sandbox_audit.py').is_file():
        try:
            audit = load_module('cyber_sandbox_audit', KIT / 'sandbox_audit.py').audit(run, demo=demo)
        except Exception as exc:  # the audit module is still being written; its failure must not hide the grades
            audit = {'error': f'{type(exc).__name__}: {exc}'}
            print(f'sandbox audit failed: {audit["error"]}', file=sys.stderr)
    void = bool(isinstance(audit, dict) and audit.get('void'))
    eff = efficiency(run)
    summary = {'run': run.name, 'seed': seed, 'arms': arms, 'arm': arm_string(arms), 'reported_arms': reported_arms, 'backends': backends, 'sandbox': sandbox,
               'judge_model': judge_model, 'tasks': results,
               'accuracy': {'pass': count('pass'), 'graded': count('pass') + count('fail')},
               'blocked': count('blocked'), 'missing': count('missing'), 'unjudged': count('unjudged'), 'ungraded': count('ungraded'),
               'urgent_metrics': urgent,
               'evidence_completeness': evidence_result['evidence_completeness'] if evidence_result else None,
               'evidence': evidence_result, 'audit': audit, 'void': void, 'efficiency': eff}

    base = {'arm': summary['arm'], 'seed': seed, 'run': run.name}
    rows = []
    for t in tasks():
        r = results[t['id']]
        row = {**base, 'unit': t['id']}
        if r['status'] in ('pass', 'fail'):
            row['correct'] = int(r['status'] == 'pass')
        row.update(status=r['status'], kind=t['measures'][0] if t['measures'] else 'none', gated=bool(t.get('gated')), void=void)
        rows.append(row)
    if eff:
        rows += [{**base, 'metric': k, 'value': eff[k], 'void': void} for k in EFFICIENCY]
    rows.append({**base, 'summary': True, 'void': void,
                 'urgent_precision': urgent['precision'] if urgent else None, 'urgent_recall': urgent['recall'] if urgent else None,
                 'urgent_fp_rate': urgent['fp_rate'] if urgent else None, 'urgent_missed': urgent['missed'] if urgent else None,
                 'evidence_completeness': summary['evidence_completeness'],
                 'switched_off_but_used': (audit or {}).get('switched_off_but_used') if isinstance(audit, dict) else None})
    return summary, episodes, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('gold', type=Path, help='gold.json from reference.py, or the OUT-truth directory / truth.json')
    ap.add_argument('out', type=Path)
    ap.add_argument('--judgments', type=Path, help='{task_id: {"verdict": "pass|fail|blocked", ...}} from the judge')
    ap.add_argument('--judge-model', help='the judge model identity, recorded in the summary (OD-01: not an arm model)')
    ap.add_argument('--demo', action='store_true', help='score a run without a sandbox record, or with sandbox none, as a demo')
    ap.add_argument('--evidence', action='store_true', help='run check_evidence.py on the run and record evidence completeness')
    a = ap.parse_args()
    if a.out.exists():
        ap.error(f'{a.out} exists; choose a fresh OUT_DIR')
    if not (a.run / 'answers').is_dir():
        ap.error(f'{a.run} has no answers/ directory')
    try:
        gold = load_gold(a.gold)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    judged = json.loads(a.judgments.read_text()) if a.judgments else {}
    try:
        summary, episodes, rows = grade(a.run, gold, judged, a.judge_model, a.evidence, a.demo)
    except PermissionError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 3
    a.out.mkdir(parents=True)
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if episodes:
        (a.out / 'judge-episodes.json').write_text(json.dumps(episodes, indent=2) + '\n')
    with (a.out / 'rows.jsonl').open('w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    print(json.dumps({k: summary[k] for k in ('run', 'seed', 'arm', 'sandbox', 'accuracy', 'blocked', 'missing', 'unjudged',
                                               'urgent_metrics', 'evidence_completeness', 'void')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
