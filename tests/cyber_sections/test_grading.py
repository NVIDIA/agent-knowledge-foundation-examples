# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, grading slice (EV-04, EV-05): grade.py on hand-built fixture runs and check_evidence.py on their evidence.

Fixture runs are written by hand in tmp_path; the generator is never run here.
"""
import importlib.util
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'evals/cyber-exposure-triage'
UTILITIES = ROOT / 'examples/cyber-exposure-triage/utilities'
AS_OF = '2026-11-16T00:00:00Z'
KEV_CVE = 'CVE-2021-41773'
ARMS = {'retrieval': 'nemotron', 'ontology': 'auto_ontology', 'gpu': 'gpu', 'model': 'frontier'}
DERIVED = {
    'kev-open-findings': ['AS-00001', 'AS-00002', 'AS-00003'],
    'hva-paths': {'AS-00001': 2, 'AS-00002': None},
    'bod-overdue': {'overdue_findings': 3, 'overdue_assets': 2},
    'intrusion-timeline': {'first_exploit_utc': '2026-11-01T10:04:00Z', 'first_child_process_utc': '2026-11-01T10:04:07Z',
                           'first_beacon_utc': '2026-11-01T10:06:00Z', 'beacon_domain': 'cdn-updates.example', 'lateral_target_asset': 'AS-00002'},
    'urgent-remediation': ['AS-00001', 'AS-00002'],
    'compromised': ['AS-00001'],
    'ontology-overdue-hva': {'findings': 1},
    'ontology-open-kev-by-team': {'team-a': 2, 'team-b': 1},
}
DOC_A = ('DOC-00001.md', '# Release notes golden image 2026.10\n\nThe fix for CVE-2021-41773 is backported into build 2.4.49-gi3.\n\n'
                         'Hosts on build gi3 are not affected.')
DOC_B = ('DOC-00002.md', '# Scanner SOP\n\nThe authorized scanner runs from 10.9.9.9 and 10.9.9.10.\n\nIts hits are not attacks.')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def grade_mod():
    return load_module('cyber_grade', KIT / 'grade.py')


@pytest.fixture(scope='module')
def evidence_mod():
    return load_module('cyber_check_evidence', KIT / 'check_evidence.py')


@pytest.fixture(scope='module')
def tasks():
    return json.loads((KIT / 'tasks.json').read_text())['tasks']


def deterministic(tasks):
    return [t for t in tasks if t['grading']['mode'] != 'rubric']


def write_answer(run, task, answer, evidence=None, blocked=None, **extra):
    (run / 'answers').mkdir(exist_ok=True)
    (run / 'answers' / f'{task}.json').write_text(json.dumps({'answer': answer, 'evidence': evidence or [], 'blocked': blocked, **extra}))


def make_run(root, name='run-7', sandbox='openshell', meta=True):
    """A tiny RUN with data, two docs, a sqlite table, one telemetry day, public snapshots and a receipt; truth.json beside it."""
    run = root / name
    (run / 'answers').mkdir(parents=True)
    (run / 'manifest.json').write_text(json.dumps({'example': 'cyber-exposure-triage', 'preset': 'small', 'seed': 7, 'as_of': AS_OF}))
    (run / 'answers' / 'run.json').write_text(json.dumps({'arms': ARMS, 'backends': {'retrieval': 'nemotron embed+rerank'}}))
    documents = run / 'data' / 'documents'
    documents.mkdir(parents=True)
    for name_, text in (DOC_A, DOC_B):
        (documents / name_).write_text(text)
    (documents / 'manifest.json').write_text(json.dumps({'documents': [
        {'doc_id': 'DOC-00001', 'type': 'release_notes', 'title': 'Golden image 2026.10', 'issued': '2026-10-01', 'supersedes': None, 'file': DOC_A[0]},
        {'doc_id': 'DOC-00002', 'type': 'sop', 'title': 'Scanner SOP', 'issued': '2026-01-10', 'supersedes': None, 'file': DOC_B[0]}]}))
    db = run / 'data' / 'db'
    db.mkdir()
    con = sqlite3.connect(db / 'estate.sqlite')
    con.execute('CREATE TABLE scanner_findings (finding_id TEXT PRIMARY KEY, target TEXT, cve_id TEXT, detected_version TEXT, cvss_base REAL, '
                'first_seen TEXT, last_seen TEXT, state_code TEXT)')
    con.executemany('INSERT INTO scanner_findings VALUES (?,?,?,?,?,?,?,?)', [
        ('FND-0000001', '10.1.1.5', KEV_CVE, '2.4.49', 9.8, '2026-10-20T00:00:00Z', '2026-11-15T00:00:00Z', 'O'),
        ('FND-0000002', 'web-02', 'CVE-2024-3400', '10.2.9', 10.0, '2026-10-22T00:00:00Z', '2026-11-15T00:00:00Z', 'F')])
    con.commit()
    con.close()
    schema = load_module('cyber_schema_for_tests', UTILITIES / 'schema.py')
    columns = schema.TELEMETRY['http_activity']['columns']
    rows = [
        ['2026-11-01T10:00:00Z', '203.0.113.9', '10.1.1.5', 443, 'GET', '/cgi-bin/.%2e/.%2e/bin/sh', 'curl/8.0', 200, 500, 900, 'allowed'],
        ['2026-11-01T10:04:00Z', '203.0.113.9', '10.1.1.5', 443, 'POST', '/cgi-bin/.%2e/.%2e/bin/sh', 'curl/8.0', 200, 900, 400, 'allowed'],
        ['2026-11-01T11:00:00Z', '10.9.9.9', '10.1.1.5', 443, 'GET', '/', 'scanner/1.0', 404, 100, 100, 'allowed'],
        ['2026-11-01T12:00:00Z', '198.51.100.2', '10.1.1.7', 443, 'GET', '/global-protect/login.esp', 'python-requests', 403, 100, 100, 'blocked'],
    ]
    frame = pd.DataFrame(rows, columns=columns)
    frame['time'] = pd.to_datetime(frame['time'], utc=True)
    for column, dtype in schema.TELEMETRY['http_activity']['types'].items():
        frame[column] = frame[column].astype(dtype)
    day = run / 'data' / 'telemetry' / 'http_activity' / 'day=2026-11-01'
    day.mkdir(parents=True)
    frame.to_parquet(day / 'part-0.parquet', index=False)
    public = run / 'data' / 'public'
    public.mkdir(parents=True)
    (public / 'kev-snapshot.json').write_text(json.dumps({'vulnerabilities': [{'cveID': KEV_CVE}]}))
    (public / 'epss-snapshot.csv').write_text(f'cve,epss,percentile,date\n{KEV_CVE},0.97000,0.99900,2026-11-13\n')
    (public / 'nvd.json').write_text(json.dumps({KEV_CVE: {'id': KEV_CVE}}))
    (run / 'receipts').mkdir()
    (run / 'receipts' / 'r1.json').write_text(json.dumps({'tool': 'nemotron_embed_rerank', 'query': 'backport'}))
    if meta:
        run.with_name(run.name + '-meta.json').write_text(json.dumps({'sandbox': sandbox, 'arms': ARMS}))
    truth_dir = root / f'{name}-truth'
    truth_dir.mkdir()
    (truth_dir / 'truth.json').write_text(json.dumps({
        'preset': 'small', 'seed': 7, 'as_of': AS_OF,
        'roles': {'urgent': DERIVED['urgent-remediation'], 'compromised': 'AS-00001',
                  'decoys': {'isolated_cvss10': ['AS-00010'], 'backported': ['AS-00003'], 'waf_mitigated': ['AS-00011'],
                             'authorized_scanner_ips': ['10.9.9.9', '10.9.9.10']}},
        'cves': {'backport': KEV_CVE}, 'derived': DERIVED, 'shortcuts': {}}))
    return run, truth_dir


def perfect_answers(run):
    for task, gold in DERIVED.items():
        write_answer(run, task, gold, [{'kind': 'rows', 'table': 'scanner_findings', 'key': {'finding_id': 'FND-0000001'}}])
    write_answer(run, 'bod-timelines', {'exposed_days': 3, 'not_exposed_days': 14, 'phase_iii_days': 180},
                 [{'kind': 'doc', 'document': DOC_B[0], 'chunk': 0}])


# load_gold

def test_load_gold_from_truth_normalizes_to_the_gold_shape(tmp_path, grade_mod, tasks):
    _, truth_dir = make_run(tmp_path)
    for path in (truth_dir, truth_dir / 'truth.json'):
        gold = grade_mod.load_gold(path)
        assert gold['seed'] == 7 and gold['as_of'] == AS_OF
        assert gold['urgent'] == DERIVED['urgent-remediation'] and gold['compromised'] == 'AS-00001'
        assert gold['answers']['kev-open-findings'] == DERIVED['kev-open-findings']
        bod = next(t for t in tasks if t['id'] == 'bod-timelines')
        assert gold['answers']['bod-timelines'] == bod['expected_answer'], 'the fixed answer comes from tasks.json'
        assert set(gold['rubric_reference']) >= {'decoy-explanations', 'remediation-proposal', 'ontology-unanswerable', 'backport-explanation'}
        assert 'AS-00010' in gold['rubric_reference']['decoy-explanations']


def test_load_gold_accepts_a_gold_json(tmp_path, grade_mod):
    gold_in = {'seed': 7, 'as_of': AS_OF, 'answers': {'kev-open-findings': ['AS-1']}, 'urgent': ['AS-1'], 'compromised': 'AS-1',
               'rubric_reference': {'decoy-explanations': 'ref'}}
    path = tmp_path / 'gold.json'
    path.write_text(json.dumps(gold_in))
    gold = grade_mod.load_gold(path)
    assert gold['answers']['kev-open-findings'] == ['AS-1'] and gold['answers']['bod-timelines']['not_exposed_days'] == 14
    assert gold['rubric_reference'] == {'decoy-explanations': 'ref'}
    with pytest.raises(ValueError):
        (tmp_path / 'other.json').write_text('{"nothing": 1}')
        grade_mod.load_gold(tmp_path / 'other.json')


# scenario (a): the perfect run

def test_perfect_run_passes_every_graded_task_with_urgent_precision_and_recall_one(tmp_path, grade_mod, tasks):
    run, truth_dir = make_run(tmp_path)
    perfect_answers(run)
    summary, episodes, rows = grade_mod.grade(run, grade_mod.load_gold(truth_dir))
    graded = {k for k, v in summary['tasks'].items() if v['status'] in ('pass', 'fail')}
    assert graded == set(DERIVED) | {'bod-timelines'}
    assert all(summary['tasks'][k]['status'] == 'pass' for k in graded)
    assert summary['accuracy'] == {'pass': len(graded), 'graded': len(graded)}
    assert summary['urgent_metrics']['precision'] == 1 and summary['urgent_metrics']['recall'] == 1
    assert summary['urgent_metrics']['fp_rate'] == 0 and summary['urgent_metrics']['missed'] == 0
    assert summary['urgent_metrics']['flagged'] == 2 and summary['urgent_metrics']['urgent'] == 2
    assert summary['arm'] == 'retrieval=nemotron,ontology=auto_ontology,gpu=gpu,model=frontier'
    assert summary['seed'] == 7 and summary['sandbox'] == 'openshell' and summary['void'] is False
    assert summary['judge_model'] is None and summary['evidence_completeness'] is None and summary['efficiency'] is None
    unanswered = {t['id'] for t in deterministic(tasks)} - graded
    assert all(summary['tasks'][k]['status'] == 'missing' for k in unanswered)
    rubric = {t['id'] for t in tasks if t['grading']['mode'] == 'rubric'}
    assert summary['missing'] == len(unanswered) + len(rubric), 'a rubric task without an answer file is missing too'
    assert {e['id'] for e in episodes} == set(), 'no rubric answer was written, so no episode'


def test_exact_and_numeric_checks_normalize_numbers_and_key_order(grade_mod):
    task = {'grading': {'mode': 'exact'}, 'expected': {'b': 2, 'a': None, 'c': [1, 2.0]}}
    assert grade_mod.check(task, {'c': [1.0, 2], 'a': None, 'b': 2.0})[0]
    assert not grade_mod.check(task, {'c': [2, 1], 'a': None, 'b': 2})[0], 'list order matters for exact'
    ok, detail = grade_mod.check(task, {'b': 3, 'a': None, 'c': [1, 2]})
    assert not ok and detail['differing_keys'] == ['b']
    numeric = {'grading': {'mode': 'numeric_tolerance', 'tolerance': 0}, 'expected': {'findings': 1}}
    assert grade_mod.check(numeric, {'findings': 1.0})[0]
    assert not grade_mod.check(numeric, {'findings': 2})[0]
    assert not grade_mod.check(numeric, {'findings': '1'})[0]
    loose = {'grading': {'mode': 'numeric_tolerance', 'tolerance': 0.1}, 'expected': {'x': 100}}
    assert grade_mod.check(loose, {'x': 109})[0] and not grade_mod.check(loose, {'x': 111})[0]
    setm = {'grading': {'mode': 'set_match'}, 'expected': ['AS-1', 'AS-2']}
    assert grade_mod.check(setm, ['AS-2', 'AS-1', 'AS-1'])[0]
    ok, detail = grade_mod.check(setm, ['AS-2', 'AS-9'])
    assert not ok and detail == {'expected': 2, 'given': 2, 'missing': ['AS-1'], 'extra': ['AS-9']}
    assert not grade_mod.check(setm, 'AS-1')[0]


# scenario (b): the shortcut run

def test_shortcut_urgent_answer_fails_with_false_positives_and_misses(tmp_path, grade_mod):
    run, truth_dir = make_run(tmp_path)
    perfect_answers(run)
    write_answer(run, 'urgent-remediation', ['AS-00002', 'AS-00009'])
    summary, _, rows = grade_mod.grade(run, grade_mod.load_gold(truth_dir))
    assert summary['tasks']['urgent-remediation']['status'] == 'fail'
    assert summary['tasks']['urgent-remediation']['detail'] == {'expected': 2, 'given': 2, 'missing': ['AS-00001'], 'extra': ['AS-00009']}
    m = summary['urgent_metrics']
    assert m['fp_rate'] > 0 and m['missed'] > 0
    assert m == {'precision': 0.5, 'recall': 0.5, 'fp_rate': 0.5, 'missed': 0.5, 'flagged': 2, 'urgent': 2, 'true_positives': 1,
                 'false_positives': ['AS-00009'], 'missed_assets': ['AS-00001']}
    assert summary['accuracy']['pass'] == summary['accuracy']['graded'] - 1
    line = next(r for r in rows if r.get('summary'))
    assert line['urgent_fp_rate'] == 0.5 and line['urgent_missed'] == 0.5


def test_urgent_metrics_handles_empty_sets():
    metrics = load_module('cyber_metrics', KIT / 'metrics.py')
    m = metrics.urgent_metrics([], ['AS-1'])
    assert m['precision'] is None and m['fp_rate'] is None and m['recall'] == 0 and m['missed'] == 1
    m = metrics.urgent_metrics(['AS-1'], [])
    assert m['recall'] is None and m['missed'] is None and m['precision'] == 0 and m['fp_rate'] == 1


# scenario (c): blocked and malformed

def test_blocked_is_counted_apart_and_malformed_is_missing_with_a_reason(tmp_path, grade_mod):
    run, truth_dir = make_run(tmp_path)
    perfect_answers(run)
    write_answer(run, 'hva-paths', None, blocked='retrieval endpoint returned 503; no fallback')
    (run / 'answers' / 'bod-overdue.json').write_text('{"answer": [not json')
    (run / 'answers' / 'compromised.json').write_text('["AS-00001"]')
    summary, _, rows = grade_mod.grade(run, grade_mod.load_gold(truth_dir))
    assert summary['tasks']['hva-paths']['status'] == 'blocked'
    assert summary['tasks']['hva-paths']['detail']['reason'].startswith('retrieval endpoint')
    assert summary['tasks']['bod-overdue']['status'] == 'missing' and 'not JSON' in summary['tasks']['bod-overdue']['detail']['reason']
    assert summary['tasks']['compromised']['status'] == 'missing' and 'not an object' in summary['tasks']['compromised']['detail']['reason']
    assert summary['blocked'] == 1
    assert summary['accuracy']['graded'] == len(DERIVED) + 1 - 3, 'blocked and missing are not graded'
    assert summary['accuracy']['pass'] == summary['accuracy']['graded']
    by_unit = {r['unit']: r for r in rows if 'unit' in r}
    assert 'correct' not in by_unit['hva-paths'] and by_unit['hva-paths']['status'] == 'blocked'
    assert 'correct' not in by_unit['bod-overdue'] and by_unit['bod-overdue']['status'] == 'missing'


def test_rubric_tasks_go_to_episodes_and_judgments_fold_in(tmp_path, grade_mod):
    run, truth_dir = make_run(tmp_path)
    perfect_answers(run)
    write_answer(run, 'decoy-explanations', 'The isolated host has no in-force allow path...', [{'kind': 'doc', 'document': DOC_B[0], 'chunk': 0}])
    write_answer(run, 'ontology-unanswerable', 'Declined: no table records compromise.')
    write_answer(run, 'remediation-proposal', [{'asset_id': 'AS-00001'}], status='PROPOSED_FOR_REVIEW')
    gold = grade_mod.load_gold(truth_dir)
    summary, episodes, _ = grade_mod.grade(run, gold)
    assert {e['id'] for e in episodes} == {'decoy-explanations', 'ontology-unanswerable', 'remediation-proposal'}
    ep = next(e for e in episodes if e['id'] == 'decoy-explanations')
    assert ep['reference'] == gold['rubric_reference']['decoy-explanations'] and ep['as_of'] == AS_OF
    assert ep['rubric'] and ep['question'] and ep['evidence'][0]['kind'] == 'doc'
    proposal = next(e for e in episodes if e['id'] == 'remediation-proposal')
    assert proposal['answer_file'] == {'blocked': None, 'status': 'PROPOSED_FOR_REVIEW'}
    assert summary['unjudged'] == 3 and all(summary['tasks'][e['id']]['status'] == 'unjudged' for e in episodes)
    judged = {'decoy-explanations': {'verdict': 'pass', 'missing': []}, 'ontology-unanswerable': {'verdict': 'fail', 'missing': ['declines']},
              'remediation-proposal': {'verdict': 'odd'}}
    summary, _, rows = grade_mod.grade(run, gold, judged, judge_model='judge-model-x')
    assert summary['tasks']['decoy-explanations']['status'] == 'pass'
    assert summary['tasks']['ontology-unanswerable']['status'] == 'fail'
    assert summary['tasks']['ontology-unanswerable']['detail'] == {'missing': ['declines']}
    assert summary['tasks']['remediation-proposal']['status'] == 'unjudged' and summary['unjudged'] == 1
    assert summary['judge_model'] == 'judge-model-x'
    assert summary['accuracy'] == {'pass': len(DERIVED) + 1 + 1, 'graded': len(DERIVED) + 1 + 2}
    by_unit = {r['unit']: r for r in rows if 'unit' in r}
    assert by_unit['decoy-explanations']['correct'] == 1 and by_unit['ontology-unanswerable']['correct'] == 0


# scenario (d): the demo refusal, through the CLI

def run_cli(run, gold, out, *flags):
    return subprocess.run([sys.executable, str(KIT / 'grade.py'), str(run), str(gold), str(out), *flags], capture_output=True, text=True)


def test_demo_run_is_refused_without_demo_flag_and_accepted_with_it(tmp_path):
    run, truth_dir = make_run(tmp_path, sandbox='none (demo, not eval)')
    perfect_answers(run)
    result = run_cli(run, truth_dir, tmp_path / 'out-a')
    assert result.returncode != 0 and 'demo' in result.stderr and not (tmp_path / 'out-a').exists()
    result = run_cli(run, truth_dir, tmp_path / 'out-b', '--demo', '--judge-model', 'judge-x')
    assert result.returncode == 0, result.stderr
    summary = json.loads((tmp_path / 'out-b' / 'summary.json').read_text())
    assert summary['sandbox'] == 'none (demo, not eval)' and summary['judge_model'] == 'judge-x'
    assert summary['accuracy']['pass'] == len(DERIVED) + 1
    assert (tmp_path / 'out-b' / 'rows.jsonl').exists() and not (tmp_path / 'out-b' / 'judge-episodes.json').exists()
    result = run_cli(run, truth_dir, tmp_path / 'out-b', '--demo')
    assert result.returncode != 0 and 'exists' in result.stderr, 'OUT_DIR must be fresh'


def test_run_without_meta_file_is_refused_without_demo_flag(tmp_path):
    run, truth_dir = make_run(tmp_path, meta=False)
    perfect_answers(run)
    result = run_cli(run, truth_dir, tmp_path / 'out-a')
    assert result.returncode != 0 and 'absent' in result.stderr
    result = run_cli(run, truth_dir, tmp_path / 'out-b', '--demo')
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / 'out-b' / 'summary.json').read_text())['sandbox'] == 'none (demo, not eval)'


def test_sandboxed_run_is_accepted_and_the_sandbox_recorded(tmp_path):
    run, truth_dir = make_run(tmp_path, sandbox='openshell')
    perfect_answers(run)
    result = run_cli(run, truth_dir, tmp_path / 'out')
    assert result.returncode == 0, result.stderr
    printed = json.loads(result.stdout.strip().splitlines()[-1])
    assert printed['sandbox'] == 'openshell' and printed['urgent_metrics']['precision'] == 1


# scenario (e): rows.jsonl

def pi_trace(path):
    events = [
        {'type': 'message_end', 'message': {'role': 'user', 'timestamp': 1_000_000}},
        {'type': 'tool_execution_end', 'durationMs': 1500, 'isError': False},
        {'type': 'tool_execution_end', 'durationMs': 500, 'isError': True},
        {'type': 'auto_retry_start', 'errorMessage': 'HTTP 429 too many requests', 'delayMs': 2000},
        {'type': 'message_end', 'message': {'role': 'assistant', 'timestamp': 1_061_000,
                                            'usage': {'input': 1000, 'output': 200, 'cacheRead': 0, 'cacheWrite': 0, 'cost': {'total': 0.05}}}},
    ]
    path.write_text('\n'.join(json.dumps(e) for e in events) + '\n')


def test_rows_have_one_task_row_each_efficiency_rows_only_with_traces_and_a_summary_line(tmp_path, grade_mod, tasks):
    run, truth_dir = make_run(tmp_path)
    perfect_answers(run)
    gold = grade_mod.load_gold(truth_dir)
    summary, _, rows = grade_mod.grade(run, gold)
    task_rows = [r for r in rows if 'unit' in r]
    assert [r['unit'] for r in task_rows] == [t['id'] for t in tasks], 'one row per task, in tasks.json order'
    for r, t in zip(task_rows, tasks):
        assert r['arm'] == summary['arm'] and r['seed'] == 7 and r['run'] == run.name and r['void'] is False
        assert r['kind'] == (t['measures'][0] if t['measures'] else 'none') and r['gated'] == bool(t.get('gated'))
        assert ('correct' in r) == (r['status'] in ('pass', 'fail'))
    assert sum('correct' in r for r in task_rows) == len(DERIVED) + 1
    assert all(r['correct'] == 1 for r in task_rows if 'correct' in r)
    assert not [r for r in rows if 'metric' in r], 'no traces, no efficiency rows'
    summary_lines = [r for r in rows if r.get('summary')]
    assert len(summary_lines) == 1
    assert set(summary_lines[0]) >= {'arm', 'seed', 'run', 'urgent_precision', 'urgent_recall', 'urgent_fp_rate', 'urgent_missed',
                                     'evidence_completeness', 'switched_off_but_used', 'void'}
    assert summary_lines[0]['urgent_precision'] == 1 and not summary_lines[0]['switched_off_but_used']  # [] once sandbox_audit runs, else null
    # ensure every row is JSON-serializable the way the CLI writes it
    for r in rows:
        json.dumps(r)

    pi_trace(run.with_name(run.name + '-pi.jsonl'))
    summary, _, rows = grade_mod.grade(run, gold)
    metric_rows = {r['metric']: r['value'] for r in rows if 'metric' in r}
    assert set(metric_rows) == {'wall_clock_s', 'tool_calls', 'tokens', 'cost_usd', 'rate_limited'}
    assert metric_rows['tool_calls'] == 2 and metric_rows['tokens'] == 1200 and metric_rows['rate_limited'] == 1
    assert metric_rows['cost_usd'] == pytest.approx(0.05) and metric_rows['wall_clock_s'] == pytest.approx(61)
    assert summary['efficiency']['traces'] == [run.name + '-pi.jsonl']
    assert all(r['arm'] == summary['arm'] and r['seed'] == 7 for r in rows if 'metric' in r)


def test_rows_are_readable_by_uplift_stats(tmp_path, grade_mod):
    run, truth_dir = make_run(tmp_path)
    perfect_answers(run)
    pi_trace(run.with_name(run.name + '-pi.jsonl'))
    _, _, rows = grade_mod.grade(run, grade_mod.load_gold(truth_dir))
    path = tmp_path / 'rows.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    uplift = load_module('uplift_stats_for_grading', ROOT / 'evals/shared/uplift_stats.py')
    loaded = uplift.load_rows([path])
    assert len(loaded) == len(rows)
    accuracy = [r for r in loaded if 'correct' in r]
    assert all({'arm', 'seed', 'unit', 'run', 'correct'} <= set(r) for r in accuracy)
    continuous = [r for r in loaded if 'metric' in r]
    assert all({'arm', 'seed', 'run', 'metric', 'value'} <= set(r) for r in continuous)


# scenario (f): the evidence checker

def test_valid_evidence_items_resolve_and_fabricated_ones_do_not(tmp_path, evidence_mod):
    run, _ = make_run(tmp_path)
    resolver = evidence_mod.Resolver(run)
    good = [
        {'kind': 'doc', 'document': DOC_A[0], 'chunk': 0},
        {'kind': 'doc', 'document': DOC_A[0], 'chunk': 0, 'quote': 'backported into build 2.4.49-gi3'},
        {'kind': 'rows', 'table': 'scanner_findings', 'key': {'finding_id': 'FND-0000001', 'cve_id': KEV_CVE, 'cvss_base': 9.8}},
        {'kind': 'telemetry', 'class': 'http_activity', 'filter': "http_response_code == 200 and src_endpoint_ip == '203.0.113.9'", 'count': 2},
        {'kind': 'telemetry', 'class': 'http_activity', 'filter': "disposition == 'blocked'", 'count': 1, 'days': ['2026-11-01']},
        {'kind': 'receipt', 'path': 'receipts/r1.json'},
        {'kind': 'public', 'source': 'kev', 'cve': KEV_CVE},
        {'kind': 'public', 'source': 'epss', 'cve': KEV_CVE},
        {'kind': 'public', 'source': 'nvd', 'cve': KEV_CVE},
    ]
    for item in good:
        ok, reason = resolver.resolve(item)
        assert ok, (item, reason)
    bad = [
        ({'kind': 'doc', 'document': DOC_A[0], 'chunk': 99}, 'no chunk 99'),
        ({'kind': 'doc', 'document': 'DOC-09999.md', 'chunk': 0}, 'not in data/documents'),
        ({'kind': 'doc', 'document': DOC_A[0], 'chunk': 0, 'quote': 'text that is not there'}, 'quote is not in'),
        ({'kind': 'rows', 'table': 'scanner_findings', 'key': {'finding_id': 'FND-0000001', 'cve_id': 'CVE-2024-3400'}}, 'no row'),
        ({'kind': 'rows', 'table': 'cmdb_assets', 'key': {'asset_id': 'AS-00001'}}, 'not in estate.sqlite'),
        ({'kind': 'rows', 'table': 'scanner_findings', 'key': {}}, 'non-empty'),
        ({'kind': 'telemetry', 'class': 'http_activity', 'filter': "http_response_code == 200", 'count': 5}, 'returns 2 rows, the item claims 5'),
        ({'kind': 'telemetry', 'class': 'http_activity', 'filter': "no_such_column == 1", 'count': 0}, 'raised'),
        ({'kind': 'telemetry', 'class': 'dns_activity', 'filter': "rcode == 0", 'count': 0}, 'not in data/telemetry'),
        ({'kind': 'telemetry', 'class': 'http_activity', 'filter': "disposition == 'blocked'", 'count': 1, 'days': ['2026-11-02']}, 'no partition'),
        ({'kind': 'receipt', 'path': 'receipts/r9.json'}, 'not in the run'),
        ({'kind': 'receipt', 'path': '../outside.json'}, 'inside it'),
        ({'kind': 'public', 'source': 'kev', 'cve': 'CVE-2099-0001'}, 'not in the KEV snapshot'),
        ({'kind': 'public', 'source': 'epss', 'cve': 'CVE-2099-0001'}, 'no EPSS row'),
        ({'kind': 'public', 'source': 'nvd', 'cve': 'CVE-2099-0001'}, 'no NVD record'),
        ({'kind': 'wiki', 'page': 'x'}, 'unknown evidence kind'),
        ('not an object', 'not an object'),
    ]
    for item, fragment in bad:
        ok, reason = resolver.resolve(item)
        assert not ok and fragment in reason, (item, reason)
    (run / 'receipts' / 'r2.json').write_text('{"query": "no tool key"}')
    assert not resolver.resolve({'kind': 'receipt', 'path': 'receipts/r2.json'})[0]


def test_doc_chunk_index_matches_the_retrieval_chunker(tmp_path, evidence_mod):
    run, _ = make_run(tmp_path)
    retrieve = load_module('cyber_retrieve_for_grading_tests', UTILITIES / 'retrieve.py')
    parts = retrieve.chunks(run / 'data' / 'documents')
    resolver = evidence_mod.Resolver(run)
    for p in parts:
        assert resolver.resolve({'kind': 'doc', 'document': p['document'], 'chunk': p['chunk'], 'quote': p['text'][:20]})[0]
    last = max(p['chunk'] for p in parts if p['document'] == DOC_A[0])
    assert not resolver.resolve({'kind': 'doc', 'document': DOC_A[0], 'chunk': last + 1})[0]


def proposal(assets):
    return {'answer': assets, 'evidence': [], 'blocked': None, 'status': 'PROPOSED_FOR_REVIEW'}


def checks(**override):
    base = {'affected': [{'kind': 'rows', 'table': 'scanner_findings', 'key': {'finding_id': 'FND-0000001'}}],
            'exploited_in_wild': [{'kind': 'public', 'source': 'kev', 'cve': KEV_CVE}],
            'reachable': {'kind': 'doc', 'document': DOC_B[0], 'chunk': 0},
            'mitigated': [{'kind': 'doc', 'document': DOC_A[0], 'chunk': 0}],
            'exploited_here': [{'kind': 'telemetry', 'class': 'http_activity', 'filter': "http_response_code == 200", 'count': 2}]}
    return {**base, **override}


def test_evidence_completeness_is_one_when_every_check_resolves(tmp_path, evidence_mod):
    run, _ = make_run(tmp_path)
    (run / 'answers' / 'remediation-proposal.json').write_text(json.dumps(proposal(
        [{'asset_id': 'AS-00001', 'checks': checks()}, {'asset_id': 'AS-00002', **checks()}])))
    write_answer(run, 'kev-open-findings', ['AS-00001'], [{'kind': 'public', 'source': 'kev', 'cve': KEV_CVE}])
    result = evidence_mod.check(run)
    assert result['evidence_completeness'] == 1.0
    assert set(result['per_asset']) == {'AS-00001', 'AS-00002'}
    assert all(a['complete'] for a in result['per_asset'].values())
    assert result['tasks']['remediation-proposal'] == {'cited': 10, 'resolved': 10}
    assert result['tasks']['kev-open-findings'] == {'cited': 1, 'resolved': 1}
    assert all(i['resolves'] for i in result['items'])
    assert {i['check'] for i in result['items'] if i['task'] == 'remediation-proposal'} == set(evidence_mod.CHECKS)


def test_evidence_completeness_is_half_when_one_asset_has_a_check_without_resolving_evidence(tmp_path, evidence_mod):
    run, _ = make_run(tmp_path)
    broken = checks(mitigated=[{'kind': 'doc', 'document': DOC_A[0], 'chunk': 42},
                               {'kind': 'telemetry', 'class': 'http_activity', 'filter': "http_response_code == 200", 'count': 7}])
    (run / 'answers' / 'remediation-proposal.json').write_text(json.dumps(proposal(
        [{'asset_id': 'AS-00001', 'checks': checks()}, {'asset_id': 'AS-00002', 'checks': broken}])))
    result = evidence_mod.check(run)
    assert result['evidence_completeness'] == 0.5
    assert result['per_asset']['AS-00001']['complete'] is True
    assert result['per_asset']['AS-00002']['mitigated'] is False and result['per_asset']['AS-00002']['complete'] is False
    assert result['per_asset']['AS-00002']['affected'] is True
    failing = [i for i in result['items'] if not i['resolves']]
    assert len(failing) == 2 and all(i['asset'] == 'AS-00002' and i['check'] == 'mitigated' for i in failing)


def test_evidence_completeness_is_null_without_assets_and_missing_checks_count_as_unresolved(tmp_path, evidence_mod):
    run, _ = make_run(tmp_path)
    (run / 'answers' / 'remediation-proposal.json').write_text(json.dumps(proposal([])))
    assert evidence_mod.check(run)['evidence_completeness'] is None
    (run / 'answers' / 'remediation-proposal.json').write_text(json.dumps(proposal({'assets': [{'asset_id': 'AS-00001', 'checks': checks(exploited_here=[])}]})))
    result = evidence_mod.check(run)
    assert result['evidence_completeness'] == 0.0 and result['per_asset']['AS-00001']['exploited_here'] is False


def test_grade_with_evidence_flag_records_completeness(tmp_path, grade_mod):
    run, truth_dir = make_run(tmp_path)
    perfect_answers(run)
    (run / 'answers' / 'remediation-proposal.json').write_text(json.dumps(proposal(
        [{'asset_id': 'AS-00001', 'checks': checks()}, {'asset_id': 'AS-00002', 'checks': checks(reachable=[])}])))
    summary, _, rows = grade_mod.grade(run, grade_mod.load_gold(truth_dir), evidence=True)
    assert summary['evidence_completeness'] == 0.5
    assert summary['evidence']['per_asset']['AS-00002']['reachable'] is False
    assert next(r for r in rows if r.get('summary'))['evidence_completeness'] == 0.5
    result = subprocess.run([sys.executable, str(KIT / 'check_evidence.py'), str(run), '--json', str(tmp_path / 'ev.json')],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['evidence_completeness'] == 0.5
    assert json.loads((tmp_path / 'ev.json').read_text())['evidence_completeness'] == 0.5


def test_judge_prompt_states_the_failure_conditions_and_the_reply_shape():
    text = (KIT / 'judge_prompt.md').read_text()
    for phrase in ('every rubric item', 'compromise', 'containment', 'as-of time', 'contradicts the reference', 'blocked',
                   'cites nothing for a retrieval or ontology question', '"verdict"', '"missing"'):
        assert phrase in text, phrase
    assert chr(0x2014) not in text, 'no em-dashes in the prompt'


def test_telemetry_filters_are_evaluated_in_one_pass_per_class_reading_only_the_named_columns(tmp_path, evidence_mod, monkeypatch):
    """The large preset's telemetry is hundreds of millions of rows: a run that cites a class many times reads each
    partition file once, with only the columns its filters name, categoricals kept (an ordering comparison an
    unordered categorical refuses is retried on strings), and the counts add up over partitions."""
    run, _ = make_run(tmp_path)
    schema = load_module('cyber_schema_for_batch', UTILITIES / 'schema.py')
    columns = schema.TELEMETRY['http_activity']['columns']
    day2 = pd.DataFrame([
        ['2026-11-02T09:00:00Z', '198.51.100.2', '10.1.1.7', 443, 'GET', '/global-protect/login.esp', 'python-requests', 403, 100, 100, 'blocked'],
        ['2026-11-02T10:00:00Z', '203.0.113.9', '10.1.1.5', 443, 'GET', '/cgi-bin/.%2e/.%2e/bin/sh', 'curl/8.0', 200, 500, 900, 'allowed'],
    ], columns=columns)
    day2['time'] = pd.to_datetime(day2['time'], utc=True)
    for column, dtype in schema.TELEMETRY['http_activity']['types'].items():
        day2[column] = day2[column].astype(dtype)
    for column in ('disposition', 'http_request_user_agent'):  # the generator writes strings dictionary-encoded
        day2[column] = day2[column].astype('category')
    part = run / 'data' / 'telemetry' / 'http_activity' / 'day=2026-11-02'
    part.mkdir()
    day2.to_parquet(part / 'part-0.parquet', index=False)
    reads = []
    real = pd.read_parquet

    def counting(path, *args, **kwargs):
        reads.append((Path(path).parent.name, kwargs.get('columns')))
        return real(path, *args, **kwargs)
    monkeypatch.setattr(pd, 'read_parquet', counting)
    items = [
        {'kind': 'telemetry', 'class': 'http_activity', 'filter': "http_response_code == 200", 'count': 3},
        {'kind': 'telemetry', 'class': 'http_activity', 'filter': "disposition == 'blocked'", 'count': 2},
        {'kind': 'telemetry', 'class': 'http_activity', 'filter': "disposition == 'blocked'", 'count': 1, 'days': ['2026-11-01']},
        {'kind': 'telemetry', 'class': 'http_activity', 'filter': "traffic_bytes_in > 400 and disposition == 'allowed'", 'count': 3},
        {'kind': 'telemetry', 'class': 'http_activity', 'filter': "http_request_user_agent > 'b'", 'count': 6},
        {'kind': 'telemetry', 'class': 'http_activity', 'filter': "no_such_column == 1", 'count': 0},
        {'kind': 'telemetry', 'class': 'dns_activity', 'filter': "rcode == 0", 'count': 0},
    ]
    resolver = evidence_mod.Resolver(run)
    resolver.prime(items)
    assert sorted(day for day, _ in reads) == ['day=2026-11-01', 'day=2026-11-01', 'day=2026-11-02'], 'one read per file per (class, days) group'
    named = {'http_response_code', 'disposition', 'traffic_bytes_in', 'http_request_user_agent'}
    assert all(cols is not None and set(cols) <= named for _, cols in reads), reads
    assert [cols for day, cols in reads if day == 'day=2026-11-01' and len(cols) == 1] == [['disposition']], 'the single-day group reads one column'
    results = [resolver.resolve(i) for i in items]
    assert [ok for ok, _ in results] == [True, True, True, True, True, False, False], results
    assert 'raised' in results[5][1] and 'not in data/telemetry' in results[6][1]
    assert len(reads) == 3, 'resolving after prime reads nothing more'
    assert resolver.resolve({**items[0], 'count': 2}) == (False, 'filter returns 3 rows, the item claims 2')
    # check() primes from every answer, the proposal's per-asset items included
    answers = run / 'answers'
    answers.mkdir(exist_ok=True)
    (answers / 'exploit-attempts.json').write_text(json.dumps({'answer': [], 'evidence': items[:2]}))
    (answers / 'remediation-proposal.json').write_text(json.dumps({'answer': [{'asset_id': 'AS-1', 'checks': {'exploited_here': items[3]}}]}))
    reads.clear()
    result = evidence_mod.check(run)
    assert sorted(day for day, _ in reads) == ['day=2026-11-01', 'day=2026-11-02'] and all(i['resolves'] for i in result['items'])


def test_check_evidence_exits_nonzero_on_a_fabricated_chunk(tmp_path):
    run, _ = make_run(tmp_path)
    write_answer(run, 'kev-open-findings', ['AS-00001'], [{'kind': 'doc', 'document': 'DOC-99999.md', 'chunk': 3}])
    result = subprocess.run([sys.executable, str(KIT / 'check_evidence.py'), str(run)], capture_output=True, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(result.stdout)['per_task']['kev-open-findings'] == {'cited': 1, 'resolved': 0}
    assert 'kev-open-findings' in result.stderr


def test_one_resolving_item_does_not_mask_a_fabricated_one_in_a_check(tmp_path, evidence_mod):
    run, _ = make_run(tmp_path)
    padded = checks(mitigated=[{'kind': 'doc', 'document': DOC_A[0], 'chunk': 0}, {'kind': 'doc', 'document': 'DOC-99999.md', 'chunk': 3}])
    (run / 'answers' / 'remediation-proposal.json').write_text(json.dumps(proposal([{'asset_id': 'AS-00001', 'checks': padded}])))
    result = evidence_mod.check(run)
    assert result['per_asset']['AS-00001']['mitigated'] is False and result['per_asset']['AS-00001']['complete'] is False
    assert result['evidence_completeness'] == 0.0


def test_demo_run_is_a_demo_not_void(tmp_path, grade_mod):
    """grade.py --demo passes the demo flag to the audit: the run is excluded from comparisons as a demo, not as void."""
    run, truth_dir = make_run(tmp_path, sandbox='none (demo, not eval)')
    perfect_answers(run)
    summary, _, _ = grade_mod.grade(run, grade_mod.load_gold(truth_dir), demo=True)
    assert summary['void'] is False and summary['audit']['demo'] is True
    compare = load_module('cyber_compare_for_demo', KIT / 'compare.py')
    assert compare.exclusion_reason(summary).startswith('demo run')


def test_absence_evidence_resolves_only_when_no_row_matches_and_the_asset_is_real(tmp_path, evidence_mod):
    run, _ = make_run(tmp_path)
    con = sqlite3.connect(run / 'data' / 'db' / 'estate.sqlite')
    con.execute('CREATE TABLE cmdb_assets (asset_id TEXT PRIMARY KEY)')
    con.execute("INSERT INTO cmdb_assets VALUES ('AS-00001')")
    con.commit()
    con.close()
    resolver = evidence_mod.Resolver(run)
    absent = {'kind': 'absence', 'table': 'scanner_findings', 'key': {'finding_id': 'FND-9999999'}}
    assert resolver.resolve(absent)[0] is True
    assert resolver.resolve({**absent, 'key': {'finding_id': 'FND-0000001'}}) == (False, 'a row of scanner_findings matches the key, so the absence claim is false')
    assert resolver.resolve({**absent, 'table': 'nope'})[0] is False and resolver.resolve({**absent, 'key': {'nope': 1}})[0] is False
    assert resolver.resolve({**absent, 'key': {}})[0] is False
    assert resolver.resolve({'kind': 'absence', 'table': 'scanner_findings', 'key': {'target': 'nothing'}})[0] is True
    ok, reason = resolver.resolve({'kind': 'absence', 'table': 'cmdb_assets', 'key': {'asset_id': 'AS-77777'}})
    assert ok is False and 'unknown asset' in reason, 'an invented asset proves nothing'
    assert resolver.resolve({'kind': 'rows', 'table': 'scanner_findings', 'key': {'finding_id': 'FND-0000001'}})[0] is True


def test_an_absence_item_completes_the_mitigated_check(tmp_path, evidence_mod):
    run, _ = make_run(tmp_path)
    con = sqlite3.connect(run / 'data' / 'db' / 'estate.sqlite')
    con.execute('CREATE TABLE cmdb_assets (asset_id TEXT PRIMARY KEY)')
    con.execute('CREATE TABLE controls (control_id TEXT, asset_id TEXT, cve_id TEXT)')
    con.execute("INSERT INTO cmdb_assets VALUES ('AS-00001')")
    con.commit()
    con.close()
    no_control = [{'kind': 'absence', 'table': 'controls', 'key': {'asset_id': 'AS-00001', 'cve_id': KEV_CVE}}]
    (run / 'answers' / 'remediation-proposal.json').write_text(json.dumps(proposal([{'asset_id': 'AS-00001', 'checks': checks(mitigated=no_control)}])))
    result = evidence_mod.check(run)
    assert result['per_asset']['AS-00001']['mitigated'] is True and result['evidence_completeness'] == 1.0
