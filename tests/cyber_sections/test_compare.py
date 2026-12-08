# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, compare slice (EV-07): arms.json and compare.py on hand-built grade.py outputs.

Fixture summary.json and rows.jsonl files are written by hand in tmp_path in the exact grade.py shape; grade.py itself is not run.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'evals/cyber-exposure-triage'
COMPARE = KIT / 'compare.py'
ARMS_FILE = KIT / 'arms.json'
BASE_ARMS = {'retrieval': 'none', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'frontier'}
SANDBOX = 'openshell 0.3 policy retrieval=none,ontology=schema,gpu=cpu,model=frontier'
DEMO = 'none (demo, not eval)'
URGENT_FULL = {'precision': 1.0, 'recall': 1.0, 'fp_rate': 0.0, 'missed': 0.0, 'flagged': 2, 'urgent': 2, 'true_positives': 2,
               'false_positives': [], 'missed_assets': []}
URGENT_HALF = {'precision': 0.5, 'recall': 1.0, 'fp_rate': 0.5, 'missed': 0.0, 'flagged': 4, 'urgent': 2, 'true_positives': 2,
               'false_positives': ['AS-00009', 'AS-00010'], 'missed_assets': []}
EFFICIENCY_A = {'wall_clock_s': 100.0, 'tool_calls': 40, 'tokens': 1000, 'cost_usd': 0.5, 'rate_limited': 0, 'traces': ['run-a-pi.jsonl']}
EFFICIENCY_C = {'wall_clock_s': 200.0, 'tool_calls': 60, 'tokens': 3000, 'cost_usd': 1.5, 'rate_limited': 1, 'traces': ['run-c-pi.jsonl']}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def compare_mod():
    return load_module('cyber_compare', COMPARE)


@pytest.fixture(scope='module')
def tasks():
    return json.loads((KIT / 'tasks.json').read_text())['tasks']


@pytest.fixture(scope='module')
def arms():
    return json.loads(ARMS_FILE.read_text())


def arm_string(arms):
    return ','.join(f'{k}={arms[k]}' for k in ('retrieval', 'ontology', 'gpu', 'model'))


def task_entries(tasks, overrides):
    """grade.py 'tasks': deterministic tasks pass, rubric tasks are unjudged, unless overridden."""
    entries = {}
    for t in tasks:
        status = overrides.get(t['id'], 'unjudged' if t['grading']['mode'] == 'rubric' else 'pass')
        entries[t['id']] = {'status': status, 'measures': t['measures'], 'gated': bool(t.get('gated')), 'detail': {}}
    return entries


def write_run(root, name, seed, arms, tasks, overrides, urgent, *, sandbox=SANDBOX, switched_off=(), efficiency=None, evidence=None):
    """One grade.py OUT_DIR (summary.json and rows.jsonl) in the exact grade.py shape."""
    entries = task_entries(tasks, overrides)
    count = lambda s: sum(e['status'] == s for e in entries.values())
    void = bool(switched_off)
    audit = {'switched_off_but_used': list(switched_off), 'void': void, 'denials': [{'component': c} for c in switched_off],
             'sandbox': sandbox}
    summary = {
        'run': name, 'seed': seed, 'arms': arms, 'arm': arm_string(arms),
        'backends': {'model': 'claude-opus-5-5', 'retrieval': arms['retrieval']}, 'sandbox': sandbox, 'judge_model': None,
        'tasks': entries,
        'accuracy': {'pass': count('pass'), 'graded': count('pass') + count('fail')},
        'blocked': count('blocked'), 'missing': count('missing'), 'unjudged': count('unjudged'), 'ungraded': count('ungraded'),
        'urgent_metrics': urgent, 'evidence_completeness': evidence,
        'evidence': None if evidence is None else {'evidence_completeness': evidence}, 'audit': audit, 'void': void, 'efficiency': efficiency,
    }
    base = {'arm': summary['arm'], 'seed': seed, 'run': name}
    rows = []
    for t in tasks:
        e = entries[t['id']]
        row = {**base, 'unit': t['id']}
        if e['status'] in ('pass', 'fail'):
            row['correct'] = int(e['status'] == 'pass')
        row.update(status=e['status'], kind=t['measures'][0] if t['measures'] else 'none', gated=e['gated'], void=void)
        rows.append(row)
    if efficiency:
        rows += [{**base, 'metric': k, 'value': efficiency[k], 'void': void} for k in ('wall_clock_s', 'tool_calls', 'tokens', 'cost_usd', 'rate_limited')]
    rows.append({**base, 'summary': True, 'void': void, 'urgent_precision': urgent['precision'], 'urgent_recall': urgent['recall'],
                 'urgent_fp_rate': urgent['fp_rate'], 'urgent_missed': urgent['missed'], 'evidence_completeness': evidence,
                 'switched_off_but_used': list(switched_off)})
    out = root / name
    out.mkdir()
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return out


@pytest.fixture(scope='module')
def runs(tmp_path_factory, tasks):
    """Five graded runs: two valid with retrieval none and nemotron on seed 7, one valid nemotron on seed 11, one void, one demo."""
    root = tmp_path_factory.mktemp('graded')
    nemotron = {**BASE_ARMS, 'retrieval': 'nemotron'}
    return {
        'a': write_run(root, 'run-a', 7, BASE_ARMS, tasks, {'mitigated': 'fail'}, URGENT_FULL, efficiency=EFFICIENCY_A, evidence=0.8),
        'b': write_run(root, 'run-b', 7, nemotron, tasks, {'bod-overdue': 'fail'}, URGENT_HALF, evidence=0.6),
        'c': write_run(root, 'run-c', 11, nemotron, tasks, {'internet-reachable': 'blocked'}, URGENT_FULL, efficiency=EFFICIENCY_C),
        'v': write_run(root, 'run-v', 11, BASE_ARMS, tasks, {}, URGENT_FULL, switched_off=('retrieval',)),
        'd': write_run(root, 'run-d', 7, nemotron, tasks, {}, URGENT_FULL, sandbox=DEMO),
    }


@pytest.fixture(scope='module')
def report(compare_mod, runs):
    return compare_mod.compare([(str(d), json.loads((d / 'summary.json').read_text())) for d in runs.values()])


def retrieval_tasks(tasks):
    return [t for t in tasks if set(t['measures']) & {'retrieval', 'all'}]


def test_void_and_demo_runs_are_excluded_and_listed(report):
    excluded = {e['run']: e['reason'] for e in report['excluded']}
    assert set(excluded) == {'run-v', 'run-d'}
    assert 'void' in excluded['run-v'] and 'retrieval' in excluded['run-v']
    assert 'demo' in excluded['run-d']
    assert report['included'] == 3
    assert [r['run'] for r in report['runs'] if r['included']] == ['run-a', 'run-b', 'run-c']
    for cap in report['capabilities'].values():
        assert sum(a['runs'] for a in cap['arms'].values()) == 3


def test_retrieval_table_counts_retrieval_measured_tasks_only(report, tasks):
    block = report['capabilities']['retrieval']
    assert set(block['arms']) == {'none', 'nemotron'}
    measured = retrieval_tasks(tasks)
    deterministic = [t for t in measured if t['grading']['mode'] != 'rubric']
    rubric = [t for t in measured if t['grading']['mode'] == 'rubric']
    assert 'mitigated' in {t['id'] for t in deterministic} and 'bod-overdue' not in {t['id'] for t in measured}
    none = block['arms']['none']
    assert none['runs'] == 1
    assert none['pass'] == len(deterministic) - 1 and none['fail'] == 1 and none['unjudged'] == len(rubric)
    assert none['accuracy'] == pytest.approx((len(deterministic) - 1) / len(deterministic))
    nemo = block['arms']['nemotron']
    assert nemo['runs'] == 2
    assert nemo['pass'] == 2 * len(deterministic) and nemo['fail'] == 0 and nemo['blocked'] == 0  # bod-overdue (ontology) and internet-reachable (gpu) do not count
    assert nemo['unjudged'] == 2 * len(rubric)
    assert nemo['accuracy'] == 1.0
    assert block['measures'] == ['retrieval', 'all']


def test_model_table_counts_every_graded_task(report, tasks):
    block = report['capabilities']['model']
    assert set(block['arms']) == {'frontier'}
    deterministic = sum(t['grading']['mode'] != 'rubric' for t in tasks)
    rubric = len(tasks) - deterministic
    r = block['arms']['frontier']
    assert r['runs'] == 3
    assert r['pass'] == 3 * deterministic - 3  # one fail in a, one fail in b, one blocked in c
    assert r['fail'] == 2 and r['blocked'] == 1 and r['unjudged'] == 3 * rubric and r['missing'] == 0
    assert r['accuracy'] == pytest.approx((3 * deterministic - 3) / (3 * deterministic - 1), abs=1e-4)  # rounded to 4 places
    assert block['measures'] == 'every graded task'


def test_urgent_evidence_and_efficiency_are_averaged_over_runs(report):
    nemo = report['capabilities']['retrieval']['arms']['nemotron']
    assert nemo['urgent']['precision'] == pytest.approx(0.75) and nemo['urgent']['fp_rate'] == pytest.approx(0.25)
    assert nemo['urgent']['recall'] == 1.0 and nemo['urgent']['missed'] == 0.0 and nemo['urgent']['runs'] == 2
    assert nemo['evidence_completeness'] == pytest.approx(0.6) and nemo['evidence_runs'] == 1  # run-c has none
    assert nemo['efficiency']['wall_clock_s'] == pytest.approx(200.0) and nemo['efficiency']['runs'] == 1  # run-b has none
    none = report['capabilities']['retrieval']['arms']['none']
    assert none['urgent']['precision'] == 1.0 and none['efficiency']['tokens'] == 1000 and none['efficiency']['cost_usd'] == 0.5
    frontier = report['capabilities']['model']['arms']['frontier']
    assert frontier['efficiency']['wall_clock_s'] == pytest.approx(150.0) and frontier['efficiency']['runs'] == 2
    assert frontier['urgent']['precision'] == pytest.approx((1.0 + 0.5 + 1.0) / 3, abs=1e-4)  # rounded to 4 places


def test_paired_counts_note_runs_differing_in_one_arm(report):
    assert report['capabilities']['retrieval']['paired'] == 1  # run-a and run-b: seed 7, same ontology, gpu, model
    assert report['capabilities']['model']['paired'] == 0
    assert report['capabilities']['ontology']['paired'] == 0
    assert report['seeds'] == ['11', '7']


def test_rendered_markdown_lists_exclusions_and_tables(compare_mod, report):
    text = compare_mod.render(report)
    assert text.index('run-v') < text.index('## retrieval') and text.index('run-d') < text.index('## retrieval')
    for cap in ('retrieval', 'ontology', 'gpu', 'model'):
        assert f'## {cap}' in text
    assert '| arm | runs | pass | fail | blocked | unjudged+missing | accuracy |' in text
    assert '| none | 1 |' in text and '| nemotron | 2 |' in text
    assert 'Paired: 1 seed and configuration group(s) differ only in the retrieval arm' in text
    assert 'directional, not significant' in text.splitlines()[-1]


def test_cli_writes_json_and_rows(runs, tmp_path):
    out_json, out_rows = tmp_path / 'compare.json', tmp_path / 'rows.jsonl'
    cmd = [sys.executable, str(COMPARE), *map(str, runs.values()), '--json', str(out_json), '--rows', str(out_rows)]
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert 'run-v' in done.stdout and 'switched-off component used (retrieval)' in done.stdout
    assert 'demo run' in done.stdout and '## model' in done.stdout
    report = json.loads(out_json.read_text())
    assert set(report) == {'runs', 'excluded', 'included', 'seeds', 'capabilities', 'note'}
    assert list(report['capabilities']) == ['retrieval', 'ontology', 'gpu', 'model']
    for cap in report['capabilities'].values():
        assert set(cap) == {'measures', 'paired', 'arms'}
        for arm in cap['arms'].values():
            assert {'runs', 'pass', 'fail', 'blocked', 'unjudged', 'missing', 'ungraded', 'graded', 'accuracy', 'urgent',
                    'evidence_completeness', 'evidence_runs', 'efficiency'} <= set(arm)
            assert set(arm['urgent']) == {'precision', 'recall', 'fp_rate', 'missed', 'runs'}
            assert set(arm['efficiency']) == {'wall_clock_s', 'tool_calls', 'tokens', 'cost_usd', 'runs'}
    assert {e['run'] for e in report['excluded']} == {'run-v', 'run-d'}
    rows = [json.loads(line) for line in out_rows.read_text().splitlines()]
    assert {r['run'] for r in rows} == {'run-a', 'run-b', 'run-c'}
    assert not any(r['void'] for r in rows)
    expected = sum(len((d / 'rows.jsonl').read_text().splitlines()) for k, d in runs.items() if k in 'abc')
    assert len(rows) == expected
    assert any(r.get('unit') == 'urgent-remediation' and 'correct' in r for r in rows)
    assert any(r.get('metric') == 'tokens' for r in rows) and any(r.get('summary') for r in rows)
    assert f'{expected} row(s) from 3 run(s)' in done.stdout


def test_cli_refuses_a_directory_without_summary(tmp_path):
    done = subprocess.run([sys.executable, str(COMPARE), str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode != 0 and 'summary.json' in done.stderr


def test_arms_json_has_four_capabilities_with_policies(arms, tasks):
    expected = {'retrieval': {'none', 'bm25', 'nemotron'}, 'ontology': {'schema', 'auto_ontology'},
                'gpu': {'cpu', 'gpu'}, 'model': {'frontier', 'nemotron'}}
    for cap, values in expected.items():
        assert set(arms[cap]['arms']) == values, cap
        for value, arm in arms[cap]['arms'].items():
            assert arm['means'] and arm['policy'], (cap, value)
            assert any(w in arm['policy'] for w in ('absent', 'allowed', 'mounted', 'passthrough')), (cap, value)
    for cap in ('retrieval', 'ontology', 'gpu'):
        assert arms[cap]['measures'] == [cap, 'all']
    assert arms['model']['measures'] is None and 'every graded task' in arms['model']['tasks']
    assert 'urgent-remediation' in arms['note'] and 'switched_off_but_used' in arms['void'] and DEMO in arms['demo']
    measured = {m for t in tasks for m in t['measures']}
    assert measured == {'retrieval', 'ontology', 'gpu', 'all'}
    assert 'claude-opus-5-5' in arms['model']['arms']['frontier']['means']
    assert 'nvidia/nemotron-3.5-super-vl-120b-a12b' in arms['model']['arms']['nemotron']['means']
    assert 'never replaced by CPU numbers' in arms['gpu']['arms']['gpu']['means']
    assert 'not mounted' in arms['retrieval']['arms']['none']['policy']
