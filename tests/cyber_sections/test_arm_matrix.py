# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage: the FA-03 arm matrix driver (planning, the ontology preflight, run statuses and the E2E-2 verdict;
no sandbox, no network)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'evals/cyber-exposure-triage'
ARMS = json.loads((KIT / 'arms.json').read_text())
MODELS = json.loads((ROOT / 'examples/cyber-exposure-triage/models.json').read_text())


@pytest.fixture(scope='module')
def matrix():
    spec = importlib.util.spec_from_file_location('arm_matrix', KIT / 'arm_matrix.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plan_is_the_base_plus_one_run_per_other_arm_value_with_ontology_last(matrix):
    base = matrix.parse_arms(matrix.BASE_ARMS)
    entries = matrix.plan(base, ARMS, prefix='r-7-large')
    names = [e['name'] for e in entries]
    assert names == ['r-7-large-base', 'r-7-large-retrieval-none', 'r-7-large-retrieval-bm25', 'r-7-large-gpu-gpu',
                     'r-7-large-model-nemotron', 'r-7-large-ontology-auto_ontology']
    assert entries[0]['arm_string'] == matrix.BASE_ARMS and entries[0]['varies'] is None
    for e in entries[1:]:
        cap, value = e['varies']
        assert e['arms'][cap] == value and all(e['arms'][c] == base[c] for c in base if c != cap), 'one arm varies at a time'
    assert entries[-1]['arms']['ontology'] == 'auto_ontology', 'the ontology arm runs last, behind its preflight'
    assert all(v in ARMS[c]['arms'] for e in entries for c, v in e['arms'].items())
    subset = matrix.plan(base, ARMS, only=['base', 'gpu=gpu'], prefix='r-7-large')
    assert [e['name'] for e in subset] == ['r-7-large-base', 'r-7-large-gpu-gpu']


def test_ontology_preflight_reads_deployment_and_embedding_endpoint(matrix):
    env = {'AUTO_ONTOLOGY_HOST': '172.17.0.1:3000', 'AUTO_ONTOLOGY_API_TOKEN': 'TOKEN-SENTINEL', 'NVIDIA_API_KEY': 'nvapi-SENTINEL'}
    seen = {}

    def status(origin, token):
        seen['origin'], seen['token'] = origin, token
        return {'status': 200, 'body': {'calculated': True, 'running': False}}

    ok = lambda url, model, key: [{'status': 200, 'seconds': 0.1}] * 3  # noqa: E731
    r = matrix.ontology_ready(env, MODELS, probe=ok, status=status)
    assert r['ready'] and r['reasons'] == [] and seen == {'origin': 'http://172.17.0.1:3000', 'token': 'TOKEN-SENTINEL'}
    overloaded = lambda url, model, key: [{'status': 503, 'seconds': 0.1}, {'status': 'TimeoutError', 'seconds': 60.0}, {'status': 200, 'seconds': 0.2}]  # noqa: E731
    r = matrix.ontology_ready(env, MODELS, probe=overloaded, status=status)
    assert not r['ready'] and 'nemotron-3.5-embed-1b' in r['reasons'][0] and '2 of 3' in r['reasons'][0]
    running = lambda origin, token: {'status': 200, 'body': {'calculated': True, 'running': True}}  # noqa: E731
    assert matrix.ontology_ready(env, MODELS, probe=ok, status=running)['reasons'] == ['semantic compilation running']
    down = lambda origin, token: {'status': 'URLError', 'body': 'refused'}  # noqa: E731
    assert matrix.ontology_ready(env, MODELS, probe=ok, status=down)['reasons'] == ['deployment status URLError']
    assert 'SENTINEL' not in json.dumps(r), 'the preflight record carries no key material'
    r = matrix.ontology_ready({'NVIDIA_API_KEY': 'nvapi-SENTINEL'}, MODELS, probe=ok, status=status)
    assert r['reasons'] == ['AUTO_ONTOLOGY_HOST or AUTO_ONTOLOGY_API_TOKEN not set']


def test_run_status_and_e2e2_verdict(matrix):
    traces = {'-pi.jsonl': True, '-atof.jsonl': True, '-sandbox.log': True}
    smoke = {'traces': traces, 'answers': {'expected': 19, 'present': 19}}
    good = {'accuracy': {'pass': 10, 'graded': 12}, 'audit': {'switched_off_but_used': []}}
    assert matrix.status_of(smoke, {'exit_status': 0, 'timed_out': False}, good) == 'ok'
    assert matrix.status_of(smoke, {'exit_status': 124, 'timed_out': True}, good) == 'timed_out'
    assert matrix.status_of(smoke, {'exit_status': 1, 'timed_out': False}, good) == 'failed'
    assert matrix.status_of(smoke, {'exit_status': 0}, {**good, 'audit': {'switched_off_but_used': ['nemotron_retrieval']}}) == 'void'
    assert matrix.status_of(smoke, {'exit_status': 0}, {}) == 'incomplete'
    assert matrix.status_of({'traces': {**traces, '-atof.jsonl': False}}, {'exit_status': 0}, good) == 'incomplete'
    assert matrix.status_of({}, {}, {}) == 'incomplete'
    none_written = {**smoke, 'answers': {'expected': 19, 'present': 0}}
    assert matrix.status_of(none_written, {'exit_status': 0, 'timed_out': False}, good) == 'failed', 'exit 0 with no answer written is a failed run, repeated on resume'
    assert matrix.status_of({**smoke, 'answers': {'expected': 19, 'present': 3}}, {'exit_status': 0}, good) == 'ok', 'a partial run is graded on what it produced'
    entries = [{'status': 'ok'}, {'status': 'timed_out'}, {'status': 'blocked'}]
    assert matrix.verdict(entries), 'a blocked arm is recorded, not a failure; a timed-out run is graded on what it produced'
    assert not matrix.verdict(entries + [{'status': 'void'}])
    assert not matrix.verdict(entries + [{'status': 'failed'}])
    assert not matrix.verdict([{'status': 'blocked'}]), 'a matrix with nothing run does not pass'


def test_matrix_records_carry_no_host_paths(matrix):
    text = json.dumps({'argv': [str(matrix.KIT / 'smoke_run.py'), str(Path.home() / 'x')]})
    assert matrix.local(text) == json.dumps({'argv': ['evals/cyber-exposure-triage/smoke_run.py', '~/x']})


def test_plan_only_prints_the_matrix_and_writes_nothing(tmp_path):
    out = tmp_path / 'cy-7-large'
    out.mkdir()
    (out / 'manifest.json').write_text(json.dumps({'seed': 7, 'preset': 'large'}))
    evidence = tmp_path / 'fa-03'
    result = subprocess.run([sys.executable, str(KIT / 'arm_matrix.py'), str(out), '--evidence-dir', str(evidence), '--plan-only'],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [l.split() for l in result.stdout.strip().splitlines()]
    assert [l[0] for l in lines] == ['r-7-large-base', 'r-7-large-retrieval-none', 'r-7-large-retrieval-bm25', 'r-7-large-gpu-gpu',
                                     'r-7-large-model-nemotron', 'r-7-large-ontology-auto_ontology']
    assert lines[3][1] == 'retrieval=nemotron,ontology=schema,gpu=gpu,model=frontier'
    assert not evidence.exists()


def test_matrix_writes_merge_by_entry_so_a_partial_invocation_keeps_the_others(matrix):
    order = ['r-base', 'r-a', 'r-b']
    on_disk = {'entries': [{'name': 'r-base', 'status': 'ok'}, {'name': 'r-b', 'status': 'blocked', 'reason': 'endpoint'}]}
    merged = matrix.merge_entries(on_disk, [{'name': 'r-b', 'status': 'ok'}], order)
    assert [(e['name'], e['status']) for e in merged] == [('r-base', 'ok'), ('r-b', 'ok')], 'the invocation owns r-b; r-base is kept'
    merged = matrix.merge_entries({}, [{'name': 'r-a'}], order)
    assert [e['name'] for e in merged] == ['r-a']
    assert matrix.verdict([e for e in matrix.merge_entries(on_disk, [], order) if e.get('status')])


def test_preflight_credentials_come_from_the_environment_or_the_example_env_file(tmp_path, matrix):
    env_file = tmp_path / '.env'
    env_file.write_text('# the example env\nAUTO_ONTOLOGY_HOST=172.17.0.1:3000        # optional: the deployment, e.g. https://host:port\n'
                        'export AUTO_ONTOLOGY_API_TOKEN="TOKEN-SENTINEL"  # quoted\nNVIDIA_API_KEY=nvapi-SENTINEL\n\nBROKEN LINE\n')
    env = matrix.env_with_file(env_file, {'NVIDIA_API_KEY': 'nvapi-SHELL', 'EMPTY': ''})
    assert env == {'AUTO_ONTOLOGY_HOST': '172.17.0.1:3000', 'AUTO_ONTOLOGY_API_TOKEN': 'TOKEN-SENTINEL', 'NVIDIA_API_KEY': 'nvapi-SHELL'}, 'the process environment wins; quotes, export and the inline comments the example .env carries are stripped'
    assert matrix.env_with_file(tmp_path / 'absent.env', {'A': '1'}) == {'A': '1'}
    status = lambda origin, token: {'status': 200, 'body': {'calculated': True, 'running': False}}  # noqa: E731
    ok = lambda url, model, key: [{'status': 200, 'seconds': 0.1}] * 3  # noqa: E731
    r = matrix.ontology_ready(env, MODELS, probe=ok, status=status)
    assert r['ready'] and 'SENTINEL' not in json.dumps(r) and 'SHELL' not in json.dumps(r)
    assert matrix.KEPT == ('ok', 'timed_out', 'void'), 'a failed or incomplete run is repeated on resume'


def test_repeating_a_run_clears_its_leftovers_and_keeps_the_previous_smoke_record(tmp_path, matrix):
    """run_agent.py refuses a non-empty RUN, so the matrix removes a failed attempt's run directory and beside files before
    repeating it; the attempt's smoke.json stays in the evidence directory under its start time."""
    runs = tmp_path / 'runs'
    run = runs / 'r-7-large-retrieval-none'
    (run / 'data').mkdir(parents=True)
    (run / 'data' / 'x').write_text('hardlinked data')
    for suffix in ('-meta.json', '-policy.yaml', '-evidence.json'):
        (runs / (run.name + suffix)).write_text('{}')
    (runs / (run.name + '-grade')).mkdir()
    (runs / 'r-7-large-base-meta.json').write_text('{}')  # another run's file beside: untouched
    evidence = tmp_path / 'evidence' / run.name
    evidence.mkdir(parents=True)
    (evidence / 'smoke.json').write_text(json.dumps({'started_utc': '2026-11-23T21:34:28Z', 'pass': False}))
    (evidence / 'r-7-large-retrieval-none-meta.json').write_text('{}')
    assert matrix.leftovers(run, evidence) and not matrix.leftovers(runs / 'r-7-large-fresh', tmp_path / 'evidence' / 'r-7-large-fresh')
    removed = matrix.clear_run(run, evidence, log=lambda *a, **k: None)
    assert sorted(removed) == sorted([run.name, run.name + '-meta.json', run.name + '-policy.yaml', run.name + '-grade', run.name + '-evidence.json'])
    assert not run.exists() and not (runs / (run.name + '-grade')).exists() and (runs / 'r-7-large-base-meta.json').is_file()
    assert not (evidence / 'smoke.json').exists() and (evidence / 'smoke.2026-11-23T213428Z.json').is_file()
    assert (evidence / 'r-7-large-retrieval-none-meta.json').is_file(), 'the evidence copies are left for the new collection to replace'
    assert matrix.clear_run(run, evidence, log=lambda *a, **k: None) == [], 'nothing left: nothing removed'
    assert not matrix.leftovers(run, evidence), '--redo and a plain repeat both clear through leftovers()'
