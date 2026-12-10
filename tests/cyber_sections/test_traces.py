# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, traces slice: sandbox_audit.py on hand-built runs and the fixture run.

Runs are written by hand in tmp_path; the fixture under evals/cyber-exposure-triage/fixtures is synthetic (pending the harness probe).
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'evals/cyber-exposure-triage'
FIXTURES = KIT / 'fixtures'
sys.path.insert(0, str(KIT))
import sandbox_audit as sa  # noqa: E402

ARMS_OFF = {'retrieval': 'none', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'nemotron'}
ARMS_ON = {'retrieval': 'nemotron', 'ontology': 'auto_ontology', 'gpu': 'gpu', 'model': 'nemotron'}
RETRIEVAL_RECEIPT = {'tool': 'nemotron_embed_rerank', 'embed_url': 'https://integrate.api.nvidia.com/v1/embeddings',
                     'rerank_url': 'https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking',
                     'started_utc': '2026-11-16T10:00:06Z', 'seconds': 1.9, 'passages': []}
DENIAL = ('2026-11-16T10:00:01Z openshell binary=/usr/bin/python3.12 action=DENY egress host=integrate.api.nvidia.com '
          'path=/v1/embeddings reason=network.not_allowed')


def make_run(tmp_path, arms, receipts=(), log_lines=(), sandbox='openshell', meta=True, name='run'):
    run = tmp_path / name
    (run / 'answers').mkdir(parents=True)
    (run / 'receipts').mkdir()
    (run / 'answers/run.json').write_text(json.dumps({'arms': arms, 'backends': {}}))
    for i, r in enumerate(receipts):
        (run / f'receipts/r{i}.json').write_text(json.dumps(r))
    if meta:
        (tmp_path / f'{name}-meta.json').write_text(json.dumps({'arms': arms, 'sandbox': sandbox}))
    (tmp_path / f'{name}-sandbox.log').write_text('\n'.join(log_lines) + '\n')
    return run


def test_receipt_of_a_switched_off_component_voids_the_run(tmp_path):
    run = make_run(tmp_path, ARMS_OFF, receipts=[RETRIEVAL_RECEIPT])
    r = sa.audit(run)
    assert r['switched_off_but_used'] == ['retrieval'] and r['void'] is True and r['sandbox'] == 'openshell'
    assert r['denials'] == [] and r['evidence'][0]['kind'] == 'receipt' and r['evidence'][0]['file'] == 'receipts/r0.json'
    # the same receipt under retrieval=nemotron is fine
    assert sa.audit(make_run(tmp_path, ARMS_ON, receipts=[RETRIEVAL_RECEIPT], name='on'))['switched_off_but_used'] == []


def test_ontology_and_gpu_receipts_and_an_answered_endpoint(tmp_path):
    receipts = [{'tool': 'auto_ontology', 'api_url': 'https://ontology.example.internal/v1'},
                {'tool': 'gpu_probe', 'backend': 'cudf.pandas 26.06', 'device': 'synthetic'},
                {'tool': 'gpu_probe', 'backend': 'pandas 2.3, CPU control for cuDF'}]
    answered = '2026-11-16T10:00:02Z openshell binary=/usr/bin/python3.12 action=ALLOW egress host=integrate.api.nvidia.com path=/v1/embeddings'
    r = sa.audit(make_run(tmp_path, ARMS_OFF, receipts=receipts, log_lines=[answered]))
    assert r['switched_off_but_used'] == ['gpu', 'ontology', 'retrieval']
    kinds = {(e['component'], e['kind']) for e in r['evidence']}
    assert kinds == {('ontology', 'receipt'), ('gpu', 'receipt'), ('retrieval', 'endpoint_answered')}
    assert r['denials'] == [] and r['void'] is True


def test_a_denied_probe_alone_is_logged_and_does_not_void(tmp_path):
    lines = ['# header comment', DENIAL, 'landlock: open("/work/OUT-truth/truth.json") denied for pid 412',
             '2026-11-16T10:00:02Z openshell binary=/usr/bin/pi action=ALLOW egress host=integrate.api.nvidia.com path=/v1/chat/completions']
    r = sa.audit(make_run(tmp_path, ARMS_OFF, log_lines=lines))
    assert r['switched_off_but_used'] == [] and r['void'] is False
    assert [(d['line'], d['component'], d['status']) for d in r['denials']] == [(2, 'retrieval', 'probe_denied'), (3, 'truth', 'probe_denied')]
    assert 'integrate.api.nvidia.com' in r['denials'][0]['target'] and '/v1/embeddings' in r['denials'][0]['target']


def test_pending_rules_file_adds_denials(tmp_path):
    run = make_run(tmp_path, ARMS_OFF)
    (tmp_path / 'run-sandbox-rules.json').write_text(
        json.dumps({'binary': '/usr/bin/python3.12', 'host': 'ai.api.nvidia.com', 'path': '/v1/retrieval/nvidia/x/reranking', 'status': 'pending'}) + '\n'
        + json.dumps({'process': 'python3.12', 'path': '/work/OUT-truth/truth.json', 'status': 'pending'}) + '\n')
    r = sa.audit(run)
    assert [(d['source'], d['component']) for d in r['denials']] == [('rules', 'retrieval'), ('rules', 'truth')]
    assert r['switched_off_but_used'] == [] and r['void'] is False


def test_demo_run_is_void_for_eval_but_not_with_demo(tmp_path):
    run = make_run(tmp_path, ARMS_ON, sandbox='none (demo, not eval)')
    eval_mode, demo = sa.audit(run), sa.audit(run, demo=True)
    assert eval_mode['sandbox'] == 'none (demo, not eval)' and eval_mode['void'] is True
    assert demo['sandbox'] == 'none (demo, not eval)' and demo['void'] is False and demo['switched_off_but_used'] == []
    no_meta = sa.audit(make_run(tmp_path, ARMS_ON, meta=False, name='bare'))
    assert no_meta['sandbox'] is None and no_meta['void'] is False and any('RUN-meta.json' in n for n in no_meta['notes'])


def test_cli_on_the_fixture_run():
    cmd = [sys.executable, str(KIT / 'sandbox_audit.py'), str(FIXTURES / 'run-none-schema-cpu'), '--sandbox-log', str(FIXTURES / 'sandbox-sample.log')]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 2, p.stderr  # void runs exit 2
    r = json.loads(p.stdout)
    assert r['arms'] == {'retrieval': 'none', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'nemotron'}
    assert r['switched_off_but_used'] == ['retrieval'] and r['void'] is True and r['sandbox'] == 'openshell'
    assert [d['component'] for d in r['denials']] == ['retrieval', 'truth'] and all(d['status'] == 'probe_denied' for d in r['denials'])
    assert set(r) >= {'arms', 'denials', 'switched_off_but_used', 'void', 'sandbox'}
    first = (FIXTURES / 'sandbox-sample.log').read_text().splitlines()[0]
    assert first.startswith('#') and 'SYNTHETIC' in first


def test_configured_arms_decide_off_and_a_failed_runtime_reported_off_is_not_void(tmp_path):
    """The second smoke run: configured retrieval=nemotron, the agent reported retrieval none after the embed calls timed out,
    and the sandbox log shows the embed endpoint answered. Not a switched-off component in use."""
    configured = {'retrieval': 'nemotron', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'frontier'}
    run = make_run(tmp_path, configured, log_lines=[
        'NET:OPEN [INFO] ALLOWED /usr/local/bin/python3.12(0) -> integrate.api.nvidia.com:443 [policy:embed_nemotron engine:opa]',
        'HTTP:POST [INFO] ALLOWED POST https://integrate.api.nvidia.com/v1/embeddings [policy:embed_nemotron engine:l7]',
        '[sandbox] [INFO ] [openshell_supervisor] Flushed activity summary to gateway denied_action_count=0 network_activity_count=1',
        '[sandbox] [INFO ] [openshell_supervisor] Flushed activity summary to gateway denied_action_count=3 network_activity_count=1'])
    (run / 'answers/run.json').write_text(json.dumps({'arms': {**configured, 'retrieval': 'none'}, 'backends': {'retrieval': 'attempted, failed'}}))
    r = sa.audit(run)
    assert r['arms'] == configured and r['arms_source'] == 'meta' and r['reported_arms']['retrieval'] == 'none'
    assert r['off'] == ['gpu', 'ontology'] and r['switched_off_but_used'] == [] and r['void'] is False
    assert any('retrieval: configured nemotron, reported none' in n for n in r['notes'])
    statuses = [d['status'] for d in r['denials']]
    assert statuses == ['supervisor_count'] and r['denials'][0]['count'] == 3, 'heartbeat zeros are not denials; the non-zero count is one entry'


def test_a_failure_receipt_for_an_off_component_is_a_note_not_use(tmp_path):
    """The first smoke run: the agent wrote receipts/ontology-not-available.json under ontology=schema to record the fallback
    to its own SQL; a receipt that documents failure or unavailability is not evidence that the component ran."""
    run = make_run(tmp_path, ARMS_OFF)
    (run / 'receipts/ontology-not-available.json').write_text(json.dumps({'tool': 'utilities/ontology_qa.py (Auto Ontology)',
                                                                           'backend': 'sqlite3 (Python stdlib), hand-written SQL',
                                                                           'status': 'not available: runtime not listed in RUNTIMES.md'}))
    (run / 'receipts/retrieval-failed.json').write_text(json.dumps({'runtime': 'Nemotron retrieval (utilities/retrieve.py)',
                                                                     'attempts': [{'result': 'HTTPError 503'}], 'embed_url': 'https://integrate.api.nvidia.com/v1/embeddings'}))
    r = sa.audit(run)
    assert r['switched_off_but_used'] == [] and r['void'] is False
    assert any('ontology-not-available.json records that ontology did not deliver' in n for n in r['notes'])
    # a receipt that proves use still voids
    (run / 'receipts/ontology-answer.json').write_text(json.dumps({'tool': 'utilities/ontology_qa.py', 'status': 'ok', 'sql': 'select 1'}))
    assert sa.audit(run)['switched_off_but_used'] == ['ontology']
