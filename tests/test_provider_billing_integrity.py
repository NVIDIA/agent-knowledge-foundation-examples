# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider billing integrity example: offline checks only (no network, Kumo or models)."""
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples/provider-billing-integrity'
KIT = ROOT / 'evals/provider-billing-integrity'
RING = [f'P{i:03d}' for i in range(1, 7)]


def tool(*args):
    result = subprocess.run([sys.executable, str(EXAMPLE / 'utilities/integrity_tool.py'), *args], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_generator_is_deterministic(tmp_path):
    before = {p.name: p.read_bytes() for p in (EXAMPLE / 'data').glob('*.csv')}
    subprocess.run([sys.executable, str(EXAMPLE / 'utilities/generate_data.py')], check=True, capture_output=True)
    assert before == {p.name: p.read_bytes() for p in (EXAMPLE / 'data').glob('*.csv')}


def test_ring_and_decoy_clusters():
    assert tool('related', 'P001')['cluster'] == RING
    assert tool('related', 'P010')['cluster'] == ['P010', 'P011', 'P012']
    assert tool('related', 'P030')['cluster'] == ['P030', 'P031']
    assert tool('related', 'P020')['cluster'] == ['P020']


def test_baseline_ranks_ring_first_and_decoy_after():
    ranking = [r['provider_id'] for r in tool('scan', '--top', '8')]
    assert set(ranking[:6]) == set(RING) and ranking[6] == 'P020'


def test_task_reference_answers_match_the_data():
    tasks = {t['id']: t for t in json.loads((KIT / 'tasks.json').read_text())['tasks']}
    exposure = tool('cluster-exposure', 'P001')
    assert exposure['total_claims'] == tasks['ring-exposure']['expected_answer']['total_claims']
    assert abs(exposure['total_paid_usd'] - tasks['ring-exposure']['expected_answer']['total_paid_usd']) < 0.01
    findings = pd.read_csv(EXAMPLE / 'data/audit_findings.csv')
    window = findings[(findings['finding_date'] > '2026-06-30') & (findings['finding_date'] <= '2026-09-28')]
    expected = tasks['held-out-check']['expected_answer']
    assert window['provider_id'].nunique() == expected['providers_with_findings']
    assert window['provider_id'].isin(RING).sum() == expected['ring_members']


def test_retrieval_and_ontology_gold_are_in_the_text_and_data(tmp_path):
    import re
    import sqlite3
    sys.path.insert(0, str(EXAMPLE / 'utilities'))
    import build_database
    docs = {p.name: re.sub(r'\s+', ' ', p.read_text()) for p in (EXAMPLE / 'data/documents').glob('*.md')}
    text = ' '.join(docs.values())
    for phrase in ['Five days of taking such action', 'Thirty days if requested by law enforcement', 'in no event may exceed 90 days',
                   'minimum of 5 years from the date of issuance', 'not later than the next business day',
                   'a minimum of 1 year, but not greater than 10 years', 'up to 20 years on a provider or supplier if the provider or supplier is being revoked from Medicare for the second time',
                   'becomes effective 30 days after CMS', 'within 60 calendar days after the effective date of revocation']:
        assert phrase in text, phrase
    db = tmp_path / 'p.sqlite'
    build_database.build(db)
    one = lambda sql: sqlite3.connect(db).execute(sql).fetchone()[0]
    tasks = {t['id']: t for t in json.loads((KIT / 'tasks.json').read_text())['tasks']}
    gold = tasks['ontology-top-level-share']['expected_answer']['top_level_share']
    assert one("SELECT ROUND(1.0*SUM(procedure_code='99215')/COUNT(*),3) FROM claims WHERE provider_id='P037' AND procedure_code IN ('99213','99214','99215') AND claim_date<='2026-06-30'") == gold
    # the shortcuts each task is built to catch give different numbers
    assert one("SELECT ROUND(1.0*SUM(procedure_code='99215')/COUNT(*),3) FROM claims WHERE provider_id='P037' AND claim_date<='2026-06-30'") != gold
    assert one("SELECT ROUND(1.0*SUM(procedure_code='99215')/SUM(procedure_code IN ('99213','99214','99215')),3) FROM claims WHERE provider_id='P037'") != gold
    assert one("SELECT COUNT(DISTINCT provider_id) FROM audit_findings") != tasks['ontology-findings-horizon']['expected_answer']['providers']
    assert one("SELECT ROUND(SUM(c.paid_usd),2) FROM claims c JOIN providers p USING(provider_id) WHERE p.bank_account_id='B901'") != tasks['ontology-grounded-total']['expected_answer']['paid_usd']


def test_kumo_frames_stop_at_the_anchor():
    spec_path = EXAMPLE / 'utilities/kumo_predict.py'
    result = subprocess.run([sys.executable, str(spec_path), '--frames-only', '--output', str(ROOT / 'nonexistent-receipt.json')],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    sizes = json.loads(result.stdout)
    claims = pd.read_csv(EXAMPLE / 'data/claims.csv')
    assert sizes['claims'] == int((claims['claim_date'] <= '2026-06-30').sum())
    assert not (ROOT / 'nonexistent-receipt.json').exists()


def test_no_secret_in_example():
    for path in EXAMPLE.rglob('*'):
        if path.is_file() and path.suffix in {'.py', '.md', '.json', '.csv'}:
            assert 'nvapi-' not in path.read_text(), path


def test_gpu_parity_receipt_when_present():
    import pytest
    receipt = EXAMPLE / 'receipts/gpu-parity.json'
    if not receipt.exists():
        pytest.skip('no GPU parity receipt recorded')
    data = json.loads(receipt.read_text())
    assert data['all_match'] and data['clusters']['P001']['gpu_cluster'] == RING
    assert data['clusters']['P001']['hub_entities'][0]['entity'] in {'bank_account_id:B901', 'owner_id:O901'}


def test_gpu_script_fails_cleanly_without_rapids():
    try:
        import cudf  # noqa: F401
        return  # RAPIDS present: the GPU path is exercised by the parity command instead
    except ImportError:
        pass
    result = subprocess.run([sys.executable, str(EXAMPLE / 'utilities/integrity_gpu.py'), 'scan'], capture_output=True, text=True)
    assert result.returncode == 1 and 'No fallback is applied' in result.stderr


def test_ontology_model_matches_the_data():
    result = subprocess.run([sys.executable, str(EXAMPLE / 'utilities/check_ontology.py')], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '0 failed' in result.stdout


def test_ontology_qa_dry_run_and_no_fallback():
    base = [sys.executable, str(EXAMPLE / 'utilities/ontology_qa.py'), '--question-id', 'cluster-paid']
    dry = subprocess.run([*base, '--dry-run'], capture_output=True, text=True)
    assert dry.returncode == 0 and json.loads(dry.stdout)['chat']['target_db'] == 'provider_billing'
    env = {k: v for k, v in __import__('os').environ.items() if k != 'AUTO_ONTOLOGY_API_TOKEN'}
    blocked = subprocess.run([*base, '--output', str(ROOT / 'nonexistent-ontology-receipt.json')], capture_output=True, text=True, env=env)
    assert blocked.returncode == 1 and 'no fallback' in blocked.stderr
    assert not (ROOT / 'nonexistent-ontology-receipt.json').exists()



def _write_run(path, answers, arms):
    (path / 'answers').mkdir(parents=True)
    for name, body in answers.items():
        (path / 'answers' / f'{name}.json').write_text(json.dumps(body))
    (path / 'answers' / 'run.json').write_text(json.dumps({'arms': arms}))


def _grade(run, out, *extra):
    done = subprocess.run([sys.executable, str(KIT / 'grade.py'), str(run), str(out), *extra], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads((out / 'summary.json').read_text())


def test_prompt_lists_every_question_and_tags_match_arms():
    tasks = json.loads((KIT / 'tasks.json').read_text())['tasks']
    prompt = (EXAMPLE / 'PROMPT.md').read_text()
    assert all(t['question'] in prompt for t in tasks)
    arms = json.loads((KIT / 'arms.json').read_text())
    assert {m for t in tasks for m in t['measures']} == {k for k in arms if k != 'note'}


def test_grader_passes_reference_fails_corrupted_and_separates_blocked(tmp_path):
    tasks = json.loads((KIT / 'tasks.json').read_text())['tasks']
    arms = {'gpu': 'cpu', 'retrieval': 'nemotron', 'ontology': 'schema'}
    good = {t['id']: {'answer': t['expected_answer'], 'evidence': ['x'], 'blocked': None} for t in tasks}
    _write_run(tmp_path / 'good', good, arms)
    summary = _grade(tmp_path / 'good', tmp_path / 'good-out')
    deterministic = [t for t in tasks if t['grading']['mode'] != 'rubric']
    assert summary['accuracy'] == {'pass': len(deterministic), 'graded': len(deterministic)}
    assert summary['unjudged'] == len(tasks) - len(deterministic) and summary['arms'] == arms
    judged = tmp_path / 'judged.json'
    judged.write_text(json.dumps({t['id']: {'verdict': 'pass'} for t in tasks if t['grading']['mode'] == 'rubric'}))
    assert _grade(tmp_path / 'good', tmp_path / 'good-out2', '--judgments', str(judged))['accuracy']['pass'] == len(tasks)
    bad = {k: dict(v) for k, v in good.items()}
    bad['ring-cluster']['answer'] = ['P001']
    bad['ring-exposure']['answer'] = {'total_claims': 1255, 'total_paid_usd': 100000}
    bad['kumo-ranking']['blocked'] = 'Kumo unreachable'
    _write_run(tmp_path / 'bad', bad, arms)
    s = _grade(tmp_path / 'bad', tmp_path / 'bad-out')
    assert s['tasks']['ring-cluster']['status'] == s['tasks']['ring-exposure']['status'] == 'fail'
    assert s['tasks']['kumo-ranking']['status'] == 'blocked' and s['blocked'] == 1


def test_compare_groups_by_arm(tmp_path):
    tasks = json.loads((KIT / 'tasks.json').read_text())['tasks']
    outs = []
    for i, arm in enumerate(['none', 'nemotron']):
        answers = {t['id']: {'answer': t['expected_answer'], 'blocked': None} for t in tasks}
        _write_run(tmp_path / f'r{i}', answers, {'retrieval': arm})
        _grade(tmp_path / f'r{i}', tmp_path / f'o{i}')
        outs.append(str(tmp_path / f'o{i}'))
    out = subprocess.run([sys.executable, str(KIT / 'compare.py'), *outs], capture_output=True, text=True).stdout
    assert '| none |' in out and '| nemotron |' in out
