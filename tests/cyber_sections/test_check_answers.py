# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage: utilities/check_answers.py, the form check the agent runs before it finishes (Nemotron's pilot run wrote
eleven answer files that were not JSON objects)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'examples/cyber-exposure-triage/utilities/check_answers.py'
QUESTIONS = json.loads((ROOT / 'examples/cyber-exposure-triage/questions.json').read_text())
spec = importlib.util.spec_from_file_location('cyber_check_answers', SCRIPT)
check_answers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_answers)

ARMS = {'retrieval': 'none', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'nemotron'}
GOOD = {'kev-open-findings': ['AS-1', 'AS-2'], 'hva-paths': {'AS-1': 2, 'AS-2': None}, 'chokepoint': 'FW-0042',
        'bod-overdue': {'overdue_findings': 3, 'overdue_assets': 2}}


def run_dir(tmp_path, answers, run_json=None):
    (tmp_path / 'answers').mkdir()
    (tmp_path / 'questions.json').write_text(json.dumps(QUESTIONS))
    (tmp_path / 'answers' / 'run.json').write_text(json.dumps(run_json or {'arms': ARMS, 'backends': {'retrieval': 'none'}}))
    for task, body in answers.items():
        (tmp_path / 'answers' / f'{task}.json').write_text(body if isinstance(body, str) else json.dumps(body))
    return tmp_path


def wrap(answer, evidence=None):
    return {'answer': answer, 'evidence': evidence or [], 'blocked': None}


def problems_for(tmp_path, answers, **kw):
    only = check_answers.check(run_dir(tmp_path, answers, **kw))
    return [p for p in only if not p.endswith(': missing')]


def test_the_shapes_the_pilot_run_got_wrong_are_listed(tmp_path):
    problems = problems_for(tmp_path, {
        'kev-open-findings': ['AS-1', 'AS-2'],            # a bare list instead of the object
        'chokepoint': '"FW-0042"',                         # a bare JSON string
        'hva-paths': wrap(['AS-1']),                       # a list where an object is asked for
        'bod-overdue': wrap({'overdue_findings': 3}),      # a key the question names is missing
        'exploit-attempts': 'not json {',
        'mitigated': {'answer': ['AS-1']},                 # no evidence, no blocked
    })
    text = '\n'.join(problems)
    assert 'kev-open-findings.json: must be an object' in text and 'got list' in text
    assert 'chokepoint.json: must be an object' in text
    assert 'hva-paths.json: "answer" must be an object' in text
    assert 'bod-overdue.json: "answer" lacks key overdue_assets' in text
    assert 'exploit-attempts.json: not valid JSON' in text
    assert 'mitigated.json: missing key evidence, blocked' in text


def test_well_formed_answers_pass_and_the_exit_status_follows(tmp_path):
    answers = {t: wrap(v) for t, v in GOOD.items()}
    answers['kev-open-findings'] = wrap(['AS-1'], [{'kind': 'rows', 'table': 'scanner_findings', 'key': {'finding_id': 'FND-1'}},
                                                   {'kind': 'absence', 'table': 'controls', 'key': {'asset_id': 'AS-1'}}])
    assert problems_for(tmp_path, answers) == []
    proc = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)], capture_output=True, text=True)
    assert proc.returncode == 1 and 'answers/' in proc.stdout  # the other questions have no file yet
    assert subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / 'nowhere')], capture_output=True, text=True).returncode == 2


def test_evidence_items_need_the_fields_of_their_kind(tmp_path):
    bad = [{'kind': 'doc', 'document': 'DOC-1.md'}, {'kind': 'telemetry', 'class': 'http_activity', 'filter': 'x'}, {'kind': 'guess'}, 'text']
    problems = problems_for(tmp_path, {'kev-open-findings': wrap(['AS-1'], bad)})
    text = '\n'.join(problems)
    assert 'evidence[0] (doc) needs "chunk" as an integer' in text and 'evidence[1] (telemetry) needs "count"' in text
    assert "kind 'guess'" in text and 'evidence[3] must be an object' in text


def test_blocked_answers_need_no_answer_and_run_json_names_the_arms(tmp_path):
    blocked = {'answer': None, 'evidence': [], 'blocked': 'retrieval endpoint refused the key'}
    assert problems_for(tmp_path, {'kev-open-findings': blocked}) == []
    other = tmp_path / 'other'
    other.mkdir()
    text = '\n'.join(problems_for(other, {}, run_json={'arms': {'model': 'gpt'}}))
    assert 'arms.model must be one of frontier | nemotron' in text and 'arms.retrieval must be one of' in text and '"backends" must be an object' in text


def test_remediation_proposal_needs_its_status_and_per_asset_checks(tmp_path):
    five = {c: {'verdict': True, 'evidence': []} for c in check_answers.CHECKS}
    good = {'answer': {'assets': [{'asset_id': 'AS-1', 'checks': five}]}, 'evidence': [], 'blocked': None, 'status': 'PROPOSED_FOR_REVIEW'}
    assert problems_for(tmp_path, {'remediation-proposal': good}) == []
    bad = {**good, 'status': 'DONE', 'answer': {'assets': [{'asset_id': 'AS-1', 'checks': {**five, 'mitigated': 'no'}}, {'asset': 'AS-2'}]}}
    other = tmp_path / 'other'
    other.mkdir()
    text = '\n'.join(problems_for(other, {'remediation-proposal': bad}))
    assert '"status" must be "PROPOSED_FOR_REVIEW"' in text and 'check "mitigated" needs' in text and 'assets[1] needs an "asset_id"' in text
