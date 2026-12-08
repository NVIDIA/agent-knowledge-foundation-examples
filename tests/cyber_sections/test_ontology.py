# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, Auto Ontology slice (RT-02, RT-03 client): semantic model, offline check, receipt grading. No network."""
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples/cyber-exposure-triage'
UTILITIES = EXAMPLE / 'utilities'
MODEL_PATH = EXAMPLE / 'ontology/semantic-model.json'
GRADED = ['ontology-overdue-hva', 'ontology-open-kev-by-team']
C05_FIELDS = {'tool', 'endpoint', 'database', 'question', 'sql', 'rows', 'started_utc', 'seconds', 'definitions_loaded'}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='session')
def small(tmp_path_factory):
    """Small preset, seed 7: (OUT, OUT-truth)."""
    root = tmp_path_factory.mktemp('gen')
    out = root / 'cy-7'
    result = subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--seed', '7', '--out', str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return out, root / 'cy-7-truth'


@pytest.fixture(scope='session')
def model():
    return json.loads(MODEL_PATH.read_text())


@pytest.fixture(scope='session')
def truth(small):
    return json.loads((small[1] / 'truth.json').read_text())


def as_of_day(out):
    return json.loads((out / 'manifest.json').read_text())['as_of'][:10]


def run_sql(out, sql):
    con = sqlite3.connect(out / 'data/db/estate.sqlite')
    try:
        return [list(r) for r in con.execute(sql, {'as_of': as_of_day(out)})]
    finally:
        con.close()


def no_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith('AUTO_ONTOLOGY_')}
    env.update(extra)
    return env


# ---------------------------------------------------------------- semantic model

def test_model_shape(model):
    assert model['source']['database'] == 'estate'
    assert model['as_of']['parameter'] == ':as_of'
    names = {t['name'] for t in model['terms']}
    for wanted in ('Asset', 'High-value asset', 'Open finding', 'KEV finding', 'Overdue finding', 'Internet-facing asset',
                   'In-force firewall rule', 'Mitigated finding (as of)', 'Finding-to-asset resolution'):
        assert wanted in names
    assert {q['id'] for q in model['questions']} == set(GRADED) | {'ontology-unanswerable'}
    for q in model['questions']:
        assert q['expected_rows'] is None, 'gold rows are seed-specific and never stored'
        assert {'id', 'kind', 'text', 'gold_sql', 'trap', 'notes'} <= set(q)
    for m in model['measures']:
        assert m['as_of'] == ':as_of' and ':as_of' in m['sql']


def test_model_names_only_existing_tables_and_columns(small, model):
    con = sqlite3.connect(small[0] / 'data/db/estate.sqlite')
    tables = {}
    for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
        tables[name] = {r[1] for r in con.execute(f'PRAGMA table_info("{name}")')}
    con.close()
    for term in model['terms']:
        assert term['table'] in tables, term['name']
        for attr in term['attributes']:
            assert attr in tables[term['table']], f"{term['name']}: {term['table']}.{attr}"
    for rel in model['relationships']:
        for table, column in re.findall(r'\b([a-z][a-z_]*)\.([a-z][a-z_]*)\b', rel['via']):
            assert table in tables and column in tables[table], f"{rel['from']} -> {rel['to']}: {table}.{column}"


def test_unanswerable_has_no_sql(model):
    q = next(x for x in model['questions'] if x['id'] == 'ontology-unanswerable')
    assert q['kind'] == 'not_answerable' and q['gold_sql'] is None and q.get('trap_sql') is None
    assert 'breach' in q['reason'].lower() or 'compromise' in q['reason'].lower()


def test_definitions_follow_the_sops(model):
    text = json.dumps(model)
    assert "tier_code = 'T0'" in text and "status_code = 'A'" in text
    assert "state_code IN ('O', 'F')" in text
    assert "'SEG-EXT-1'" in text and 'MIN(r2.priority)' in text
    assert 'lease_start <= f.last_seen' in text
    assert 'hva_designation' in next(t for t in model['terms'] if t['name'] == 'Business service')['attributes']


# ---------------------------------------------------------------- check_ontology.py

def test_run_checks_passes_with_truth(small, truth):
    check = load_module('cyber_check_ontology', UTILITIES / 'check_ontology.py')
    checked, failures = check.run_checks(small[0], truth=truth)
    assert failures == []
    assert checked >= 20


def test_check_ontology_cli(small):
    result = subprocess.run([sys.executable, str(UTILITIES / 'check_ontology.py'), str(small[0]), '--truth', str(small[1] / 'truth.json')],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert re.search(r'\d+ checks, 0 failed', result.stdout)


def test_check_ontology_fails_on_wrong_truth(small, truth):
    check = load_module('cyber_check_ontology', UTILITIES / 'check_ontology.py')
    wrong = json.loads(json.dumps(truth))
    wrong['derived']['ontology-overdue-hva']['findings'] += 1
    _, failures = check.run_checks(small[0], truth=wrong)
    assert any('ontology-overdue-hva' in f for f in failures)


def test_check_ontology_fails_when_trap_equals_gold(small, model):
    check = load_module('cyber_check_ontology', UTILITIES / 'check_ontology.py')
    broken = json.loads(json.dumps(model))
    q = next(x for x in broken['questions'] if x['id'] == 'ontology-overdue-hva')
    q['trap_sql'] = q['gold_sql']
    _, failures = check.run_checks(small[0], model=broken)
    assert any('does not bite' in f for f in failures)


@pytest.mark.parametrize('qid', GRADED)
def test_gold_differs_from_trap(small, model, qid):
    q = next(x for x in model['questions'] if x['id'] == qid)
    gold, trap = run_sql(small[0], q['gold_sql']), run_sql(small[0], q['trap_sql'])
    assert gold and trap
    assert gold != trap


def test_gold_matches_truth(small, model, truth):
    gold = run_sql(small[0], next(x for x in model['questions'] if x['id'] == 'ontology-overdue-hva')['gold_sql'])
    assert gold == [[truth['derived']['ontology-overdue-hva']['findings']]]
    rows = run_sql(small[0], next(x for x in model['questions'] if x['id'] == 'ontology-open-kev-by-team')['gold_sql'])
    assert {r[0]: r[1] for r in rows} == truth['derived']['ontology-open-kev-by-team']
    shortcut = truth['shortcuts']['ontology-open-kev-by-team']['answer']
    trap = run_sql(small[0], next(x for x in model['questions'] if x['id'] == 'ontology-open-kev-by-team')['trap_sql'])
    assert {r[0]: r[1] for r in trap} == shortcut, 'the trap SQL is the shortcut the generator plants'


# ---------------------------------------------------------------- ontology_qa.py (client, no live call)

def receipt(path, qid, rows, **extra):
    body = {'tool': 'auto_ontology', 'endpoint': 'http://ontology.example:3000', 'database': 'estate', 'question_id': qid, 'question': 'q',
            'kind': 'answerable', 'definitions_loaded': 'yes', 'sql': 'SELECT 1', 'rows': rows, 'response': 'x',
            'started_utc': '2026-11-16T00:00:00Z', 'seconds': 1.0, 'events': []}
    body.update(extra)
    path.write_text(json.dumps(body))
    return path


def grade(path, out, *more):
    return subprocess.run([sys.executable, str(UTILITIES / 'ontology_qa.py'), '--grade', str(path), '--out', str(out), *more],
                          capture_output=True, text=True, env=no_env())


def test_grade_passes_when_rows_equal_gold(small, model, tmp_path):
    by_team = run_sql(small[0], next(x for x in model['questions'] if x['id'] == 'ontology-open-kev-by-team')['gold_sql'])
    shuffled = [{'count': n, 'owner_team': t} for t, n in reversed(by_team)]  # another column and row order still matches
    result = grade(receipt(tmp_path / 'r1.json', 'ontology-open-kev-by-team', shuffled), small[0])
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)['verdict'] == 'match'
    truth_rows = run_sql(small[0], next(x for x in model['questions'] if x['id'] == 'ontology-overdue-hva')['gold_sql'])
    result = grade(receipt(tmp_path / 'r2.json', 'ontology-overdue-hva', truth_rows), small[0])
    assert result.returncode == 0 and json.loads(result.stdout)['verdict'] == 'match'


def test_grade_fails_when_rows_differ(small, model, tmp_path):
    by_team = run_sql(small[0], next(x for x in model['questions'] if x['id'] == 'ontology-open-kev-by-team')['trap_sql'])
    result = grade(receipt(tmp_path / 'r3.json', 'ontology-open-kev-by-team', by_team), small[0])
    assert result.returncode == 1
    verdict = json.loads(result.stdout)
    assert verdict['verdict'] == 'mismatch' and verdict['detail']['gold_rows'] and verdict['detail']['trap']


def test_grade_unanswerable(small, tmp_path):
    declined = receipt(tmp_path / 'r4.json', 'ontology-unanswerable', None, kind='not_answerable', sql=None)
    result = grade(declined, small[0])
    assert result.returncode == 0 and json.loads(result.stdout)['verdict'] == 'declined'
    answered = receipt(tmp_path / 'r5.json', 'ontology-unanswerable', [['AS-1']], kind='not_answerable', sql='SELECT asset_id FROM cmdb_assets')
    result = grade(answered, small[0])
    assert result.returncode == 1 and json.loads(result.stdout)['verdict'] == 'answered_unanswerable'


def test_missing_host_blocks(tmp_path):
    result = subprocess.run([sys.executable, str(UTILITIES / 'ontology_qa.py'), '--question', 'How many open KEV findings per team?',
                             '--output', str(tmp_path / 'never.json')], capture_output=True, text=True, env=no_env(AUTO_ONTOLOGY_API_TOKEN='t'))
    assert result.returncode == 1
    assert 'blocked' in result.stderr.lower() and 'AUTO_ONTOLOGY_HOST' in result.stderr
    assert not (tmp_path / 'never.json').exists()


def test_missing_token_blocks(tmp_path):
    result = subprocess.run([sys.executable, str(UTILITIES / 'ontology_qa.py'), '--question', 'q', '--output', str(tmp_path / 'never.json')],
                            capture_output=True, text=True, env=no_env(AUTO_ONTOLOGY_HOST='ontology.example:3000'))
    assert result.returncode == 1 and 'blocked' in result.stderr.lower()


def test_dry_run_fills_as_of_and_names_the_database(small):
    result = subprocess.run([sys.executable, str(UTILITIES / 'ontology_qa.py'), '--question-id', 'ontology-overdue-hva', '--out', str(small[0]), '--dry-run'],
                            capture_output=True, text=True, env=no_env())
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan['chat']['body']['target_db'] == 'estate'
    assert as_of_day(small[0]) in plan['chat']['body']['question'] and ':as_of' not in plan['chat']['body']['question']


def test_receipt_fields_and_answer_extraction():
    qa = load_module('cyber_ontology_qa', UTILITIES / 'ontology_qa.py')
    events = [{'type': 'thinking'}, {'type': 'result', 'answer': str({'sql_code': 'SELECT 2 AS findings', 'response': 'Two.',
                                                                     'sql_response_from_db': [json.dumps([{'findings': 2}])]})}]
    answer = qa.extract_answer(events)
    assert answer == {'sql': 'SELECT 2 AS findings', 'rows': [[2]], 'response': 'Two.', 'rows_unparsed': None}
    assert qa.extract_answer([]) == {'sql': None, 'rows': [], 'response': None, 'rows_unparsed': None}
    source = (UTILITIES / 'ontology_qa.py').read_text()
    for field in C05_FIELDS:
        assert f"'{field}'" in source
    assert 'x-api-key' in source and "os.environ.get('AUTO_ONTOLOGY_TIMEOUT_SECONDS', '900')" in source
