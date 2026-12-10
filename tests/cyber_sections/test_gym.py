# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, Gym slice: build_tasks.py writes one row per deterministic question with gold from the
reference, and the resources server's verifier grades a final answer against it without an installed Gym.

Offline: the section generates the small preset for seed 7 into its own session fixture and never starts a server.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples/cyber-exposure-triage'
KIT = ROOT / 'evals/cyber-exposure-triage'
GYM = KIT / 'gym'
APP = GYM / 'resources_servers/cyber_exposure/app.py'
ROW_FIELDS = {'responses_create_params', 'family', 'task_id', 'seed', 'preset', 'data_dir', 'split', 'expected_answer', 'grading'}
URGENT = 'urgent-remediation'
_CACHE = {}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canon(x):
    return json.loads(json.dumps(x, sort_keys=True))


def tasks():
    return json.loads((KIT / 'tasks.json').read_text())['tasks']


def deterministic():
    return [t for t in tasks() if t['grading']['mode'] != 'rubric']


@pytest.fixture(scope='session')
def small(tmp_path_factory):
    if 'small' not in _CACHE:
        root = tmp_path_factory.mktemp('gym')
        out = root / 'cy-7'
        result = subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--seed', '7', '--out', str(out)],
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        _CACHE['small'] = (out, root / 'cy-7-truth')
    return _CACHE['small']


@pytest.fixture(scope='session')
def rows(small, tmp_path_factory):
    """Runs build_tasks.py once on the generated OUT: (stdout, list of rows)."""
    out, _ = small
    path = tmp_path_factory.mktemp('rows') / 'tasks.jsonl'
    result = subprocess.run([sys.executable, str(GYM / 'build_tasks.py'), str(out), '--out', str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout, [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(scope='session')
def app():
    return load_module('cyber_gym_app', APP)


def truth_of(small):
    return json.loads((small[1] / 'truth.json').read_text())


def test_rows_cover_exactly_the_deterministic_tasks(rows):
    log, rows = rows
    expected_ids = [t['id'] for t in deterministic()]
    assert len(expected_ids) == 15 and [r['task_id'] for r in rows] == expected_ids
    rubric = {t['id'] for t in tasks() if t['grading']['mode'] == 'rubric'}
    assert not rubric & {r['task_id'] for r in rows}
    assert '15 rows' in log
    for r in rows:
        assert set(r) == ROW_FIELDS, r['task_id']


def test_row_fields_match_tasks_and_manifest(small, rows):
    out, _ = small
    manifest = json.loads((out / 'manifest.json').read_text())
    by_id = {t['id']: t for t in tasks()}
    for r in rows[1]:
        t = by_id[r['task_id']]
        assert r['family'] == t['category'] and r['grading'] == t['grading']
        assert r['seed'] == manifest['seed'] == 7 and r['preset'] == manifest['preset'] == 'small'
        assert r['data_dir'] == str(out.resolve())
        content = r['responses_create_params']['input'][0]['content']
        assert r['responses_create_params']['input'][0]['role'] == 'user'
        assert t['question'] in content and r['task_id'] in content and str(out.resolve()) in content and manifest['as_of'] in content
        assert '{"answer":' in content  # the answer shape the verifier parses
        for rule in ('as-of time', 'SOP documents', 'lease', 'Propose, never', 'not verdicts'):
            assert rule in content, (r['task_id'], rule)
        # evaluator-only fields are not in the prompt
        assert json.dumps(r['expected_answer']) not in content or r['task_id'] == 'bod-timelines'


def test_expected_answers_equal_truth(small, rows):
    truth = truth_of(small)
    by_id = {t['id']: t for t in tasks()}
    stated = 0
    for r in rows[1]:
        if r['task_id'] in truth['derived']:
            assert canon(r['expected_answer']) == canon(truth['derived'][r['task_id']]), r['task_id']
            stated += 1
        elif 'expected_answer' in by_id[r['task_id']]:
            assert r['expected_answer'] == by_id[r['task_id']]['expected_answer'], r['task_id']
        else:
            pytest.fail(f"{r['task_id']} has no truth and no fixed expected answer")
    assert stated == 14  # every deterministic task except bod-timelines, which tasks.json fixes


def test_splits_are_validation_for_gated_and_urgent(rows):
    by_id = {t['id']: t for t in tasks()}
    for r in rows[1]:
        want = 'validation' if by_id[r['task_id']].get('gated') or r['task_id'] == URGENT else 'train'
        assert r['split'] == want, r['task_id']
    splits = {r['task_id']: r['split'] for r in rows[1]}
    assert splits[URGENT] == 'validation'
    assert {k for k, v in splits.items() if v == 'train'} == {'bod-timelines', 'intrusion-timeline'}


def test_build_refuses_a_directory_without_a_manifest(tmp_path):
    result = subprocess.run([sys.executable, str(GYM / 'build_tasks.py'), str(tmp_path), '--out', str(tmp_path / 'tasks.jsonl')],
                            capture_output=True, text=True)
    assert result.returncode != 0 and 'manifest.json' in result.stderr
    assert not (tmp_path / 'tasks.jsonl').exists()


def test_app_imports_without_nemo_gym(app):
    installed = importlib.util.find_spec('nemo_gym') is not None
    assert app.NEMO_GYM_AVAILABLE is installed
    assert hasattr(app, 'grade_output') and hasattr(app, 'parse_answer')
    if not installed:
        assert not hasattr(app, 'CyberExposureServer')
        result = subprocess.run([sys.executable, str(APP)], capture_output=True, text=True)
        assert result.returncode != 0 and 'nemo_gym is not installed' in result.stderr
    else:
        assert hasattr(app, 'CyberExposureServer')


def test_parse_answer_takes_the_last_json_value(app):
    assert app.parse_answer('Reasoning... {"answer": ["AS-1", "AS-2"]}') == (['AS-1', 'AS-2'], True)
    assert app.parse_answer('["AS-1"]') == (['AS-1'], True)
    assert app.parse_answer('{"overdue_findings": 3, "overdue_assets": 2}') == ({'overdue_findings': 3, 'overdue_assets': 2}, True)
    assert app.parse_answer('first {"answer": "FW-1"} then {"answer": "FW-2"}') == ('FW-2', True)
    assert app.parse_answer('an unbalanced { brace and no JSON') == (None, False)
    assert app.parse_answer('') == (None, False)
    assert app.parse_answer(None) == (None, False)


def wrong(answer):
    """A plausible but wrong answer in the same shape as the gold."""
    if isinstance(answer, list):
        return answer[1:] + ['AS-99999']
    if isinstance(answer, dict):
        out = dict(answer)
        k = sorted(out)[0]
        out[k] = (out[k] + 1) if isinstance(out[k], int) else ('wrong' if out[k] is None or isinstance(out[k], str) else out[k])
        if out == answer:
            out['extra'] = 1
        return out
    return str(answer) + '-x'


def test_verifier_rewards_gold_and_rejects_wrong_and_unparseable(app, rows):
    for r in rows[1]:
        gold = r['expected_answer']
        good = app.grade_output(f'Working...\n{{"answer": {json.dumps(gold)}}}', r['task_id'], r['grading'], gold, r['data_dir'])
        assert good['reward'] == 1.0 and good['passed'] and good['decision_status'] == 'decided', (r['task_id'], good['detail'])
        assert canon(good['answer']) == canon(gold)
        bad = app.grade_output(json.dumps({'answer': wrong(gold)}), r['task_id'], r['grading'], gold, r['data_dir'])
        assert bad['reward'] == 0.0 and not bad['passed'] and bad['decision_status'] == 'decided', r['task_id']
        none = app.grade_output('I could not determine the answer from the data.', r['task_id'], r['grading'], gold, r['data_dir'])
        assert none['reward'] == 0.0 and none['answer'] is None and none['decision_status'] == 'no_decision', r['task_id']
        if isinstance(gold, (list, dict)):  # a bare list or object stands as the answer
            bare = app.grade_output(json.dumps(gold), r['task_id'], r['grading'], gold, r['data_dir'])
            assert bare['reward'] == 1.0, r['task_id']


def test_verifier_labels_a_provider_stop_apart_from_reward(app, rows):
    r = rows[1][0]

    class Details:
        reason = 'content_filter'

    class Response:
        status = 'incomplete'
        incomplete_details = Details()

    out = app.grade_output('', r['task_id'], r['grading'], r['expected_answer'], r['data_dir'], response=Response())
    assert out['reward'] == 0.0 and out['decision_status'] == 'incomplete:content_filter'


def test_verifier_reports_urgent_metrics(app, rows):
    r = next(r for r in rows[1] if r['task_id'] == URGENT)
    gold = r['expected_answer']
    exact = app.grade_output(json.dumps({'answer': gold}), URGENT, r['grading'], gold, r['data_dir'])
    assert exact['extras']['urgent_metrics']['precision'] == 1.0 and exact['extras']['urgent_metrics']['fp_rate'] == 0.0
    partial = app.grade_output(json.dumps({'answer': gold[:-1] + ['AS-99999']}), URGENT, r['grading'], gold, r['data_dir'])
    m = partial['extras']['urgent_metrics']
    assert partial['reward'] == 0.0 and m['false_positives'] == ['AS-99999'] and m['missed_assets'] == [gold[-1]]
    assert m['fp_rate'] == round(1 / len(gold), 4) and m['missed'] == round(1 / len(gold), 4)
    other = next(r for r in rows[1] if r['task_id'] == 'chokepoint')
    assert app.grade_output(json.dumps({'answer': other['expected_answer']}), 'chokepoint', other['grading'], other['expected_answer'])['extras'] == {}


def test_verifier_recomputes_gold_from_data_dir_when_the_row_has_none(app, rows):
    for r in rows[1]:
        if r['task_id'] in ('chokepoint', URGENT, 'bod-timelines'):
            out = app.grade_output(json.dumps({'answer': r['expected_answer']}), r['task_id'], r['grading'], None, r['data_dir'])
            assert out['reward'] == 1.0 and canon(out['expected_answer']) == canon(r['expected_answer']), r['task_id']
    with pytest.raises(ValueError):
        app.grade_output('{"answer": []}', 'kev-open-findings', {'mode': 'set_match'}, None, None)


def test_config_names_the_server_and_dataset():
    cfg = (GYM / 'resources_servers/cyber_exposure/configs/cyber_exposure.yaml').read_text()
    for name in ('cyber_exposure_resources_server', 'cyber_exposure_simple_agent', 'cyber_exposure_environment_server',
                 'resources_servers/cyber_exposure/data/tasks.jsonl', 'entrypoint: app.py', 'type: validation'):
        assert name in cfg
    data = GYM / 'resources_servers/cyber_exposure/data'
    assert sorted(p.name for p in data.iterdir()) == ['.gitkeep'], 'rows are built locally, never committed'
    readme = (GYM / 'README.md').read_text()
    for text in ('--search-dir', '--resources-server cyber_exposure', 'build_tasks.py', 'one validation pass', 'not installed'):
        assert text in readme
