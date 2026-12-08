# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, reference slice (EV-02, EV-03): reference.py agrees with truth and beats every shortcut; the
rule baselines are scored and flag decoys.

The section generates the small preset for seeds 7, 11 and 23 into its own session fixture, independent of the data
section's copy, so the slices can run alone.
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
SEEDS = [7, 11, 23]
GATED = ['kev-open-findings', 'not-affected', 'internet-reachable', 'hva-paths', 'chokepoint', 'mitigated', 'bod-overdue', 'exploit-attempts',
         'compromised', 'blast-radius', 'urgent-remediation', 'ontology-overdue-hva', 'ontology-open-kev-by-team', 'ontology-unanswerable']
RUBRIC = ['backport-explanation', 'decoy-explanations', 'ontology-unanswerable', 'remediation-proposal']
BASELINES = ['cvss9', 'cvss9_kev', 'kev_epss', 'bod26_3day']
_CACHE = {}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate(tmp_root, seed):
    out = tmp_root / f'cy-{seed}'
    result = subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--seed', str(seed), '--out', str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return out, tmp_root / f'cy-{seed}-truth'


@pytest.fixture(scope='session')
def small(tmp_path_factory):
    def get(seed):
        if seed not in _CACHE:
            _CACHE[seed] = generate(tmp_path_factory.mktemp('ref'), seed)
        return _CACHE[seed]
    return get


@pytest.fixture(scope='session')
def gold(small, tmp_path_factory):
    """Runs reference.py once per seed: (exit code, stdout + stderr, gold path)."""
    runs = {}

    def get(seed):
        if seed not in runs:
            out, truth = small(seed)
            path = tmp_path_factory.mktemp('gold') / f'gold-{seed}.json'
            result = subprocess.run([sys.executable, str(KIT / 'reference.py'), str(out), str(truth), '--out', str(path)], capture_output=True, text=True)
            runs[seed] = (result.returncode, result.stdout + result.stderr, path)
        return runs[seed]
    return get


def truth_of(paths):
    return json.loads((paths[1] / 'truth.json').read_text())


def canon(x):
    return json.loads(json.dumps(x, sort_keys=True))


def tasks():
    return json.loads((KIT / 'tasks.json').read_text())['tasks']


@pytest.mark.parametrize('seed', SEEDS)
def test_reference_agrees_with_truth(small, gold, seed):
    code, log, path = gold(seed)
    assert code == 0, log
    assert 'agrees with' in log
    g = json.loads(path.read_text())
    truth = truth_of(small(seed))
    task_ids = {t['id'] for t in tasks()}
    for task, expected in truth['derived'].items():
        if task in task_ids:
            assert canon(g['answers'][task]) == canon(expected), (seed, task)
    assert g['urgent'] == sorted(truth['roles']['urgent']) and g['compromised'] == truth['roles']['compromised']
    assert g['seed'] == seed and g['as_of'] == truth['as_of']
    assert g['answers']['compromised'] == [g['compromised']] and g['compromised'] in g['urgent']


@pytest.mark.parametrize('seed', SEEDS)
def test_gold_differs_from_every_shortcut(small, gold, seed):
    code, log, path = gold(seed)
    assert code == 0, log
    g = json.loads(path.read_text())
    truth = truth_of(small(seed))
    gated_with_gold = [t for t in GATED if t in g['answers']]
    assert len(gated_with_gold) >= 13  # ontology-unanswerable is a rubric task and has no gold answer
    for task in gated_with_gold:
        assert task in truth['shortcuts'], (seed, task)
        assert canon(g['answers'][task]) != canon(truth['shortcuts'][task]['answer']), (seed, task)


def test_gold_loads_through_grade_and_has_the_full_shape(gold):
    code, log, path = gold(7)
    assert code == 0, log
    grade = load_module('cyber_grade', KIT / 'grade.py')
    g = grade.load_gold(path)
    deterministic = {t['id'] for t in tasks() if t['grading']['mode'] != 'rubric'}
    assert set(g['answers']) == deterministic and len(deterministic) == 15
    assert set(g['rubric_reference']) == set(RUBRIC) and all(isinstance(v, str) and v for v in g['rubric_reference'].values())
    assert g['answers']['bod-timelines'] == {'exposed_days': 3, 'not_exposed_days': 14, 'phase_iii_days': 180}
    assert 'declines: no breach label' in g['rubric_reference']['ontology-unanswerable']
    assert g['compromised'] in g['rubric_reference']['remediation-proposal'] and 'PROPOSED_FOR_REVIEW' in g['rubric_reference']['remediation-proposal']
    # answer shapes follow each question's "Answer with/as" clause
    a = g['answers']
    for task in ('kev-open-findings', 'not-affected', 'internet-reachable', 'mitigated', 'exploit-attempts', 'compromised', 'blast-radius', 'urgent-remediation'):
        assert isinstance(a[task], list) and a[task] == sorted(set(a[task])) and all(x.startswith('AS-') for x in a[task]), task
    assert isinstance(a['hva-paths'], dict) and set(a['hva-paths']) == set(a['internet-reachable'])
    assert all(v is None or isinstance(v, int) for v in a['hva-paths'].values())
    assert isinstance(a['chokepoint'], str) and a['chokepoint'].startswith('FW-')
    assert set(a['bod-overdue']) == {'overdue_findings', 'overdue_assets'} and all(isinstance(v, int) for v in a['bod-overdue'].values())
    assert set(a['intrusion-timeline']) == {'first_exploit_utc', 'first_child_process_utc', 'first_beacon_utc', 'beacon_domain', 'lateral_target_asset'}
    assert all(a['intrusion-timeline'][k].endswith('Z') and len(a['intrusion-timeline'][k]) == 20 for k in ('first_exploit_utc', 'first_child_process_utc', 'first_beacon_utc'))
    assert set(a['ontology-overdue-hva']) == {'findings'} and isinstance(a['ontology-overdue-hva']['findings'], int)
    assert a['ontology-open-kev-by-team'] and all(isinstance(v, int) and v > 0 for v in a['ontology-open-kev-by-team'].values())


def test_solve_is_importable_and_returns_the_gold_shape(small):
    out, truth = small(7)
    reference = load_module('cyber_reference', KIT / 'reference.py')
    g = reference.solve(out)
    assert {'seed', 'as_of', 'answers', 'urgent', 'compromised', 'rubric_reference'} <= set(g)
    assert g['urgent'] == sorted(truth_of(small(7))['roles']['urgent'])
    assert reference.check(g, truth_of(small(7))) == []


def test_no_check_skips_the_comparison(small, tmp_path):
    out, truth = small(7)
    path = tmp_path / 'gold.json'
    result = subprocess.run([sys.executable, str(KIT / 'reference.py'), str(out), str(truth), '--out', str(path), '--no-check'], capture_output=True, text=True)
    assert result.returncode == 0 and 'agrees with' not in result.stdout and path.is_file()


@pytest.mark.parametrize('seed', SEEDS)
def test_baselines_have_false_positives_and_flag_decoys(small, seed, tmp_path):
    out, truth = small(seed)
    json_path, rows_path = tmp_path / 'baselines.json', tmp_path / 'rows.jsonl'
    result = subprocess.run([sys.executable, str(KIT / 'baselines.py'), str(out), str(truth), '--json', str(json_path), '--rows', str(rows_path)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    if seed == 7:
        print('\nbaselines for seed 7:\n' + result.stdout.rstrip())
    scored = json.loads(json_path.read_text())['baselines']
    assert set(scored) == set(BASELINES)
    for name in BASELINES:
        m = scored[name]
        assert m['fp_rate'] is not None and m['fp_rate'] > 0, (seed, name)
        assert m['decoys_flagged'], (seed, name)
        assert all(0 <= m[k] <= 1 for k in ('precision', 'recall', 'fp_rate', 'missed'))
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    assert [r['arm'] for r in rows] == [f'baseline:{n}' for n in BASELINES]
    for r in rows:
        assert r['seed'] == seed and r['run'] == 'baseline' and r['summary'] is True
        assert {'urgent_precision', 'urgent_recall', 'urgent_fp_rate', 'urgent_missed'} <= set(r)
    # the same metric function as the grader, on the same flagged set
    metrics = load_module('cyber_metrics', KIT / 'metrics.py')
    for name in BASELINES:
        again = metrics.urgent_metrics(scored[name]['flagged_assets'], truth_of(small(seed))['roles']['urgent'])
        assert again['fp_rate'] == scored[name]['fp_rate'] and again['precision'] == scored[name]['precision']
