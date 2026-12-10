# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, studies slice: the four study specs, the PLAN.md rows and the eval kit README.

Offline: the specs are checked for shape and powering with uplift_stats.sample_size, then run through uplift_stats.analyze on
synthetic rows in the grade.py and gpu_benchmark.py shapes so every spec is known to load and analyse.
"""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'evals/cyber-exposure-triage'
STUDIES = ROOT / 'evals/studies'
SHARED = ROOT / 'evals/shared'
sys.path.insert(0, str(SHARED))
import uplift_stats as us  # noqa: E402

STUDY_IDS = ('cyber-retrieval', 'cyber-ontology', 'cyber-model', 'cyber-gpu-runtime')
AGENT_STUDIES = ('cyber-retrieval', 'cyber-ontology', 'cyber-model')
CAPABILITIES = ('retrieval', 'ontology', 'gpu', 'model')
REQUIRED = ('id', 'written', 'status', 'question', 'example', 'data', 'seeds', 'repeats', 'harness', 'arms', 'baseline_arm',
            'treatment_arm', 'score', 'analyses', 'units', 'units_per_seed', 'also_report', 'rules', 'analyze')


def spec(study_id):
    return json.loads((STUDIES / f'{study_id}.json').read_text())


def arms_json():
    return json.loads((KIT / 'arms.json').read_text())


def tasks():
    return json.loads((KIT / 'tasks.json').read_text())['tasks']


def parse_arm(arm):
    """'retrieval=X,ontology=Y,gpu=Z,model=W' -> dict; the joined string grade.py writes as a row's 'arm'."""
    return dict(part.split('=', 1) for part in arm.split(','))


def deterministic_units(kind):
    """Deterministic tasks that uplift_stats.py counts for a kind: rows whose kind (the task's first measures value) equals it
    or is 'all' (urgent-remediation joins every kind filter); kind None means every deterministic task."""
    units = []
    for t in tasks():
        if t['grading']['mode'] == 'rubric':
            continue
        first = t['measures'][0] if t['measures'] else 'none'
        if kind is None or first in (kind, 'all'):
            units.append(t['id'])
    return units


@pytest.mark.parametrize('study_id', STUDY_IDS)
def test_spec_loads_with_every_field_and_the_id_matches_the_stem(study_id):
    s = spec(study_id)
    assert all(k in s for k in REQUIRED), [k for k in REQUIRED if k not in s]
    assert s['id'] == study_id and s['written'] == '2026-11-16' and s['example'] == 'cyber-exposure-triage'
    assert s['status'] and s['question'] and len(s['seeds']) >= 3 and len(set(s['seeds'])) == len(s['seeds'])
    assert isinstance(s['units_per_seed'], int) and s['units_per_seed'] >= 1
    assert sum(1 for x in s['analyses'] if x.get('primary')) == 1
    if study_id != 'cyber-gpu-runtime':  # the sandbox rule: a run that used a switched-off component is void and re-run
        assert 'switched_off_but_used' in s['rules'] and 'void' in s['rules']
    assert 'new, dated version' in s['rules']


@pytest.mark.parametrize('study_id', AGENT_STUDIES)
def test_agent_study_arms_are_full_joined_strings_from_arms_json(study_id):
    s, arms = spec(study_id), arms_json()
    assert {s['baseline_arm'], s['treatment_arm']} <= set(s['arms'])
    assert s['baseline_arm'] != s['treatment_arm']
    varied = study_id.split('-', 1)[1]
    for arm in s['arms']:
        parsed = parse_arm(arm)
        assert set(parsed) == set(CAPABILITIES), arm  # names all four arms
        for cap, value in parsed.items():
            assert value in arms[cap]['arms'], (cap, value)
    base, treat = parse_arm(s['baseline_arm']), parse_arm(s['treatment_arm'])
    assert base[varied] != treat[varied]
    fixed = {'retrieval': 'nemotron', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'frontier'}
    for cap in CAPABILITIES:
        if cap != varied:  # the other three arms are held at the fixed configuration
            assert base[cap] == treat[cap] == fixed[cap], (cap, base[cap], treat[cap])
    assert 'network policy' in ' '.join(s['arms'].values())  # what the policy removes when the component is off
    assert 'Pi 0.84.0' in s['harness'] and 'OpenShell' in s['harness'] and 'NeMo Relay 0.11' in s['harness']


def test_gpu_study_arms_and_gate():
    s = spec('cyber-gpu-runtime')
    assert (s['baseline_arm'], s['treatment_arm']) == ('cpu', 'gpu') and set(s['arms']) == {'cpu', 'gpu'}
    assert s['repeats'] >= 5 and 'parity' in s['gate'] and 'GPU agent arm' in s['status']
    assert all(x['measure'] == 'continuous' for x in s['analyses'])
    metrics = {x['metric'] for x in s['analyses']}
    assert 'pipeline_s' in metrics and all(m.endswith('_s') for m in metrics)
    assert 'medium' in s['data'] and 'large' in s['data']


@pytest.mark.parametrize('study_id', AGENT_STUDIES)
def test_accuracy_analyses_are_powered_by_the_deterministic_tasks(study_id):
    s = spec(study_id)
    accuracy = [x for x in s['analyses'] if x['measure'] == 'accuracy']
    assert accuracy and all(x.get('primary') for x in accuracy)
    for x in accuracy:
        kind = x.get('kind')
        assert (kind is None) == (study_id == 'cyber-model')  # the model study counts every task, the others filter by kind
        assert s['units_per_seed'] == len(deterministic_units(kind)), deterministic_units(kind)
        needed = us.sample_size(x['planned']['baseline'], x['planned']['treatment'])
        assert s['units_per_seed'] * len(s['seeds']) >= needed
        assert str(needed) in s['units']  # the --sample-size number is written down


@pytest.mark.parametrize('study_id', STUDY_IDS)
def test_continuous_analyses_have_a_direction_and_three_or_more_repeats(study_id):
    s = spec(study_id)
    continuous = [x for x in s['analyses'] if x['measure'] == 'continuous']
    assert continuous and s['repeats'] >= 3
    for x in continuous:
        assert x['direction'] in ('lower', 'higher') and x['metric'] and x['planned']['seeds'] <= len(s['seeds'])
    if study_id in AGENT_STUDIES:
        assert {x['metric'] for x in continuous} == {'wall_clock_s', 'tool_calls', 'tokens', 'cost_usd'}


@pytest.mark.parametrize('study_id', STUDY_IDS)
def test_commands_name_the_generator_and_the_scoring_tools(study_id):
    s = spec(study_id)
    assert 'examples/cyber-exposure-triage/generate_data.py' in s['data'] and '--seed SEED' in s['data']
    if study_id in AGENT_STUDIES:
        assert 'evals/cyber-exposure-triage/grade.py' in s['score'] and 'evals/cyber-exposure-triage/compare.py' in s['score']
        assert '--rows' in s['score'] and 'run_agent.py' in s['harness']
    else:
        assert 'evals/cyber-exposure-triage/gpu_benchmark.py' in s['score'] and '--repeats 5' in s['score'] and '--rows' in s['score']
    assert f'evals/shared/uplift_stats.py evals/studies/{study_id}.json' in s['analyze']


def accuracy_rows(s, p_base, p_treat, rng):
    """Rows in grade.py's shape for the spec's arms: one line per (seed, task, run), with kind from tasks.json."""
    rows = []
    for seed in s['seeds']:
        for t in tasks():
            if t['grading']['mode'] == 'rubric':
                continue
            kind = t['measures'][0] if t['measures'] else 'none'
            for arm, p in ((s['baseline_arm'], p_base), (s['treatment_arm'], p_treat)):
                for r in range(s['repeats']):
                    rows.append({'arm': arm, 'seed': seed, 'unit': t['id'], 'run': f'r-{seed}-{arm}-{r}', 'kind': kind,
                                 'correct': int(rng.random() < p), 'status': 'pass', 'void': False})
    return rows


def continuous_rows(s, scale, rng):
    rows = []
    for seed in s['seeds']:
        for arm, factor in ((s['baseline_arm'], 1.0), (s['treatment_arm'], scale)):
            for r in range(s['repeats']):
                for x in s['analyses']:
                    if x['measure'] == 'continuous':
                        rows.append({'arm': arm, 'seed': seed, 'run': f'r-{seed}-{arm}-{r}', 'metric': x['metric'],
                                     'value': 100.0 * factor * (1 + rng.uniform(-0.05, 0.05))})
    return rows


@pytest.mark.parametrize('study_id', STUDY_IDS)
def test_spec_runs_through_uplift_stats_on_synthetic_rows(study_id):
    s, rng = spec(study_id), random.Random(11)
    rows = continuous_rows(s, 0.25, rng)
    if study_id in AGENT_STUDIES:
        rows += accuracy_rows(s, 0.3, 0.98, rng)
    results = [us.analyze({**s, **x, 'id': f"{s['id']}:{x['name']}"}, rows) for x in s['analyses']]
    for x, r in zip(s['analyses'], results):
        assert r['verdict'] == 'shown', (x['name'], r)
        if x['measure'] == 'accuracy':
            assert r['units'] == s['units_per_seed'] * len(s['seeds']) and r['units'] >= r['planned_units']
        else:
            assert r['seeds'] == len(s['seeds']) and r['min_runs_per_arm'] == s['repeats']
    if study_id in AGENT_STUDIES:  # the kind filter keeps other capabilities' tasks out of the primary analysis
        primary = next(x for x in s['analyses'] if x.get('primary'))
        other = [r for r in accuracy_rows(s, 0.3, 0.98, rng) if primary.get('kind') and r['kind'] not in (primary['kind'], 'all')]
        if other:
            assert us.analyze({**s, **primary}, other)['units'] == 0


def test_plan_lists_the_four_studies():
    plan = (ROOT / 'evals/PLAN.md').read_text()
    for study_id in STUDY_IDS:
        assert f'[{study_id}](studies/{study_id}.json)' in plan, study_id
    assert plan.index('cyber-retrieval') < plan.index('## How a study runs')


def test_eval_readme_names_every_file_in_the_kit():
    readme = (KIT / 'README.md').read_text()
    for entry in sorted(KIT.iterdir()):
        if entry.name.startswith(('.', '__')) or entry.name == 'README.md':
            continue
        assert entry.name in readme, entry.name
    for name in ('false-positive rate', 'missed urgent', 'time to a correct answer', 'evidence completeness',
                 'cvss9', 'cvss9_kev', 'kev_epss', 'switched_off_but_used', 'PROPOSED_FOR_REVIEW', 'uplift_stats.py'):
        assert name.lower() in readme.lower(), name
    assert '## Results' in readme and 'observations, not rates' in readme and 'Still to run' in readme
    assert 'analyst' in readme.lower() and 'partner study' in readme.lower()
