# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, agent surface (AG-01..AG-03): prompt, runtimes and docs consistency. Offline, no network.

U-AG-1: PROMPT.md carries every id and question text from questions.json exactly once and leaks nothing about the
evaluation. The runtimes file keeps the bullet shape the runner filters on. README and RUNBOOK keep evaluator-only
material out of the text the agent would act on.
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples' / 'cyber-exposure-triage'
LEAKS = ('evals/', 'truth', 'decoy', 'planted')
CHECKS = ('affected', 'exploited_in_wild', 'reachable', 'mitigated', 'exploited_here')
RUNTIME_LABELS = ('Python', 'GPU', 'Nemotron retrieval', 'Auto Ontology', 'Skills')


def read(name):
    return (EXAMPLE / name).read_text(encoding='utf-8')


@pytest.fixture(scope='module')
def questions():
    return json.loads(read('questions.json'))['questions']


@pytest.fixture(scope='module')
def prompt():
    return read('PROMPT.md')


def test_prompt_lists_every_question_exactly_once(questions, prompt):
    assert len(questions) == 19
    for q in questions:
        assert prompt.count(f"`{q['id']}`:") == 1, q['id']
        assert prompt.count(q['question']) == 1, q['id']
    numbered = re.findall(r'^(\d+)\. `([a-z0-9-]+)`: ', prompt, flags=re.M)
    assert [int(n) for n, _ in numbered] == list(range(1, 20))
    assert [i for _, i in numbered] == [q['id'] for q in questions]


def test_prompt_leaks_nothing(prompt, questions):
    ids = ' '.join(q['id'] for q in questions)
    scrubbed = prompt
    for qid in ids.split():
        scrubbed = scrubbed.replace(qid, '')  # question ids are carried verbatim and may contain a listed word
    for leak in LEAKS:
        assert leak not in scrubbed, leak
    assert 'evals/' not in prompt and 'truth' not in prompt and 'planted' not in prompt


def test_prompt_carries_the_contract(prompt):
    for needle in ('PROPOSED_FOR_REVIEW', 'answers/run.json', 'blocked', 'as-of', 'manifest.json', 'RUNTIMES.md',
                   '"kind": "doc"', '"kind": "rows"', '"kind": "telemetry"', '"kind": "receipt"', '"kind": "public"',
                   '"retrieval": "none|bm25|nemotron"', '"ontology": "schema|auto_ontology"', '"gpu": "cpu|gpu"',
                   '"model": "frontier|nemotron"', '"backends"'):
        assert needle in prompt, needle
    for check in CHECKS:
        assert f'`{check}`' in prompt, check


def test_runtimes_bullets_and_hygiene():
    text = read('RUNTIMES.md')
    for leak in LEAKS:
        assert leak not in text, leak
    bullets = [line for line in text.splitlines() if line.startswith('- **')]
    labels = [re.match(r'- \*\*([^*(:]+?)(?: \([^)]*\))?[:*]', line).group(1) for line in bullets]
    assert labels == list(RUNTIME_LABELS)
    in_bullets = False
    for line in text.splitlines():
        if line.startswith('- **'):
            in_bullets = True
            continue
        if in_bullets and line.strip():
            assert line.startswith('  ') and not line.startswith('   '), line  # continuation lines: two spaces
    for needle in ('python -m cudf.pandas', 'NX_CUGRAPH_AUTOCONFIG', 'utilities/gpu_probe.py', 'utilities/retrieve.py',
                   'utilities/ontology_qa.py', 'NVIDIA_API_KEY', 'AUTO_ONTOLOGY_API_TOKEN', 'AUTO_ONTOLOGY_HOST',
                   'CPU control for cuDF', '"ontology": "schema"', 'delete the lines'):
        assert needle in text, needle


def test_env_example_names_only():
    for line in read('.env.example').splitlines():
        if not line or line.startswith('#'):
            continue
        name, _, rest = line.partition('=')
        assert re.fullmatch(r'[A-Z][A-Z0-9_]+', name), line
        assert rest.strip() == '' or rest.lstrip().startswith('#'), line
    text = read('.env.example')
    for name in ('NVIDIA_API_KEY', 'AUTO_ONTOLOGY_API_TOKEN', 'AUTO_ONTOLOGY_HOST', 'FRONTIER_MODEL_API_KEY', 'NX_CUGRAPH_AUTOCONFIG'):
        assert f'{name}=' in text, name


def test_readme_sections_and_hygiene():
    text = read('README.md')
    assert 'truth' not in text
    for needle in ('**The decision.**', '**What is planted.**', '## How the pieces fit', '## Data and public sources',
                   '## Run it', '## Measure it', '## Files', 'prepare_run.py', 'build.nvidia.com', 'PROPOSED_FOR_REVIEW',
                   'vulnerability-analysis-for-container-security', 'synthetic', 'No analyst-time savings'):
        assert needle in text, needle
    for check in ('Affected', 'Exploited in the wild', 'Reachable', 'Mitigated', 'Exploited here'):
        assert f'| {check} |' in text, check
    assert not re.search(r'AS-\d{5}', text), 'no per-seed asset ids'


def test_runbook_hygiene():
    text = read('RUNBOOK.md')
    for leak in ('decoy', 'planted'):
        assert leak not in text, leak
    agent_facing, marker, evaluator = text.partition('## Evaluator only')
    assert marker, 'evaluator-only commands live under their own heading'
    for leak in LEAKS:
        assert leak not in agent_facing, leak
    for needle in ('generate_data.py --preset small --seed 7 --out ~/cy-runs/cy-7', 'prepare_run.py', 'utilities/retrieve.py',
                   'utilities/ontology_qa.py', 'utilities/gpu_probe.py', '## Rules for the agent', '## Auto Ontology', 'replace=true'):
        assert needle in agent_facing, needle
    for needle in ('grade.py', 'check_evidence.py', 'compare.py', 'baselines.py', 'gpu_benchmark.py', 'run_agent.py', '--dry-run',
                   '--no-sandbox-demo', 'sandbox/make_policy.py', 'docker build', 'fetch_public.py'):
        assert needle in evaluator, needle
