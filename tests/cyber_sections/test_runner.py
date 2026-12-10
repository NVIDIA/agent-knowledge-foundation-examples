# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, runner slice (AG-06, AG-07; scenario U-AG-3): run_agent.py --dry-run builds RUN per C-01
with no truth path anywhere under it, filters RUNTIMES.md per arm, installs exactly the arm's skills, renders the
arm policy beside the run and writes RUN-meta.json; bad arms and unsafe RUN paths are refused; grade.py does not score
a dry run as an eval.

The generator runs once per session (small, seed 7) into tmp_path_factory; every dry run is a subprocess of the
documented command line. The policy comes from the real sandbox/make_policy.py (the module exists in the repository;
the runner loads it lazily and would fail loudly without it).
"""
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples/cyber-exposure-triage'
RUNNER = ROOT / 'evals/cyber-exposure-triage/run_agent.py'
MAKE_POLICY = ROOT / 'evals/cyber-exposure-triage/sandbox/make_policy.py'
GRADE = ROOT / 'evals/cyber-exposure-triage/grade.py'
ARMS = 'retrieval=nemotron,ontology=schema,gpu=cpu,model=frontier'
ARMS_NONE = 'retrieval=none,ontology=schema,gpu=cpu,model=frontier'
ARMS_ONTOLOGY = 'retrieval=nemotron,ontology=auto_ontology,gpu=cpu,model=nemotron'
SKILLS = ['accelerated-computing-cudf', 'cugraph-graph-analysis']
DRY_RUN_SANDBOX = 'dry-run (not executed)'
# Contract C-01: the run directory, relative paths.
LAYOUT = ['data/db/estate.sqlite', 'data/csv', 'data/documents', 'data/public', 'data/telemetry', 'ontology/semantic-model.json',
          'questions.json', 'manifest.json', 'PROMPT.md', 'RUNTIMES.md', 'models.json', 'utilities/retrieve.py',
          '.agents/skills/accelerated-computing-cudf/SKILL.md', 'scripts', 'outputs', 'receipts', 'answers']
CLASSES = ['http_activity', 'network_activity', 'dns_activity', 'process_activity']


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='session')
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp('gen') / 'cy-7'
    result = subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--seed', '7', '--out', str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    truth = out.with_name('cy-7-truth')
    assert (truth / 'truth.json').is_file()
    return out, truth


def run_agent(out, run, arms, *extra):
    cmd = [sys.executable, str(RUNNER), str(out), '--arms', arms, '--run', str(run), *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def dry_run(out, run, arms):
    result = run_agent(out, run, arms, '--dry-run')
    assert result.returncode == 0, result.stdout + result.stderr
    return run


def beside(run, suffix):
    return run.parent / (run.name + suffix)


def meta_of(run):
    return json.loads(beside(run, '-meta.json').read_text())


def bullets(run):
    return re.findall(r'^- \*\*([^*]+?):\*\*', (run / 'RUNTIMES.md').read_text(), re.M)


@pytest.fixture(scope='module')
def dry(small, tmp_path_factory):
    out, _ = small
    return dry_run(out, tmp_path_factory.mktemp('runs') / 'r1', ARMS)


@pytest.fixture(scope='module')
def dry_none(small, tmp_path_factory):
    out, _ = small
    return dry_run(out, tmp_path_factory.mktemp('runs') / 'r-none', ARMS_NONE)


@pytest.fixture(scope='module')
def dry_ontology(small, tmp_path_factory):
    out, _ = small
    return dry_run(out, tmp_path_factory.mktemp('runs') / 'r-onto', ARMS_ONTOLOGY)


# ------------------------------------------------------------------ fake harness and sandbox (the laptop has neither)

FAKE_PI = '''#!/usr/bin/env python3
"""Stand-in for `pi --mode json --provider P --model M -p TEXT`: emits Pi-shaped events and writes answers/run.json in the cwd."""
import json, os, sys
assert sys.argv[1:3] == ['--mode', 'json'] and sys.argv[3] == '--provider' and sys.argv[5] == '--model' and sys.argv[7] == '-p', sys.argv
os.makedirs('answers', exist_ok=True)
json.dump({'arms': {'retrieval': 'nemotron', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'frontier'}}, open('answers/run.json', 'w'))
for event in ({'type': 'tool_execution_start', 'toolName': 'read'},
              {'type': 'tool_execution_end', 'toolName': 'read', 'isError': False},
              {'type': 'message_end', 'message': {'role': 'assistant', 'usage': {'input': 100, 'output': 20, 'cost': {'total': 0.01}}}}):
    print(json.dumps(event), flush=True)
print(json.dumps({'type': 'done', 'instruction': sys.argv[sys.argv.index('-p') + 1]}))
'''

FAKE_OPENSHELL = '''#!/usr/bin/env python3
"""Stand-in for the openshell CLI: records every invocation to $FAKE_LOG and answers like the documented commands."""
import json, os, sys
args = sys.argv[1:]
with open(os.environ['FAKE_LOG'], 'a') as log:
    log.write(json.dumps(args) + '\\n')
if args[:2] == ['sandbox', 'exec'] and 'sh' in args:
    print(json.dumps({'type': 'tool_execution_start', 'toolName': 'bash'}), flush=True)
    if os.environ.get('FAKE_EXEC_SLEEP'):  # an agent that outlives the run's wall-clock budget
        import time
        time.sleep(float(os.environ['FAKE_EXEC_SLEEP']))
    print(json.dumps({'type': 'message_end', 'message': {'role': 'assistant', 'usage': {'input': 7, 'output': 3, 'cost': {'total': 0.0}}}}))
    print(json.dumps({'type': 'agent_end'}))
    print('NET:OPEN [INFO] ALLOWED', file=sys.stderr)
    sys.exit(1 if os.environ.get('FAKE_RELAY_CLEANUP_FAILS') else 0)
elif args[:2] == ['sandbox', 'exec'] and args[-2] == 'cat':
    print(json.dumps({'kind': 'scope', 'scope_category': 'start', 'category': 'agent', 'uuid': 'a', 'timestamp': '2026-11-16T00:00:00Z', 'name': 'pi'}))
elif args[:2] == ['sandbox', 'download']:
    target = args[4]  # the real CLI writes the source's contents into DEST
    os.makedirs(target, exist_ok=True)
    if args[3] == 'answers':
        json.dump({'arms': {}}, open(os.path.join(target, 'run.json'), 'w'))
elif args[0] == 'logs':
    print('NET:OPEN [MED] DENIED /usr/local/bin/python3.12(64) -> ai.api.nvidia.com:443 [policy_denied]')
    print('[sandbox] [INFO ] [openshell_supervisor] Flushed activity summary to gateway denied_action_count=0 network_activity_count=1')
    print('[sandbox] [INFO ] [openshell_supervisor] Flushed activity summary to gateway denied_action_count=2 network_activity_count=1')
    print('NET:OPEN [LOW] ALLOWED /usr/local/bin/nemo-relay(12) -> inference-hub.example.com:443')
elif args[:2] == ['rule', 'get']:
    print(json.dumps([{'host': 'ai.api.nvidia.com', 'port': 443, 'binary': '/usr/local/bin/python3.12', 'status': 'pending'}]))
elif args == ['--version']:
    print('openshell 0.1.8-fake')
'''


FAKE_DOCKER = '''#!/usr/bin/env python3
"""Stand-in for docker: logs the call (prefixed with 'docker') and answers build, image inspect and image rm."""
import json, os, sys
args = sys.argv[1:]
with open(os.environ['FAKE_LOG'], 'a') as log:
    log.write(json.dumps(['docker'] + args) + '\\n')
if args[:2] == ['image', 'inspect']:
    print('[] sha256:fake-run-image' if 'cyber-triage-run:' in ' '.join(args) else '["example/base@sha256:fakebase"] sha256:fakebase')
elif args == ['--version']:
    print('Docker version 29.0-fake')
'''

FAKE_SBX = f'''#!{sys.executable}
"""Fake Docker Sandbox CLI (sbx): logs the call, then runs `bash -lc INNER` on this machine as the sandbox would."""
import os, subprocess, sys
args = sys.argv[1:]
with open(os.environ['FAKE_LOG'], 'a') as log:
    log.write('sbx ' + ' '.join(args) + '\\n')
if args[:2] == ['exec', '-i'] and args[3:5] == ['bash', '-lc']:
    sys.exit(subprocess.run(['bash', '-lc', args[5]]).returncode)
sys.exit(1)
'''


@pytest.fixture(scope='module')
def fake_bin(tmp_path_factory):
    folder = tmp_path_factory.mktemp('bin')
    for name, body in (('pi', FAKE_PI), ('openshell', FAKE_OPENSHELL), ('sbx', FAKE_SBX), ('docker', FAKE_DOCKER)):
        path = folder / name
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return folder


def run_agent_with(fake_bin, log, out, run, arms, *extra):
    env = {**os.environ, 'PATH': f'{fake_bin}{os.pathsep}{os.environ.get("PATH", "")}', 'FAKE_LOG': str(log),
           'FRONTIER_CHAT_HOST': 'inference-hub.example.com'}  # no frontier endpoint is built in
    cmd = [sys.executable, str(RUNNER), str(out), '--arms', arms, '--run', str(run), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def test_frontier_arm_is_blocked_without_a_chat_host(small, fake_bin, tmp_path):
    out, _ = small
    log = tmp_path / 'log'
    env = {k: v for k, v in os.environ.items() if k != 'FRONTIER_CHAT_HOST'}
    env.update(PATH=f'{fake_bin}{os.pathsep}{os.environ.get("PATH", "")}', FAKE_LOG=str(log))
    result = subprocess.run([sys.executable, str(RUNNER), str(out), '--arms', ARMS, '--run', str(tmp_path / 'r-nohost')],
                            capture_output=True, text=True, env=env)
    assert result.returncode != 0 and 'FRONTIER_CHAT_HOST is not set' in result.stderr + result.stdout
    assert not log.exists() or 'sandbox create' not in log.read_text()


def test_demo_runs_harness_in_run_and_is_never_an_eval(small, fake_bin, tmp_path):
    out, truth = small
    run = tmp_path / 'demo'
    result = run_agent_with(fake_bin, tmp_path / 'log', out, run, ARMS, '--no-sandbox-demo')
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'tool 1: read' in result.stdout and 'usage: input 100 output 20' in result.stdout
    events = [json.loads(l) for l in beside(run, '-pi.jsonl').read_text().splitlines()]
    assert [e['type'] for e in events] == ['tool_execution_start', 'tool_execution_end', 'message_end', 'done']
    assert events[-1]['instruction'].startswith('Read PROMPT.md and RUNTIMES.md')
    assert (run / 'answers/run.json').is_file(), 'the harness ran with RUN as its working directory'
    meta = meta_of(run)
    assert meta['sandbox'] == 'none (demo, not eval)' and meta['exit_status'] == 0 and meta['denial_count'] is None
    assert meta['usage'] == {'input': 100, 'output': 20, 'cost_usd': 0.01, 'tool_calls': 1, 'agent_end': False}
    assert not beside(run, '-atof.jsonl').exists() and not beside(run, '-sandbox.log').exists()
    graded = subprocess.run([sys.executable, str(GRADE), str(run), str(truth), str(tmp_path / 'graded')], capture_output=True, text=True)
    assert graded.returncode != 0 and 'demo' in graded.stderr, 'grade.py refuses a demo run without --demo'
    graded = subprocess.run([sys.executable, str(GRADE), str(run), str(truth), str(tmp_path / 'graded'), '--demo'], capture_output=True, text=True)
    assert graded.returncode == 0, graded.stdout + graded.stderr


def test_docker_sandbox_demo_runs_harness_through_sbx_exec(small, fake_bin, tmp_path):
    out, truth = small
    run, log = tmp_path / 'sbx-demo', tmp_path / 'log'
    result = run_agent_with(fake_bin, log, out, run, ARMS, '--docker-sandbox', 'pi-cyber-exposure-triage')
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [l for l in log.read_text().splitlines() if l.startswith('sbx ')]  # the version probes of pi and openshell also log
    assert len(calls) == 1 and calls[0].startswith('sbx exec -i pi-cyber-exposure-triage bash -lc cd ')
    assert str(run.resolve()) in calls[0] and 'pi --mode json --provider inference-hub --model azure/anthropic/claude-opus-5-5 -p' in calls[0]
    assert (run / 'answers/run.json').is_file(), 'the harness ran inside the sandbox with RUN as its working directory'
    meta = meta_of(run)
    assert meta['sandbox'] == 'docker-sbx (demo, not eval)' and meta['sandbox_name'] == 'pi-cyber-exposure-triage'
    assert meta['usage'] == {'input': 100, 'output': 20, 'cost_usd': 0.01, 'tool_calls': 1, 'agent_end': False}
    graded = subprocess.run([sys.executable, str(GRADE), str(run), str(truth), str(tmp_path / 'graded')], capture_output=True, text=True)
    assert graded.returncode != 0, 'grade.py refuses a Docker-sandbox demo without --demo'
    bad = run_agent_with(fake_bin, log, out, tmp_path / 'both', ARMS, '--docker-sandbox', 'x', '--no-sandbox-demo')
    assert bad.returncode != 0 and 'exclude each other' in bad.stderr


def test_sandbox_path_emits_documented_openshell_sequence(small, fake_bin, tmp_path):
    out, _ = small
    run, log = tmp_path / 'r-sb', tmp_path / 'log'
    result = run_agent_with(fake_bin, log, out, run, ARMS)
    assert result.returncode == 0, result.stdout + result.stderr
    everything = [json.loads(l) for l in log.read_text().splitlines()]
    docker = [c[1:] for c in everything if c[0] == 'docker']
    calls = [c for c in everything if c[0] != 'docker']
    verbs = [' '.join(c[:2]) for c in calls if c != ['--version']]
    assert verbs == ['sandbox create', 'sandbox exec', 'sandbox exec', 'sandbox download', 'sandbox download',
                     'sandbox download', 'sandbox download', 'logs r-sb', 'rule get', 'sandbox delete']
    build = next(c for c in docker if c[:1] == ['build'])
    assert build == ['build', '--build-arg', 'BASE=cyber-triage-sandbox:cpu', '-t', 'cyber-triage-run:r-sb', str(beside(run, '-staged'))]
    assert ['image', 'rm', 'cyber-triage-run:r-sb'] in docker, 'the per-run image is removed after the run'
    create = next(c for c in calls if c[:2] == ['sandbox', 'create'])
    assert create[2:] == ['--name', 'r-sb', '--from', 'cyber-triage-run:r-sb', '--policy', str(beside(run, '-policy.yaml')),
                          '--provider', 'inference-hub', '--provider', 'nvidia', '--detach']
    assert not any(c[:2] == ['sandbox', 'upload'] for c in calls), 'the run enters as an image layer, never an upload (D-15)'
    agent = [c for c in calls if c[:2] == ['sandbox', 'exec']][0]
    assert agent[2:8] == ['-n', 'r-sb', '--', 'sh', '-c', agent[7]]
    assert agent[7].startswith('cd /sandbox && export HOME=/home/sandbox PI_CODING_AGENT_DIR=/home/sandbox/.pi/agent NEMO_RELAY_PI_FAIL=closed ')
    assert ' && nemo-relay --config /home/sandbox/relay/config-frontier.toml pi -- --mode json --provider inference-hub --model azure/anthropic/claude-opus-5-5 -p ' in agent[7]
    assert agent[7].endswith(' < /dev/null') and 'Read PROMPT.md and RUNTIMES.md' in agent[7]
    assert [c for c in calls if c[:2] == ['sandbox', 'exec']][1][-2:] == ['cat', '/home/sandbox/relay/logs/events.jsonl']
    assert [c[3] for c in calls if c[:2] == ['sandbox', 'download']] == ['scripts', 'outputs', 'receipts', 'answers']
    assert [c[4] for c in calls if c[:2] == ['sandbox', 'download']] == [f'{run}/{d}/' for d in ('scripts', 'outputs', 'receipts', 'answers')], \
        'download writes the source contents into DEST, so DEST is the run subdirectory (FA-01 first run)'
    assert calls[-1] == ['sandbox', 'delete', 'r-sb']
    assert not beside(run, '-staged').exists(), 'the build context is removed'
    for suffix in ('-pi.jsonl', '-atof.jsonl', '-sandbox.log', '-sandbox-rules.json', '-policy.yaml', '-meta.json'):
        assert beside(run, suffix).is_file(), suffix
    assert 'DENIED' in beside(run, '-sandbox.log').read_text()
    meta = meta_of(run)
    assert meta['sandbox'] == 'openshell' and meta['exit_status'] == 0 and meta['relay_exit_status'] == 0
    assert meta['denial_count'] == 4, 'one DENIED line, denied_action_count=2 and one pending rule; heartbeat zeros do not count'
    assert meta['versions']['openshell'] == 'openshell 0.1.8-fake' and meta['sandbox_name'] == 'r-sb'
    assert meta['run_image'] == 'cyber-triage-run:r-sb' and meta['run_image_id'] == 'sha256:fake-run-image'
    assert len(meta['commands']) == 12 and meta['commands'][0].startswith('docker build --build-arg BASE=cyber-triage-sandbox:cpu')
    assert meta['commands'][1].startswith('openshell sandbox create --name r-sb')


def test_sandbox_path_retrieval_none_uploads_no_documents(small, fake_bin, tmp_path):
    out, _ = small
    run, log = tmp_path / 'r-none-sb', tmp_path / 'log'
    result = run_agent_with(fake_bin, log, out, run, ARMS_NONE, '--image', 'my-image:1')
    assert result.returncode == 0, result.stdout + result.stderr
    everything = [json.loads(l) for l in log.read_text().splitlines()]
    calls = [c for c in everything if c[0] != 'docker']
    assert not any(c[:2] == ['sandbox', 'upload'] for c in calls)
    build = next(c for c in everything if c[:2] == ['docker', 'build'])
    assert 'BASE=my-image:1' in build, 'the base image is the --image argument'
    create = next(c for c in calls if c[:2] == ['sandbox', 'create'])
    assert '--from' in create and create[create.index('--from') + 1] == 'cyber-triage-run:r-none-sb'
    assert create[create.index('--provider') + 1] == 'inference-hub' and create.count('--provider') == 1
    assert meta_of(run)['image'] == 'my-image:1'


# ------------------------------------------------------------------ layout (C-01)


def test_dry_run_builds_c01_layout(dry):
    for rel in LAYOUT:
        assert (dry / rel).exists(), rel
    for name in ('scripts', 'outputs', 'receipts', 'answers'):
        assert (dry / name).is_dir() and not any((dry / name).iterdir()), f'{name} must be an empty writable directory'
    assert beside(dry, '-policy.yaml').is_file()
    assert beside(dry, '-meta.json').is_file()
    for suffix in ('-pi.jsonl', '-atof.jsonl', '-sandbox.log', '-sandbox-rules.json', '-staged'):
        assert not beside(dry, suffix).exists(), f'a dry run starts nothing, so {suffix} must not exist'


def test_dry_run_copies_data_unchanged(dry, small):
    out, _ = small
    assert (dry / 'manifest.json').read_bytes() == (out / 'manifest.json').read_bytes()
    assert (dry / 'questions.json').read_bytes() == (out / 'questions.json').read_bytes()
    assert (dry / 'data/db/estate.sqlite').stat().st_size == (out / 'data/db/estate.sqlite').stat().st_size
    assert sorted(p.name for p in (dry / 'data/documents').iterdir()) == sorted(p.name for p in (out / 'data/documents').iterdir())


def test_thirty_day_partitions_per_class(dry):
    for cls in CLASSES:
        days = sorted((dry / 'data/telemetry' / cls).glob('day=*'))
        assert len(days) == 30, cls
        for day in days:
            assert (day / 'part-0.parquet').is_file(), day


def test_no_truth_path_under_run(dry, small):
    out, truth = small
    offenders = [p for p in dry.rglob('*') if 'truth' in p.relative_to(dry).as_posix().lower()]
    assert offenders == []
    assert not any('truth' in p.name.lower() for p in dry.parent.iterdir()), 'nothing named truth lands beside the run either'
    assert (truth / 'truth.json').is_file(), 'the evaluator-only sibling stays where the generator put it'
    assert meta_of(dry)['excluded'] is not None


def test_example_files_copied(dry):
    assert (dry / 'PROMPT.md').read_text() == (EXAMPLE / 'PROMPT.md').read_text()
    assert (dry / 'models.json').read_text() == (EXAMPLE / 'models.json').read_text()
    assert not (dry / 'utilities/__pycache__').exists()
    for name in ('retrieve.py', 'ontology_qa.py', 'build_database.py', 'requirements.txt'):
        assert (dry / 'utilities' / name).is_file(), name


# ------------------------------------------------------------------ skills (AG-07)


def skill_dirs(run):
    return sorted(p.name for p in (run / '.agents/skills').iterdir() if p.is_dir())


def test_skills_installed_are_exactly_the_arms(dry):
    assert skill_dirs(dry) == sorted(SKILLS) and meta_of(dry)['skills'] == SKILLS
    for name in SKILLS:  # byte-for-byte the repository's copy, which skills.lock.json pins
        assert (dry / '.agents/skills' / name / 'SKILL.md').read_bytes() == (ROOT / '.agents/skills' / name / 'SKILL.md').read_bytes()
    assert not (dry / 'skills').exists()


def test_ontology_arm_adds_ontology_skill(dry_ontology):
    assert skill_dirs(dry_ontology) == sorted(SKILLS + ['nvidia-ontology-query'])
    assert meta_of(dry_ontology)['skills'] == SKILLS + ['nvidia-ontology-query']


# ------------------------------------------------------------------ RUNTIMES.md per arm


def test_runtimes_filtered_for_nemotron_schema_cpu(dry):
    labels = bullets(dry)
    assert labels == ['Python (always)', 'Nemotron retrieval (optional)', 'Skills']
    text = (dry / 'RUNTIMES.md').read_text()
    assert 'cudf.pandas' not in text and 'ontology_qa.py' not in text
    assert 'utilities/retrieve.py' in text
    assert meta_of(dry)['runtimes_kept'] == labels
    assert text.startswith('# Available runtimes')


def test_retrieval_none_drops_documents_and_bullet(dry_none):
    assert not (dry_none / 'data/documents').exists()
    assert (dry_none / 'data/db/estate.sqlite').is_file()
    labels = bullets(dry_none)
    assert 'Nemotron retrieval (optional)' not in labels
    assert labels == ['Python (always)', 'Skills']
    assert 'retrieve.py' not in (dry_none / 'RUNTIMES.md').read_text().split('- **Python')[1]


def test_ontology_arm_keeps_auto_ontology_bullet(dry_ontology):
    labels = bullets(dry_ontology)
    assert labels == ['Python (always)', 'Nemotron retrieval (optional)', 'Auto Ontology (optional)', 'Skills']


def test_filter_runtimes_keeps_continuation_lines_whole():
    runner = load_module('cyber_run_agent', RUNNER)
    text = (EXAMPLE / 'RUNTIMES.md').read_text()
    for arms in ({'retrieval': 'nemotron', 'ontology': 'auto_ontology', 'gpu': 'gpu', 'model': 'frontier'},
                 {'retrieval': 'bm25', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'nemotron'}):
        filtered, kept = runner.filter_runtimes(text, arms)
        head = text.split('- **Python')[0]
        assert filtered.startswith(head)
        for label in kept:
            bullet = text[text.index(f'- **{label}:**'):]
            bullet = bullet[:bullet.index('\n- **')] if '\n- **' in bullet else bullet
            assert bullet.rstrip('\n') in filtered, label
    full, kept = runner.filter_runtimes(text, {'retrieval': 'nemotron', 'ontology': 'auto_ontology', 'gpu': 'gpu', 'model': 'frontier'})
    assert full == text.rstrip('\n') + '\n' and len(kept) == 5


# ------------------------------------------------------------------ policy and meta


def test_policy_rendered_beside_run_with_matching_sha(dry):
    meta = meta_of(dry)
    policy_path = beside(dry, '-policy.yaml')
    assert meta['policy_path'] == str(policy_path)
    assert re.fullmatch(r'[0-9a-f]{64}', meta['policy_sha256'])
    mp = load_module('cyber_make_policy', MAKE_POLICY)
    policy = yaml.safe_load(policy_path.read_text())
    assert mp.policy_sha256(policy) == meta['policy_sha256']
    assert mp.policy_sha256(mp.render(meta['arms'], str(dry))) == meta['policy_sha256']
    assert f"# policy_sha256: {meta['policy_sha256']}" in policy_path.read_text()


def test_meta_records_dry_run(dry):
    meta = meta_of(dry)
    assert meta['sandbox'] == DRY_RUN_SANDBOX
    assert meta['arms'] == {'retrieval': 'nemotron', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'frontier'}
    assert meta['run'] == str(dry)
    assert meta['instruction'] == 'Read PROMPT.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory.'
    assert meta['models']['arm'] == 'frontier' and meta['models']['id'] == 'claude-opus-5-5'
    assert meta['models']['embed'] == 'nvidia/nemotron-3.5-embed-1b'
    assert meta['image'] == 'cyber-triage-sandbox:cpu'
    assert meta['image_digest'] is None and meta['exit_status'] is None and meta['denial_count'] is None
    assert set(meta['versions']) == {'openshell', 'nemo_relay', 'pi'}
    assert meta['started_utc'] <= meta['ended_utc']
    assert meta['providers'] == ['inference-hub', 'nvidia']
    for key in ('run', 'out', 'arms', 'models', 'image', 'image_digest', 'policy_sha256', 'policy_path', 'versions', 'started_utc',
                'ended_utc', 'exit_status', 'denial_count', 'sandbox', 'instruction', 'skills', 'runtimes_kept'):
        assert key in meta, key


def test_meta_for_other_arms(dry_none, dry_ontology):
    none, onto = meta_of(dry_none), meta_of(dry_ontology)
    assert 'embed' not in none['models'] and none['providers'] == ['inference-hub']
    assert onto['models']['id'] == 'nvidia/nemotron-3.5-super-vl-120b-a12b'
    assert onto['providers'] == ['auto-ontology', 'nvidia']
    assert onto['runtimes_kept'] == ['Python (always)', 'Nemotron retrieval (optional)', 'Auto Ontology (optional)', 'Skills']


# ------------------------------------------------------------------ refusals


def test_unknown_arm_value_exits_nonzero(small, tmp_path):
    out, _ = small
    run = tmp_path / 'bad'
    result = run_agent(out, run, 'retrieval=magic,ontology=schema,gpu=cpu,model=frontier', '--dry-run')
    assert result.returncode != 0
    assert 'magic' in result.stderr
    assert not run.exists()
    result = run_agent(out, run, 'retrieval=nemotron,ontology=schema,gpu=cpu', '--dry-run')
    assert result.returncode != 0 and 'model' in result.stderr
    assert not run.exists()


def test_run_that_would_hold_truth_is_refused(small, tmp_path):
    out, truth = small
    result = run_agent(out, out.parent, ARMS, '--dry-run')
    assert result.returncode != 0 and truth.name in result.stderr
    result = run_agent(out, out / 'inner-run', ARMS, '--dry-run')
    assert result.returncode != 0 and not (out / 'inner-run').exists()
    result = run_agent(out, tmp_path / 'my-truth-run', ARMS, '--dry-run')
    assert result.returncode != 0 and not (tmp_path / 'my-truth-run').exists()
    assert (truth / 'truth.json').is_file()


def test_dry_run_and_demo_exclude_each_other(small, tmp_path):
    out, _ = small
    result = run_agent(out, tmp_path / 'both', ARMS, '--dry-run', '--no-sandbox-demo')
    assert result.returncode != 0 and not (tmp_path / 'both').exists()


# ------------------------------------------------------------------ the evaluator


def test_grade_refuses_dry_run_without_demo(dry, small, tmp_path):
    """grade.py scores only a run executed inside OpenShell unless --demo; a dry run ("dry-run (not executed)") is refused."""
    _, truth = small
    result = subprocess.run([sys.executable, str(GRADE), str(dry), str(truth), str(tmp_path / 'graded')], capture_output=True, text=True)
    assert result.returncode != 0, result.stdout + result.stderr
    assert not (tmp_path / 'graded').exists()


def test_grade_scores_dry_run_only_as_demo(dry, small, tmp_path):
    """What holds today: with --demo the dry run grades as 19 missing answers and the sandbox field is carried through."""
    _, truth = small
    result = subprocess.run([sys.executable, str(GRADE), str(dry), str(truth), str(tmp_path / 'graded'), '--demo'], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / 'graded/summary.json').read_text())
    assert summary['sandbox'] == DRY_RUN_SANDBOX and summary['missing'] == 19 and summary['seed'] == 7


# ------------------------------------------------------------------ prepare_run.py: the customer path, any harness


def test_prepare_run_builds_the_same_layout_without_sandbox_or_model(small, tmp_path):
    out, truth = small
    run = tmp_path / 'r-any'
    result = subprocess.run([sys.executable, str(EXAMPLE / 'prepare_run.py'), str(out), '--run', str(run)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    for rel in LAYOUT:
        assert (run / rel).exists(), rel
    assert not [p for p in run.rglob('*') if 'truth' in str(p.relative_to(run)).lower()]
    kept = [label.split(' (')[0] for label in bullets(run)]
    assert kept == ['Python', 'Nemotron retrieval', 'Skills'], 'default arms: retrieval on, ontology and GPU off'
    assert 'Read PROMPT.md and RUNTIMES.md in this directory' in result.stdout
    assert not beside(run, '-meta.json').exists() and not beside(run, '-policy.yaml').exists(), 'no eval records'
    assert not (run / 'run_agent.py').exists() and not (run / 'sandbox').exists()


def test_eval_runner_is_pi_only(small, tmp_path):
    out, _ = small
    bad = run_agent(out, tmp_path / 'r-h', ARMS, '--dry-run', '--harness', 'claude')
    assert bad.returncode == 2 and '--harness' in bad.stderr
    run = dry_run(out, tmp_path / 'r-pi', ARMS)
    assert meta_of(run)['harness'] == 'pi'


def test_pi_model_args_per_arm():
    runner = load_module('cyber_run_agent', RUNNER)
    """SP-02: Pi runs nothing without --provider/--model; the runner derives them from the arm (provider from
    sandbox/pi/models.json's names, model id from the example's models.json) and the two files agree."""
    pi_models = json.loads((ROOT / 'evals/cyber-exposure-triage/sandbox/pi/models.json').read_text())['providers']
    for arm, expected in (('nemotron', ['--provider', 'nvidia', '--model', 'nvidia/nemotron-3.5-super-vl-120b-a12b']),
                          ('frontier', ['--provider', 'inference-hub', '--model', 'azure/anthropic/claude-opus-5-5'])):
        args = runner.pi_model_args({'retrieval': 'nemotron', 'ontology': 'schema', 'gpu': 'cpu', 'model': arm})
        assert args == expected, arm
        assert any(m['id'] == args[3] for m in pi_models[args[1]]['models']), 'Pi provider file lacks the arm model'


def test_frontier_model_lives_with_the_evals_not_the_example():
    """The example's models.json names only NVIDIA-hosted models (like the other examples); the frontier arm's entry is the
    eval kit's, and run_agent.py still resolves it."""
    example = json.loads((EXAMPLE / 'models.json').read_text())
    assert set(example['agent_models']) == {'nemotron'}
    text = (EXAMPLE / 'models.json').read_text()
    # models.json is copied into every run and the agent reads it: no frontier, judge or eval-kit text
    assert not any(w in text.lower() for w in ('frontier', 'inference-hub', 'judge', 'evals/')) and 'judge' not in example
    kit = json.loads((ROOT / 'evals/cyber-exposure-triage/eval_models.json').read_text())
    assert set(kit['agent_models']) == {'frontier'} and kit['judge']['id'] == 'nvidia/nemotron-3-ultra-550b-a55b'
    runner = load_module('cyber_run_agent', RUNNER)
    got = runner.models_for({'retrieval': 'none', 'ontology': 'schema', 'gpu': 'cpu', 'model': 'frontier'})
    assert got['route_model'] == 'azure/anthropic/claude-opus-5-5' and got['key_env'] == 'FRONTIER_MODEL_API_KEY'


# ------------------------------------------------------------------ smoke_run.py (E2E driver), exercised on a dry run

SMOKE = ROOT / 'evals/cyber-exposure-triage/smoke_run.py'


def test_smoke_run_grade_only_on_a_dry_run_records_every_check(small, tmp_path):
    """The driver's grade, evidence and compare steps run on a dry-run RUN (--demo lets grade.py score it); the FA-01
    checks come out false where a dry run cannot satisfy them, and the evidence folder holds what was copied."""
    out, _ = small
    run = tmp_path / 'r-smoke'
    dry = subprocess.run([sys.executable, str(RUNNER), str(out), '--arms', ARMS, '--run', str(run), '--dry-run'], capture_output=True, text=True)
    assert dry.returncode == 0, dry.stdout + dry.stderr
    evidence = tmp_path / 'evidence'
    proc = subprocess.run([sys.executable, str(SMOKE), str(out), '--arms', ARMS, '--run', str(run), '--evidence-dir', str(evidence),
                           '--grade-only', '--demo'], capture_output=True, text=True)
    assert proc.returncode == 1, proc.stdout + proc.stderr  # a dry run has no answers and no traces
    smoke = json.loads((evidence / 'smoke.json').read_text())
    checks = smoke['checks']
    assert checks['grade_summary_present'] and checks['grade_exit_0'] and checks['check_evidence_exit_0'] and checks['switched_off_but_used_empty']
    assert not checks['all_answers_present'] and not checks['traces_present'] and not checks['sandbox_openshell']
    assert smoke['answers']['expected'] == 19 and smoke['answers']['present'] == 0
    assert smoke['steps']['compare']['exit_status'] == 0
    assert smoke['steps']['check_evidence']['from'].startswith('grade.py --evidence'), 'the evidence JSON comes from the grade, not a second pass'
    assert json.loads((evidence / 'r-smoke-evidence.json').read_text()).keys() >= {'items', 'evidence_completeness', 'per_asset', 'tasks'}
    assert (evidence / 'grade' / 'summary.json').is_file() and (evidence / 'r-smoke-meta.json').is_file() and (evidence / 'r-smoke-policy.yaml').is_file()
    assert 'r-smoke-compare.json' in smoke['evidence_dir']['copied'] and not smoke['evidence_dir']['refused_key_material']
    assert str(ROOT) not in (evidence / 'smoke.json').read_text(), 'smoke.json carries no host path (its argv and run paths are repository-relative)'


def test_smoke_run_passes_judgments_through_to_grade_and_keeps_them_with_the_evidence(tmp_path):
    """FA-03 regrade: --judgments FILE reaches grade.py as --judgments FILE --judge-model MODEL (the OD-01 judge by default),
    the verdicts land in the summary (a blocked verdict stays blocked, never a pass), the file travels into the evidence's
    grade directory, and an arm model is refused as the judge."""
    grading = load_module('cyber_grading_helpers_for_smoke', Path(__file__).with_name('test_grading.py'))
    run, _truth = grading.make_run(tmp_path, name='r-judged')  # the truth sibling is r-judged-truth, so OUT is RUN here
    grading.perfect_answers(run)
    grading.write_answer(run, 'backport-explanation', 'The fix is backported into build gi3.', [{'kind': 'doc', 'document': grading.DOC_A[0], 'chunk': 0}])
    grading.write_answer(run, 'decoy-explanations', 'The isolated host has no in-force allow path.', [{'kind': 'doc', 'document': grading.DOC_B[0], 'chunk': 0}])
    grading.write_answer(run, 'ontology-unanswerable', 'Declined: no table records compromise.')
    grading.write_answer(run, 'remediation-proposal', [{'asset_id': 'AS-00001'}], status='PROPOSED_FOR_REVIEW')
    judge_model = 'nvidia/nemotron-3-ultra-550b-a55b'
    judgments = tmp_path / 'judgments.json'
    judgments.write_text(json.dumps({
        'backport-explanation': {'verdict': 'pass', 'rationale': 'every rubric item satisfied', 'judge_model': judge_model, 'attempts': 1},
        'decoy-explanations': {'verdict': 'fail', 'rationale': 'rubric items not met: names the scanner IPs', 'missing': ['names the scanner IPs'], 'judge_model': judge_model},
        'remediation-proposal': {'verdict': 'blocked', 'rationale': 'judge reply not parseable', 'raw_excerpt': 'I cannot decide.', 'judge_model': judge_model}}))
    evidence = tmp_path / 'evidence'
    cmd = [sys.executable, str(SMOKE), str(run), '--arms', ARMS, '--run', str(run), '--evidence-dir', str(evidence), '--grade-only', '--judgments', str(judgments)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    smoke = json.loads((evidence / 'smoke.json').read_text())
    assert smoke['steps']['grade']['exit_status'] == 0, proc.stdout + proc.stderr
    argv = smoke['steps']['grade']['argv']
    assert argv[argv.index('--judgments') + 1].endswith('judgments.json') and argv[argv.index('--judge-model') + 1] == judge_model
    assert smoke['judge'] == {'judgments': smoke['judge']['judgments'], 'model': judge_model, 'episodes': 3, 'verdicts': {'pass': 1, 'fail': 1, 'blocked': 1}}
    assert smoke['checks']['judge_model_recorded'] and smoke['checks']['grade_summary_present']
    summary = json.loads((evidence / 'grade' / 'summary.json').read_text())
    assert summary['judge_model'] == judge_model
    statuses = {t: summary['tasks'][t]['status'] for t in ('backport-explanation', 'decoy-explanations', 'ontology-unanswerable', 'remediation-proposal')}
    assert statuses == {'backport-explanation': 'pass', 'decoy-explanations': 'fail', 'ontology-unanswerable': 'unjudged', 'remediation-proposal': 'blocked'}
    assert summary['unjudged'] == 1 and summary['blocked'] == 1
    assert smoke['grade_summary_excerpt']['unjudged'] == 1 and smoke['grade_summary_excerpt']['judge_model'] == judge_model
    assert json.loads((evidence / 'grade' / 'judgments.json').read_text()) == json.loads(judgments.read_text()), 'the verdicts travel with the grade'
    assert str(ROOT) not in (evidence / 'smoke.json').read_text(), 'no host path in the record'
    assert proc.returncode == 1, 'the fixture run has no traces, so the FA-01 checks still fail; the judge pass-through is not what fails it'

    refused = subprocess.run(cmd + ['--judge-model', 'claude-opus-5-5'], capture_output=True, text=True)
    assert refused.returncode != 0 and 'arm model' in refused.stderr
    absent = subprocess.run(cmd[:-1] + [str(tmp_path / 'nowhere.json')], capture_output=True, text=True)
    assert absent.returncode != 0 and 'not found' in absent.stderr
    leaky = tmp_path / 'leaky.json'
    leaky.write_text(json.dumps({'x': {'verdict': 'pass', 'raw_excerpt': 'Bearer nvapi-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345'}}))
    leak = subprocess.run(cmd[:-1] + [str(leaky)], capture_output=True, text=True)
    assert leak.returncode != 0 and 'key material' in leak.stderr


def test_relay_cleanup_failure_after_agent_end_is_recorded_not_fatal(small, fake_bin, tmp_path):
    """FA-01's first run: Pi finished (agent_end in the trace) but nemo-relay exited 1 because the sandbox refused to kill
    the agent's leftover processes; the run counts as completed and Relay's exit is kept beside it."""
    out, _ = small
    run, log = tmp_path / 'r-relay', tmp_path / 'log'
    env = {**os.environ, 'PATH': f'{fake_bin}{os.pathsep}{os.environ.get("PATH", "")}', 'FAKE_LOG': str(log), 'FAKE_RELAY_CLEANUP_FAILS': '1',
           'FRONTIER_CHAT_HOST': 'inference-hub.example.com'}
    result = subprocess.run([sys.executable, str(RUNNER), str(out), '--arms', ARMS, '--run', str(run)], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    meta = meta_of(run)
    assert meta['exit_status'] == 0 and meta['relay_exit_status'] == 1 and meta['usage']['agent_end'] is True
    assert 'recording the run as completed' in result.stdout


def test_sandbox_run_that_hits_its_budget_is_recorded_timed_out_and_still_collected(small, fake_bin, tmp_path):
    """FA-03: every run records its wall-clock budget; one that hits it is stopped, recorded timed_out, and what it produced
    is downloaded for the grader, never re-run with more time."""
    out, _ = small
    run, log = tmp_path / 'r-budget', tmp_path / 'log'
    env = {**os.environ, 'PATH': f'{fake_bin}{os.pathsep}{os.environ.get("PATH", "")}', 'FAKE_LOG': str(log), 'FAKE_EXEC_SLEEP': '20',
           'FRONTIER_CHAT_HOST': 'inference-hub.example.com'}
    cmd = [sys.executable, str(RUNNER), str(out), '--arms', ARMS, '--run', str(run), '--budget', '2']
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 1, result.stdout + result.stderr
    assert 'wall-clock budget of 2 s reached' in result.stdout and '(timed out)' in result.stdout
    meta = meta_of(run)
    assert meta['budget_s'] == 2 and meta['timed_out'] is True and meta['exit_status'] == 124
    assert meta['usage']['tool_calls'] == 1 and not meta['usage']['agent_end']
    calls = [json.loads(l) for l in log.read_text().splitlines() if not l.startswith('["docker"')]
    verbs = [' '.join(c[:2]) for c in calls if c != ['--version']]
    assert verbs[-1] == 'sandbox delete' and verbs.count('sandbox download') == 4, 'downloads and the delete still happen after the budget'
    assert (run / 'answers/run.json').is_file()
    normal = meta_of(tmp_path / 'r-sb') if (tmp_path / 'r-sb-meta.json').exists() else None
    assert normal is None or normal['budget_s'] == 3600


def test_dry_run_records_the_default_budget(dry):
    meta = meta_of(dry)
    assert meta['budget_s'] == 3600 and meta['timed_out'] is False


def test_collect_summarizes_the_traces_and_keeps_host_paths_out(tmp_path):
    """The evidence directory is committed: a run's raw traces (a long run's ATOF trace is ~60 MB, with every prompt and
    response) stay beside the run and the evidence gets their metrics; raw traces an earlier collection stored are
    removed, and host paths in the copied records become repository-relative or start with ~."""
    smoke = load_module('cyber_smoke_run_for_collect', SMOKE)
    run = tmp_path / 'r-big'
    run.mkdir()
    events = [{'type': 'message_end', 'message': {'role': 'assistant', 'timestamp': 1_000, 'usage': {'input': 10, 'output': 5}}},
              {'type': 'tool_execution_end', 'durationMs': 500, 'isError': False},
              {'type': 'message_end', 'message': {'role': 'assistant', 'timestamp': 4_000, 'usage': {'output': 5}}}]
    (tmp_path / 'r-big-pi.jsonl').write_text('\n'.join(json.dumps(e) for e in events) + '\n')
    argv = [str(Path.home() / 'venv/bin/python'), str(ROOT / 'evals/cyber-exposure-triage/run_agent.py')]
    (tmp_path / 'r-big-meta.json').write_text(json.dumps({'exit_status': 0, 'argv': argv}))
    evidence = tmp_path / 'evidence'
    evidence.mkdir()
    (evidence / 'r-big-pi.jsonl').write_text('stale raw copy')
    (evidence / 'r-big-atof.jsonl.gz').write_bytes(b'stale')
    copied, leaked = smoke.collect(run, tmp_path / 'no-grade', [], evidence, log=lambda *a, **k: None)
    assert not leaked and sorted(copied) == ['r-big-meta.json', 'r-big-trace-metrics.json']
    assert sorted(p.name for p in evidence.iterdir()) == ['r-big-meta.json', 'r-big-trace-metrics.json']
    m = json.loads((evidence / 'r-big-trace-metrics.json').read_text())
    assert m['tool_calls'] == 1 and m['tokens']['total'] == 20 and m['wall_clock_s'] == 3.0 and m['traces'] == ['r-big-pi.jsonl']
    meta = json.loads((evidence / 'r-big-meta.json').read_text())
    assert meta['argv'] == ['~/venv/bin/python', 'evals/cyber-exposure-triage/run_agent.py']


def test_sandbox_name_fits_openshells_limit_and_stays_distinct():
    """OpenShell refused the FA-03 arms whose run names were 24 characters ("name exceeds maximum length (24 > 19)"); a long
    run name is shortened deterministically and the arms stay distinct."""
    runner = load_module('cyber_runner_for_names', RUNNER)
    assert runner.sandbox_name('runs/r-7-large-base') == 'r-7-large-base' and runner.sandbox_name('runs/r-7-large-gpu-gpu') == 'r-7-large-gpu-gpu'
    long_names = ['r-7-large-retrieval-none', 'r-7-large-retrieval-bm25', 'r-7-large-model-nemotron', 'r-7-large-ontology-auto_ontology']
    short = [runner.sandbox_name(f'runs/{n}') for n in long_names]
    assert all(len(s) <= runner.SANDBOX_NAME_MAX and re.fullmatch(r'[a-z0-9-]+', s) for s in short), short
    assert len(set(short)) == len(short) and all(s.startswith('r-7-large-') for s in short)
    assert runner.sandbox_name('runs/r-7-large-retrieval-none') == short[0], 'deterministic: the delete after the run finds the same name'


def test_ontology_arm_exports_the_deployment_host_into_the_sandbox_and_the_policy(small, fake_bin, tmp_path):
    """FA-03's first ontology attempt (2026-11-30) ran with the policy's placeholder host and nothing exported into the sandbox,
    and the agent reported Auto Ontology 'not configured'. The runner now resolves AUTO_ONTOLOGY_HOST, renders it into the
    policy, exports it in the exec string and records it; the token still travels only through the OpenShell provider."""
    out, _ = small
    run, log = tmp_path / 'r-onto', tmp_path / 'log'
    env = {**os.environ, 'PATH': f'{fake_bin}{os.pathsep}{os.environ.get("PATH", "")}', 'FAKE_LOG': str(log),
           'AUTO_ONTOLOGY_HOST': '172.17.0.1:3000', 'AUTO_ONTOLOGY_API_TOKEN': 'TOKEN-SENTINEL'}
    result = subprocess.run([sys.executable, str(RUNNER), str(out), '--arms', ARMS_ONTOLOGY, '--run', str(run)], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(l) for l in log.read_text().splitlines()]
    create = next(c for c in calls if c[:2] == ['sandbox', 'create'])
    assert '--provider' in create and 'auto-ontology' in create, 'the token travels through the provider profile'
    agent = [c for c in calls if c[:2] == ['sandbox', 'exec']][0][7]
    assert ' AUTO_ONTOLOGY_HOST=172.17.0.1:3000 && nemo-relay' in agent and 'TOKEN-SENTINEL' not in agent
    policy = beside(run, '-policy.yaml').read_text()
    assert '172.17.0.1' in policy and 'port: 3000' in policy and 'example.internal' not in policy
    meta = meta_of(run)
    assert meta['ontology_host'] == '172.17.0.1:3000' and 'TOKEN-SENTINEL' not in json.dumps(meta)
    runner = load_module('cyber_runner_for_host', RUNNER)
    assert runner.ontology_host({'ontology': 'schema'}, env={}, env_file=tmp_path / 'absent.env') is None
    (tmp_path / 'example.env').write_text('AUTO_ONTOLOGY_HOST=10.0.0.5:3000   # the deployment\n')
    assert runner.ontology_host({'ontology': 'auto_ontology'}, env={}, env_file=tmp_path / 'example.env') == '10.0.0.5:3000'
    with pytest.raises(runner.RunnerError, match='blocked'):
        runner.ontology_host({'ontology': 'auto_ontology'}, env={}, env_file=tmp_path / 'absent.env')


def test_prepare_run_fills_arms_left_out_from_the_default():
    prepare = load_module('cyber_prepare_run_arms', EXAMPLE / 'prepare_run.py')
    defaults = prepare.parse_arms(prepare.DEFAULT_ARMS)
    assert prepare.parse_arms('gpu=gpu', defaults=defaults) == {'retrieval': 'nemotron', 'ontology': 'schema', 'gpu': 'gpu'}
    with pytest.raises(prepare.RunnerError, match='missing arm'):
        prepare.parse_arms('gpu=gpu')
