# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""fullstack.py: config and .env handling, the command plans it would run (dry run), state, and the report."""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'evals/supply-chain-analytics-stack/fullstack/fullstack.py'
EXAMPLE = ROOT / 'examples/supply-chain-analytics-stack'


def load():
    spec = importlib.util.spec_from_file_location('fullstack', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(mod)
    return mod


def fullstack(config, *args):
    """The CLI as a user runs it: (exit code, stdout, stderr)."""
    done = subprocess.run([sys.executable, str(SCRIPT), '--config', str(config), *map(str, args)], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    return done.returncode, done.stdout, done.stderr


def workspace(tmp_path, env_lines):
    """An initialised workspace with a fake .env (never the example's own)."""
    config, env = tmp_path / 'ws' / 'fullstack.toml', tmp_path / 'ws' / '.env'
    code, out, err = fullstack(config, 'init', '--env-file', env)
    assert code == 0, out + err
    if env_lines:
        env.write_text(''.join(f'{l}\n' for l in env_lines))
    host = next((l.split('=', 1)[1] for l in env_lines if l.startswith('GPU_HOST=')), '')
    if host:  # the template leaves gpu.host empty (no GPU); a test with a GPU names the machine
        config.write_text(config.read_text().replace('host = ""', f'host = "{host}"', 1))
    return config, env


def test_config_resolves_paths_against_the_file_and_fills_defaults(tmp_path):
    fs = load()
    (tmp_path / 'c').mkdir()
    (tmp_path / 'c/fullstack.toml').write_text('[paths]\nworkspace = "../work"\nenv_file = "~/x/.env"\n[gpu]\nhost = ""\n')
    cfg = fs.load_config(tmp_path / 'c/fullstack.toml')
    assert cfg['paths']['workspace'] == (tmp_path / 'work').resolve()
    assert cfg['paths']['env_file'] == Path.home() / 'x/.env'
    assert cfg['gpu']['host'] == '' and cfg['gpu']['rapids'] == '26.10' and cfg['runs']['seeds'] == [7, 11, 23]  # template defaults
    assert cfg['runs']['judge'] == 'nvidia/nemotron-3-ultra-550b-a55b'  # a build.nvidia.com judge: one key for everything
    with pytest.raises(fs.Step):
        fs.load_config(tmp_path / 'missing.toml')


def test_env_file_updates_keep_other_lines_and_comments(tmp_path):
    fs = load()
    env = tmp_path / '.env'
    env.write_text('# keys\nNVIDIA_API_KEY=secret-1 # build\nGPU_HOST=\n\nAUTO_ONTOLOGY_API_URL="http://x"\n')
    assert fs.read_env(env) == {'NVIDIA_API_KEY': 'secret-1', 'GPU_HOST': '', 'AUTO_ONTOLOGY_API_URL': 'http://x'}
    fs.update_env(env, {'GPU_HOST': 'box', 'GPU_PYTHON': '/home/u/rapids/bin/python'})
    text = env.read_text()
    assert text.startswith('# keys\nNVIDIA_API_KEY=secret-1 # build\nGPU_HOST=box\n') and text.endswith('GPU_PYTHON=/home/u/rapids/bin/python\n')
    assert fs.read_env(env)['GPU_HOST'] == 'box' and fs.read_env(env)['AUTO_ONTOLOGY_API_URL'] == 'http://x'


def test_switches_and_arms_follow_the_environment():
    fs = load()
    env = {'NVIDIA_API_KEY': 'k', 'GPU_PYTHON': '/p', 'AUTO_ONTOLOGY_API_URL': 'u'}  # token missing: ontology off
    assert fs.switches_available(env) == ['gpu', 'parse', 'retrieval', 'kumo']
    assert fs.env_u(['ontology']) == ['env', '-u', 'AUTO_ONTOLOGY_API_URL', '-u', 'AUTO_ONTOLOGY_API_TOKEN']
    assert fs.env_u(['gpu']) == ['env', '-u', 'GPU_PYTHON', '-u', 'GPU_HOST']  # prepare_run.py's list: the host too, or ssh still works
    assert fs.env_u(['retrieval']) == [] and fs.env_u(['parse', 'retrieval', 'kumo']) == ['env', '-u', 'NVIDIA_API_KEY']  # shared key
    arms = fs.enterprise_arms(['gpu', 'retrieval'], None)
    assert arms == {'all': ['parse', 'kumo', 'ontology'], 'no-gpu': ['gpu', 'kumo', 'ontology', 'parse'],
                    'no-retrieval': ['kumo', 'ontology', 'parse', 'retrieval']}
    assert list(fs.enterprise_arms(['gpu'], ['no-gpu'])) == ['no-gpu']
    with pytest.raises(fs.Step):
        fs.enterprise_arms(['gpu'], ['no-kumo'])


def test_init_writes_the_config_and_an_env_without_touching_the_example(tmp_path):
    config, env = workspace(tmp_path, [])
    text = config.read_text()
    assert 'env_file = ".env"' in text and 'workspace = "."' in text and '\nrepo = ' not in text
    assert env.read_text() == (EXAMPLE / '.env.example').read_text()
    code, out, _ = fullstack(config, 'init', '--env-file', env)
    assert code == 0 and '[skip] config' in out and '[skip] env' in out and '[todo] manual 1' in out


def test_check_names_the_missing_key_and_never_prints_values(tmp_path):
    config, env = workspace(tmp_path, ['GPU_HOST=rapids-box'])
    code, out, _ = fullstack(config, '--dry-run', 'check')
    assert code == 1 and '[fail] keys: NVIDIA_API_KEY not set' in out and '[skip] ontology' in out
    env.write_text('NVIDIA_API_KEY=secret-value-xyz\nGPU_PYTHON=/home/u/rapids/bin/python\nAUTO_ONTOLOGY_API_URL=http://localhost:3000\nAUTO_ONTOLOGY_API_TOKEN=tok-abc\n')
    code, out, err = fullstack(config, '--dry-run', '--json', 'check', '--only', 'keys,gpu,ontology,docker')
    receipt = json.loads(out[out.index('{'):])
    assert {s['step'] for s in receipt['steps']} == {'keys', 'gpu', 'ontology', 'docker'}
    assert 'secret-value-xyz' not in out + err and 'tok-abc' not in out + err
    code, out, _ = fullstack(config, 'check', '--only', 'laser')
    assert code == 1 and 'unknown checks' in out


def test_run_plans_prepare_each_arm_and_strip_the_variables_of_what_is_off(tmp_path):
    config, env = workspace(tmp_path, ['NVIDIA_API_KEY=k', 'GPU_HOST=rapids-box', 'GPU_PYTHON=/home/u/rapids/bin/python'])
    ws = config.parent
    code, out, _ = fullstack(config, '--dry-run', 'run', 'enterprise', '--seeds', '7', '--arms', 'all,no-gpu')
    assert code == 0, out
    cmds = [l for l in out.splitlines() if l.startswith('$ ')]
    assert cmds[0].startswith('$ python3.12 ') and 'generate_data.py --preset medium --codes opaque --seed 7' in cmds[0]
    assert f'prepare_run.py {ws}/runs/ent-7-all --enterprise {ws}/data/sc-medium-7 --ontology off' in cmds[1]
    assert cmds[2].startswith('$ env -u AUTO_ONTOLOGY_API_URL -u AUTO_ONTOLOGY_API_TOKEN -u NVIDIA_INFERENCE_ENDPOINT -u NVIDIA_INFERENCE_API_KEY python3.12')
    assert 'evals/shared/run_agent.py' in cmds[2] and '--harness pi --no-spinner' in cmds[2]  # the judge's override never reaches the agent
    assert '--checkpoints' in cmds[3] and cmds[4].endswith("--harness pi --no-spinner --continue")
    assert '--gpu off --ontology off' in cmds[5] and cmds[6].startswith('$ env -u GPU_PYTHON -u GPU_HOST -u AUTO_ONTOLOGY_API_URL')
    assert 'score_run.py' in cmds[-1] and f'--json {ws}/results/ent-7-scores.json' in cmds[-1]
    assert not (ws / 'fullstack-state.json').exists() and not (ws / 'results').exists()  # a dry run writes nothing
    code, out, _ = fullstack(config, '--dry-run', 'run', 'simple')
    assert code == 0 and '[ok] run simple: on: gpu, parse, retrieval, kumo' in out and '--judge nvidia/nemotron-3-ultra-550b-a55b' in out
    code, out, _ = fullstack(config, '--dry-run', 'run', 'benchmark', '--seeds', '7')
    assert code == 0 and 'scp -q' in out and '--engine gpu' in out and 'solve_lp.py' in out
    code, out, _ = fullstack(config, '--dry-run', 'run', 'studies', '--seeds', '7')
    assert code == 0 and 'supply-chain-retrieval.json' in out and '[skip] study ontology' in out
    env.write_text('NVIDIA_API_KEY=k\n')
    code, out, _ = fullstack(config, '--dry-run', 'run', 'benchmark')
    assert code == 1 and 'GPU_PYTHON is not in the .env' in out
    code, out, _ = fullstack(config, '--dry-run', 'run', 'enterprise', '--arms', 'no-laser')
    assert code == 1 and 'unknown arms' in out


def test_report_collects_checks_scores_and_benchmark(tmp_path):
    config, env = workspace(tmp_path, ['NVIDIA_API_KEY=k'])
    ws = config.parent
    (ws / 'results/benchmark').mkdir(parents=True)
    (ws / 'results/check.json').write_text(json.dumps({'at': 'now', 'checks': {'keys': {'ok': True, 'detail': 'set'}, 'gpu': {'ok': False, 'detail': 'no host'}}}))
    (ws / 'results/ent-7-scores.md').write_text('# Enterprise scores\n\nData: x.\n\n| run | score |\n| --- | --- |\n| all | 17/17 |\n')
    for engine, s in (('cpu', 10.0), ('gpu', 2.5)):  # the layout gpu/benchmark.py writes: warm_s is the list, warm_median_s the number
        (ws / f'results/benchmark/bench-{engine}.json').write_text(json.dumps({'repeats': 3, 'stages': {'forecast': {
            'first_s': s * 2, 'warm_s': [s, s, s], 'warm_median_s': s, 'digest': {}}}}))
    (ws / 'results/benchmark/bench-cuopt.json').write_text(json.dumps({'status': 'Optimal', 'objective': -3.0, 'agrees': True, 'solve_s': 0.4}))
    (ws / 'fullstack-state.json').write_text(json.dumps({'run benchmark': {'ok': True, 'detail': 'seed 7', 'at': '2026-11-16T12:00:00+0000'}}))
    code, out, _ = fullstack(config, 'report')
    assert code == 0
    report = (ws / 'REPORT.md').read_text()
    assert '| keys | ok: set |' in report and '| gpu | fail: no host |' in report and '| run benchmark | 2026-11-16T12:00 | seed 7 |' in report
    assert '| all | 17/17 |' in report and '| forecast | 10.0 | 2.5 | 4.0 |' in report and 'agrees with HiGHS: True' in report


def test_gpu_setup_receipt_is_read_from_its_real_output(tmp_path):
    fs = load()
    done = subprocess.run([sys.executable, str(SCRIPT.parent / 'gpu_setup.py'), '--skip-install', '--json', '--cuda', '12',
                           '--venv', str(tmp_path / 'none')], capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    receipt = fs.last_json(done.stdout)  # printed indented, after the step lines
    assert receipt and receipt['cuda'] == '12' and receipt['python'] is None and 'checks' in receipt
    assert fs.last_json('[ok] a\nnot json\n') is None and fs.last_json('{"python": "/v/bin/python"}\n')['python'] == '/v/bin/python'


def test_a_turn_past_its_time_limit_is_stopped_not_orphaned(tmp_path):
    fs = load()
    marker = tmp_path / 'late'
    r = fs.Runner()
    t0 = time.monotonic()
    code = fs.run_with_time_limit(r, [sys.executable, '-c', f'import time, pathlib; time.sleep(5); pathlib.Path({str(marker)!r}).write_text("x")'],
                                  {}, 0.5)
    assert code is None and time.monotonic() - t0 < 4
    time.sleep(0.2)
    assert not marker.exists()  # terminated, so it never got to write
    assert fs.run_with_time_limit(r, [sys.executable, '-c', 'raise SystemExit(3)'], {}, 5) == 3


def test_judge_endpoint_follows_the_judge_client_rule():
    fs = load()
    assert fs.judge_endpoint({'NVIDIA_API_KEY': 'k'}) == ('https://integrate.api.nvidia.com/v1', 'k', 'build.nvidia.com')
    assert fs.judge_endpoint({'NVIDIA_API_KEY': 'k', 'NVIDIA_INFERENCE_ENDPOINT': 'https://x/v1'})[2] == 'build.nvidia.com'  # needs both
    assert fs.judge_endpoint({'NVIDIA_API_KEY': 'k', 'NVIDIA_INFERENCE_ENDPOINT': 'https://x/v1', 'NVIDIA_INFERENCE_API_KEY': 'j'}) == (
        'https://x/v1', 'j', 'NVIDIA_INFERENCE_ENDPOINT')


def test_checks_retry_a_dropped_connection_and_probe_kumo_on_its_route(tmp_path, monkeypatch):
    fs = load()
    calls = []
    replies = iter([(0, 'reset'), (200, '{}'), (422, '{}')])
    monkeypatch.setattr(fs, 'http', lambda url, *a, **k: calls.append(url) or next(replies))
    monkeypatch.setattr(fs.time, 'sleep', lambda s: None)
    cfg = {'paths': {'env_file': tmp_path / '.env'}, 'runs': {'judge': ''}}
    assert 'accepted' in fs.check_keys(cfg, {'NVIDIA_API_KEY': 'k'}, fs.Runner())  # the first call dropped, the retry answered
    assert calls[0] == calls[1] and calls[0].endswith('/embeddings')
    monkeypatch.setattr(fs.Runner, 'sh', lambda self, cmd, **k: subprocess.CompletedProcess(cmd, 0, '1.0.2', ''))
    assert 'accepts the key' in fs.check_kumo(cfg, {'NVIDIA_API_KEY': 'k'}, fs.Runner())
    assert calls[2] == 'https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational/predictions'
