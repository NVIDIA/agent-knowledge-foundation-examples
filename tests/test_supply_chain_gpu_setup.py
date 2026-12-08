# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""gpu_setup.py without a GPU: the driver rule, the cuml.accel log parser, the dry-run plan and the JSON receipt."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'evals/supply-chain-analytics-stack/fullstack/gpu_setup.py'

GPU_LOG = """\
[cuml.accel] Accelerator installed.
[cuml.accel] `Ridge.fit` ran on GPU
some unrelated warning: `KMeans.fit` is slow
[cuml.accel] `KMeans.fit` ran on GPU
done
"""
FALLBACK_LOG = GPU_LOG.replace('`KMeans.fit` ran on GPU', '`KMeans.fit` falling back to CPU: unsupported parameter')


def load():
    spec = importlib.util.spec_from_file_location('gpu_setup', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gpu_setup = load()


def fake_runner(venv, accel_log=GPU_LOG, driver='580.65.06'):
    """A run_command that answers every command the script issues without a GPU, checking what it was asked."""
    def run_command(args, env=None, timeout=None):
        args = [str(a) for a in args]
        if args[0] == 'nvidia-smi':
            return 0, f'NVIDIA H100 80GB HBM3, 9.0, {driver}, 81559 MiB\n', ''
        assert args[0] == str(venv / 'bin' / 'python'), args
        if args[1:3] == ['-m', 'cudf.pandas']:
            return 0, "<module 'pandas' from '/v/lib/python3.12/site-packages/cudf/pandas/__init__.py'>\n", ''
        if 'pagerank' in args[-1]:
            assert env is not None and env.get('NX_CUGRAPH_AUTOCONFIG') == 'True'
            return 0, '0.09700181758983709\n', ''
        if 'cuopt' in args[-1]:
            return 0, '26.10.0\n', ''
        if args[1:3] == ['-m', 'cuml.accel']:
            assert args[3] == '-v' and Path(args[4]).read_text().count('.fit(') == 2
            return 0, 'done\n', accel_log
        if 'sys.executable' in args[-1]:
            return 0, f'{venv}/bin/python\n', ''
        raise AssertionError(args)
    return run_command


def receipt_of(out):
    text, body = out.split('\n{', 1)
    return text, json.loads('{' + body)


@pytest.mark.parametrize('driver, cuda', [('579', '12'), ('580', '13'), ('535', '12'), ('580.65.06', '13'), ('575.57.08', '12')])
def test_driver_selects_the_cuda_major(driver, cuda):
    assert gpu_setup.cuda_for_driver(driver) == cuda


def test_old_driver_is_refused():
    with pytest.raises(ValueError, match='534'):
        gpu_setup.cuda_for_driver('534')


def test_accel_calls_reads_gpu_and_cpu_lines_and_ignores_the_rest():
    assert gpu_setup.accel_calls(GPU_LOG) == {'Ridge.fit': 'GPU', 'KMeans.fit': 'GPU'}
    assert gpu_setup.accel_calls(FALLBACK_LOG) == {'Ridge.fit': 'GPU', 'KMeans.fit': 'CPU'}
    assert gpu_setup.accel_calls('nothing here\n`Ridge.fit` without the prefix\n') == {}


def test_dry_run_prints_the_plan_and_runs_nothing(monkeypatch, tmp_path, capsys):
    venv = tmp_path / 'rapids'
    monkeypatch.setattr(gpu_setup, 'run_command', lambda *a, **k: pytest.fail('dry run executed a command'))
    monkeypatch.setattr(gpu_setup, 'install_step', lambda *a, **k: pytest.fail('dry run executed an install step'))
    monkeypatch.setattr(gpu_setup, 'find_uv', lambda: None)
    code = gpu_setup.main(['--dry-run', '--cuda', '12', '--rapids', '26.2', '--venv', str(venv)])
    lines = capsys.readouterr().out.strip().splitlines()
    assert code == 0 and not venv.exists()
    assert lines[0].startswith('nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total')
    assert any('astral.sh/uv/install.sh' in line for line in lines)
    assert any(line.endswith(f'venv {venv} --python 3.12') for line in lines)
    install = next(line for line in lines if 'pip install' in line)
    for package in ('cudf-cu12==26.2.*', 'cuml-cu12==26.2.*', 'nx-cugraph-cu12==26.2.*', 'cuopt-cu12==26.2.*',
                    'networkx', 'scikit-learn', 'scipy', '--extra-index-url=https://pypi.nvidia.com',
                    '--index-strategy unsafe-best-match', str(venv / 'bin' / 'python')):
        assert package in install, package
    checks = [line for line in lines if line.startswith(f'{venv}/bin/python') or line.startswith('NX_CUGRAPH_AUTOCONFIG=True')]
    assert len(checks) == 5
    assert any('-m cudf.pandas' in line for line in checks)
    assert any(line.startswith('NX_CUGRAPH_AUTOCONFIG=True') and 'cugraph' in line for line in checks)
    assert any('-m cuml.accel -v' in line for line in checks)
    assert any('sys.executable' in line for line in checks)
    assert not any('readlink' in line for line in lines)


def test_dry_run_without_cuda_leaves_the_suffix_open(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(gpu_setup, 'run_command', lambda *a, **k: pytest.fail('dry run executed a command'))
    monkeypatch.setattr(gpu_setup, 'find_uv', lambda: '/usr/bin/uv')
    assert gpu_setup.main(['--dry-run', '--venv', str(tmp_path / 'rapids')]) == 0
    out = capsys.readouterr().out
    assert 'cudf-cuNN==26.10.*' in out and 'astral.sh' not in out and '/usr/bin/uv venv' in out


def test_install_plan_skips_what_is_already_there(tmp_path):
    venv = tmp_path / 'rapids'
    assert [name for name, _, _ in gpu_setup.install_plan(venv, '13', '26.10', None)] == ['uv', 'venv', 'packages']
    (venv / 'bin').mkdir(parents=True)
    (venv / 'bin' / 'python').write_text('')
    assert [name for name, _, _ in gpu_setup.install_plan(venv, '13', '26.10', '/usr/bin/uv')] == ['packages']
    for name in ('cudf', 'cuml', 'nx_cugraph', 'cuopt'):
        (venv / 'lib' / 'python3.12' / 'site-packages' / name).mkdir(parents=True)
    assert gpu_setup.install_plan(venv, '13', '26.10', '/usr/bin/uv') == []


def test_json_receipt_when_every_check_passes(monkeypatch, tmp_path, capsys):
    venv = tmp_path / 'rapids'
    monkeypatch.setattr(gpu_setup, 'run_command', fake_runner(venv))
    monkeypatch.setattr(gpu_setup, 'install_step', lambda *a, **k: pytest.fail('--skip-install ran an install step'))
    code = gpu_setup.main(['--skip-install', '--json', '--venv', str(venv)])
    text, receipt = receipt_of(capsys.readouterr().out)
    assert code == 0
    assert set(receipt) == {'gpu', 'cuda', 'rapids', 'venv', 'python', 'checks'}
    assert receipt['gpu'] == {'name': 'NVIDIA H100 80GB HBM3', 'compute_cap': '9.0', 'driver_version': '580.65.06',
                              'memory_total': '81559 MiB'}
    assert receipt['cuda'] == '13' and receipt['rapids'] == '26.10' and receipt['venv'] == str(venv)
    assert receipt['python'] == f'{venv}/bin/python'
    assert set(receipt['checks']) == {'cudf.pandas', 'nx-cugraph', 'cuopt', 'cuml.accel', 'interpreter'}
    assert all(set(c) == {'ok', 'detail'} and c['ok'] for c in receipt['checks'].values())
    assert 'cudf' in receipt['checks']['cudf.pandas']['detail']
    assert receipt['checks']['cuml.accel']['detail'] == 'Ridge.fit GPU, KMeans.fit GPU'
    lines = text.splitlines()
    assert lines[0].startswith('[ok] gpu: NVIDIA H100 80GB HBM3') and '-cu13' in lines[0]
    assert sum(line.startswith('[ok] ') for line in lines) == 6 and not any('[fail]' in line for line in lines)


def test_cpu_fallback_fails_the_run_with_a_fix(monkeypatch, tmp_path, capsys):
    venv = tmp_path / 'rapids'
    monkeypatch.setattr(gpu_setup, 'run_command', fake_runner(venv, accel_log=FALLBACK_LOG))
    code = gpu_setup.main(['--skip-install', '--json', '--cuda', '12', '--venv', str(venv)])
    text, receipt = receipt_of(capsys.readouterr().out)
    assert code == 1
    assert receipt['cuda'] == '12' and receipt['python'] == f'{venv}/bin/python'
    assert receipt['checks']['cuml.accel'] == {'ok': False, 'detail': 'Ridge.fit GPU, KMeans.fit CPU'}
    assert sum(not c['ok'] for c in receipt['checks'].values()) == 1
    assert '[fail] cuml.accel: Ridge.fit GPU, KMeans.fit CPU' in text and '  fix: ' in text


def test_refused_driver_stops_before_the_checks(monkeypatch, tmp_path, capsys):
    venv = tmp_path / 'rapids'
    monkeypatch.setattr(gpu_setup, 'run_command', fake_runner(venv, driver='470.199.02'))
    monkeypatch.setattr(gpu_setup, 'install_step', lambda *a, **k: pytest.fail('refused driver ran an install step'))
    code = gpu_setup.main(['--json', '--venv', str(venv)])
    out = capsys.readouterr().out
    assert code == 2 and '{' not in out
    assert out.startswith('[fail] gpu: NVIDIA H100 80GB HBM3') and 'upgrade the NVIDIA driver' in out


def test_missing_venv_fails_each_check_without_installing(monkeypatch, tmp_path, capsys):
    venv = tmp_path / 'rapids'
    monkeypatch.setattr(gpu_setup, 'run_command', lambda args, env=None, timeout=None:
                        (0, 'GPU, 8.9, 580.0, 1 MiB\n', '') if str(args[0]) == 'nvidia-smi' else (127, '', 'no such file'))
    code = gpu_setup.main(['--skip-install', '--json', '--venv', str(venv)])
    text, receipt = receipt_of(capsys.readouterr().out)
    assert code == 1 and receipt['python'] is None and not venv.exists()
    assert not any(c['ok'] for c in receipt['checks'].values()) and text.count('  fix: ') == 5
