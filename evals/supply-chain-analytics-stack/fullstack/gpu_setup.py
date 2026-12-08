#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install RAPIDS and cuOpt into a venv on a Linux GPU machine and prove that each one runs on the GPU.

  python3 evals/supply-chain-analytics-stack/fullstack/gpu_setup.py [--venv ~/rapids] [--rapids 26.10] [--cuda 12|13] [--json]
  python3 evals/supply-chain-analytics-stack/fullstack/gpu_setup.py --skip-install [--json]
  python3 evals/supply-chain-analytics-stack/fullstack/gpu_setup.py --dry-run

Reads the GPU and driver with nvidia-smi, installs uv when it is missing, creates VENV with Python 3.12 and installs the
pinned cudf, cuml, nx-cugraph and cuopt wheels from pypi.nvidia.com with networkx, scikit-learn and scipy. Then it runs
one check per library in a child process with the venv's python: cudf.pandas proxies pandas, nx-cugraph runs PageRank,
cuopt imports, cuml.accel runs Ridge.fit and KMeans.fit on the GPU, and sys.executable points into the venv. Each step
prints one [ok], [fail] or [skip] line with its evidence and, on failure, the fix. Steps already done (uv present, venv
present, packages present) are skipped, so rerunning is safe; --skip-install runs only the checks; --dry-run prints
the commands one per line and runs nothing; --json adds a receipt at the end. Exit 0 only when every check passes.

Driver rule: 580 or newer selects the -cu13 wheels, 535 to 579 the -cu12 wheels, older is refused; --cuda overrides.
--rapids defaults to 26.10, which the reference machine ran; 26.2 is what the repository's cuOpt code was tested on.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

NVIDIA_SMI = ['nvidia-smi', '--query-gpu=name,compute_cap,driver_version,memory.total', '--format=csv,noheader']
UV_INSTALL = ['sh', '-c', 'curl -LsSf https://astral.sh/uv/install.sh | sh']
UV_HOME = Path(os.environ.get('UV_INSTALL_DIR') or '~/.local/bin').expanduser() / 'uv'  # where the installer puts it
INDEX = ['--extra-index-url=https://pypi.nvidia.com', '--index-strategy', 'unsafe-best-match']
RAPIDS = ('cudf', 'cuml', 'nx-cugraph', 'cuopt')
EXTRAS = ('networkx', 'scikit-learn', 'scipy')
CUDF_ARGS = ['-m', 'cudf.pandas', '-c', 'import pandas; print(pandas)']
NX_ARGS = ['-c', "from cuda.pathfinder import load_nvidia_dynamic_lib; load_nvidia_dynamic_lib('nvrtc'); "  # as the benchmark does:
                 "import networkx as nx; print(nx.pagerank(nx.karate_club_graph(), backend='cugraph')[0])"]  # else libcugraph fails to load
NX_ENV = {'NX_CUGRAPH_AUTOCONFIG': 'True'}
CUOPT_ARGS = ['-c', 'import cuopt; print(cuopt.__version__)']
ACCEL_ARGS = ['-m', 'cuml.accel', '-v']
SYS_ARGS = ['-c', 'import sys; print(sys.executable)']
ACCEL_SCRIPT = """\
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge

rng = np.random.default_rng(0)
x = rng.random((200000, 20), dtype=np.float32)
y = x @ rng.random(20, dtype=np.float32)
Ridge().fit(x, y)
KMeans(n_clusters=8, n_init=1, random_state=0).fit(x)
print('done')
"""
ACCEL_LINE = re.compile(r'cuml\.accel.*?`([\w.]+)`.*?(ran on GPU|falling back to CPU|ran on CPU)')
ACCEL_WANTED = ('Ridge.fit', 'KMeans.fit')


def report(status, name, detail, fix=None):
    print(f'[{status}] {name}: {detail}', flush=True)
    if fix:
        print(f'  fix: {fix}', flush=True)


def display(args, env=None):
    prefix = ''.join(f'{k}={v} ' for k, v in (env or {}).items())
    return prefix + shlex.join(str(a) for a in args)


def last_line(text):
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ''


def run_command(args, env=None, timeout=None):
    """One child process with its output captured; returns (exit code, stdout, stderr). The tests replace this."""
    try:
        done = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, timeout=timeout)
    except FileNotFoundError as error:
        return 127, '', str(error)
    except subprocess.TimeoutExpired:
        return 124, '', f'timed out after {timeout} s'
    return done.returncode, done.stdout, done.stderr


def run_venv(venv, args, env=None, timeout=900):
    """The venv's python with args; env adds variables to the inherited environment."""
    return run_command([venv / 'bin' / 'python', *args], env={**os.environ, **(env or {})}, timeout=timeout)


def install_step(args):
    """One install command with its output left on the terminal; returns the exit code (127 when the program is missing)."""
    try:
        return subprocess.run([str(a) for a in args]).returncode
    except FileNotFoundError:
        return 127


def cuda_for_driver(driver_version):
    """CUDA major of the wheels to install: 580 or newer gives 13, 535 to 579 gives 12, older raises ValueError."""
    m = re.match(r'\s*(\d+)', str(driver_version))
    if not m:
        raise ValueError(f'driver version {driver_version!r} is not a number (nvidia-smi gave no driver); pass --cuda 12|13')
    major = int(m.group(1))
    if major >= 580:
        return '13'
    if major >= 535:
        return '12'
    raise ValueError(f'driver {driver_version} is older than 535, the oldest the -cu12 wheels support; '
                     'upgrade the NVIDIA driver (580 or newer for the -cu13 wheels)')


def read_gpu():
    """The first GPU as a dict, or (None, error) when nvidia-smi is unavailable or gives nothing."""
    code, out, err = run_command(NVIDIA_SMI, timeout=60)
    first = out.strip().splitlines()[0] if code == 0 and out.strip() else ''
    fields = [f.strip() for f in first.split(',')]
    if len(fields) != 4:
        return None, last_line(err) or last_line(out) or 'nvidia-smi gave no GPU'
    return dict(zip(('name', 'compute_cap', 'driver_version', 'memory_total'), fields)), None


def choose_cuda(gpu, error, override):
    """Report the gpu step and return the CUDA major, or None when the driver is refused or unknown."""
    if gpu is None:
        if override is None:
            report('fail', 'gpu', error, 'install the NVIDIA driver (535 or newer) so nvidia-smi works, or pass --cuda 12|13')
            return None
        report('skip', 'gpu', f'{error}; using --cuda {override}')
        return override
    detail = f"{gpu['name']}, cc {gpu['compute_cap']}, driver {gpu['driver_version']}, {gpu['memory_total']}"
    if override:
        report('ok', 'gpu', f'{detail}; --cuda {override}')
        return override
    try:
        cuda = cuda_for_driver(gpu['driver_version'])
    except ValueError as refused:
        report('fail', 'gpu', detail, str(refused))
        return None
    report('ok', 'gpu', f'{detail}; -cu{cuda} wheels')
    return cuda


def find_uv():
    return shutil.which('uv') or (str(UV_HOME) if UV_HOME.exists() else None)


def packages(cuda, rapids):
    return [f'{name}-cu{cuda}=={rapids}.*' for name in RAPIDS] + list(EXTRAS)


def packages_present(venv):
    sites = sorted(venv.glob('lib/python3*/site-packages'))
    return bool(sites) and all((sites[-1] / name.replace('-', '_')).is_dir() for name in RAPIDS)


def install_plan(venv, cuda, rapids, uv):
    """The install steps still to do as (name, args, detail when done); uv is its path, or None to install it first."""
    steps = []
    if uv is None:
        steps.append(('uv', UV_INSTALL, f'installed to {UV_HOME}'))
        uv = UV_HOME
    if not (venv / 'bin' / 'python').exists():
        steps.append(('venv', [uv, 'venv', venv, '--python', '3.12'], f'created {venv} with Python 3.12'))
    if not packages_present(venv):
        pinned = packages(cuda, rapids)
        steps.append(('packages', [uv, 'pip', 'install', '--python', venv / 'bin' / 'python', *INDEX, *pinned],
                      f'installed {", ".join(pinned[:len(RAPIDS)])}'))
    return steps


def install(venv, cuda, rapids):
    """Run the install steps not already done; returns True when the venv holds the packages."""
    uv = find_uv()
    steps = install_plan(venv, cuda, rapids, uv)
    pending = {name for name, _, _ in steps}
    skipped = {'uv': f'{uv}', 'venv': f'{venv} exists', 'packages': f'{", ".join(RAPIDS)} present in {venv}'}
    fixes = {'uv': 'install uv by hand (https://docs.astral.sh/uv/) so that uv is on PATH or at ~/.local/bin/uv',
             'venv': 'check that uv can download Python 3.12 (network) and that the --venv parent is writable',
             'packages': 'check that pypi.nvidia.com is reachable and the --cuda major matches the driver; '
                         'pass --cuda 12 on a driver below 580'}
    for name in skipped:
        if name not in pending:
            report('skip', name, skipped[name])
    for name, args, detail in steps:
        print(f'  $ {display(args)}', flush=True)
        code = install_step(args)
        if code != 0:
            report('fail', name, f'exited {code}', fixes[name])
            return False
        report('ok', name, detail)
    return True


def accel_calls(log_text):
    """{function: 'GPU' | 'CPU'} from cuml.accel -v log lines such as "[cuml.accel] `Ridge.fit` ran on GPU"."""
    calls = {}
    for line in log_text.splitlines():
        found = ACCEL_LINE.search(line)
        if found:
            calls[found.group(1)] = 'GPU' if found.group(2) == 'ran on GPU' else 'CPU'
    return calls


def check_cudf_pandas(venv):
    code, out, err = run_venv(venv, CUDF_ARGS)
    line = last_line(out)
    ok = code == 0 and 'cudf' in line
    return ok, line if ok else (last_line(err) or line or f'exited {code}'), \
        'pandas was not proxied by cudf; reinstall cudf-cuNN into the venv (rerun without --skip-install)'


def check_nx_cugraph(venv):
    code, out, err = run_venv(venv, NX_ARGS, NX_ENV)
    line = last_line(out)
    ok = code == 0 and bool(re.fullmatch(r'[-+]?\d+(\.\d*)?([eE][-+]?\d+)?', line))
    fix = ('the CUDA libraries did not load (libcugraph or NVRTC): install the CUDA toolkit for this CUDA major, then rerun'
           if 'nvrtc' in (out + err).lower() or 'libcugraph' in (out + err).lower()
           else 'reinstall nx-cugraph-cuNN into the venv and check the driver')
    return ok, f'pagerank[0] = {line}' if ok else (last_line(err) or line or f'exited {code}'), fix


def check_cuopt(venv):
    code, out, err = run_venv(venv, CUOPT_ARGS)
    line = last_line(out)
    ok = code == 0 and bool(line)
    return ok, f'cuopt {line}' if ok else (last_line(err) or f'exited {code}'), \
        'reinstall cuopt-cuNN into the venv; the cuda major must match the driver'


def check_cuml_accel(venv):
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / 'cuml_check.py'
        script.write_text(ACCEL_SCRIPT)
        code, out, err = run_venv(venv, [*ACCEL_ARGS, script], timeout=1800)
    calls = accel_calls(out + '\n' + err)
    ok = code == 0 and all(calls.get(name) == 'GPU' for name in ACCEL_WANTED)
    detail = (', '.join(f'{name} {calls.get(name, "not logged")}' for name in ACCEL_WANTED) if calls
              else (last_line(err) or f'no cuml.accel lines in the log (exited {code})'))
    return ok, detail, ('cuml.accel fell back to CPU or logged nothing; check that cuml-cuNN matches the driver '
                        'and that the GPU has free memory (nvidia-smi)')


def check_interpreter(venv):
    code, out, err = run_venv(venv, SYS_ARGS)
    line = last_line(out)
    ok = code == 0 and bool(line) and Path(line).is_relative_to(venv)
    return ok, line if ok else (last_line(err) or line or f'exited {code}'), \
        f'the venv python at {venv / "bin" / "python"} does not report itself inside {venv}; recreate the venv'


CHECKS = [('cudf.pandas', check_cudf_pandas), ('nx-cugraph', check_nx_cugraph), ('cuopt', check_cuopt),
          ('cuml.accel', check_cuml_accel), ('interpreter', check_interpreter)]


def run_checks(venv):
    results = {}
    for name, check in CHECKS:
        ok, detail, fix = check(venv)
        report('ok' if ok else 'fail', name, detail, None if ok else fix)
        results[name] = {'ok': ok, 'detail': detail}
    return results


def command_plan(venv, cuda, rapids):
    """Every command a run would execute, one string each, for --dry-run."""
    py = venv / 'bin' / 'python'
    lines = [display(NVIDIA_SMI)] + [display(args) for _, args, _ in install_plan(venv, cuda, rapids, find_uv())]
    lines += [display([py, *CUDF_ARGS]), display([py, *NX_ARGS], NX_ENV), display([py, *CUOPT_ARGS]),
              display([py, *ACCEL_ARGS, 'cuml_check.py']), display([py, *SYS_ARGS])]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--venv', type=Path, default=Path('~/rapids'), help='where to create the venv (default ~/rapids)')
    ap.add_argument('--rapids', default='26.10', help='RAPIDS release to pin, as R in R.* (default 26.10)')
    ap.add_argument('--cuda', choices=['12', '13'], help='wheel suffix -cuNN; default follows the driver')
    ap.add_argument('--skip-install', action='store_true', help='run only the checks')
    ap.add_argument('--dry-run', action='store_true', help='print the commands, one per line, and run nothing')
    ap.add_argument('--json', action='store_true', help='print a JSON receipt after the step lines')
    a = ap.parse_args(argv)
    venv = a.venv.expanduser().absolute()
    if a.dry_run:
        print('\n'.join(command_plan(venv, a.cuda or 'NN', a.rapids)))
        return 0
    gpu, error = read_gpu()
    cuda = choose_cuda(gpu, error, a.cuda)
    if cuda is None:
        return 2
    results = {}
    if a.skip_install or install(venv, cuda, a.rapids):
        results = run_checks(venv)
    passed = bool(results) and all(r['ok'] for r in results.values())
    if a.json:
        interpreter = results.get('interpreter', {})
        receipt = {'gpu': gpu, 'cuda': cuda, 'rapids': a.rapids, 'venv': str(venv),
                   'python': interpreter['detail'] if interpreter.get('ok') else None, 'checks': results}
        print(json.dumps(receipt, indent=1), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
