#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write a GPU probe receipt: device, driver, RAPIDS versions, and the cudf.pandas fallbacks of a script run.

  python3 utilities/gpu_probe.py --output receipts/gpu-probe.json [--script scripts/analysis.py [-- ARG ...]]

The receipt follows the receipt contract (tool, library identity and versions, inputs, outputs, started_utc, seconds): the device name,
driver and memory from nvidia-smi, the cudf, cupy and nx-cugraph versions, whether cudf.pandas can be imported, and
`backend` as "cudf.pandas <version>". With --script the script runs in a subprocess of this file that installs
cudf.pandas before pandas is imported (the in-process form of `python -m cudf.pandas script.py`) with
NX_CUGRAPH_AUTOCONFIG=True, inside cudf.pandas's Profiler (the machinery behind `python -m cudf.pandas --profile`);
the receipt records per pandas function how many calls ran on the GPU and how many fell back to the CPU, the total
fallback count, the functions that fell back, and `fell_back` as a plain yes or no. Cite the receipt in any answer that
claims a GPU ran. Without cudf the probe exits 1 with a message that the GPU arm is blocked and writes nothing, so a CPU
run can never carry a GPU receipt. Untested on a GPU host so far (this machine has no NVIDIA GPU): the Profiler's
per-function structure is read defensively (lists of call times or plain counts) and the raw structure is kept in the
receipt to confirm on the L40S.
"""
import argparse
import importlib.util
import json
import os
import runpy
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


def nvidia_smi():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,compute_cap', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'error': f'nvidia-smi unavailable: {exc}'}
    lines = [x.strip() for x in out.stdout.strip().splitlines() if x.strip()]
    if out.returncode != 0 or not lines:
        return {'error': f'nvidia-smi exit {out.returncode}: {out.stderr.strip()[:200]}'}
    parts = [p.strip() for p in lines[0].split(',')]
    return {'name': parts[0], 'driver': parts[1] if len(parts) > 1 else None, 'memory_total': parts[2] if len(parts) > 2 else None,
            'compute_capability': parts[3] if len(parts) > 3 else None, 'gpus': len(lines)}


def version_of(*names):
    from importlib.metadata import PackageNotFoundError, version
    for name in names:
        try:
            return version(name)
        except PackageNotFoundError:
            continue
    return None


def profile_worker(script, args, result_path):
    """Runs in the subprocess: cudf.pandas first, then the script under the Profiler; writes the per-function stats."""
    os.environ.setdefault('NX_CUGRAPH_AUTOCONFIG', 'True')
    try:
        from cuda.pathfinder import load_nvidia_dynamic_lib
        load_nvidia_dynamic_lib('nvrtc')
    except Exception:  # noqa: BLE001  the wheels may resolve it on their own
        pass
    import cudf.pandas
    cudf.pandas.install()
    from cudf.pandas.profiler import Profiler
    sys.argv = [script, *args]
    sys.path.insert(0, str(Path(script).resolve().parent))
    error = None
    started = time.perf_counter()
    with Profiler() as profiler:
        try:
            runpy.run_path(script, run_name='__main__')
        except SystemExit as exc:
            if exc.code not in (None, 0):
                error = f'script exited {exc.code}'
        except Exception as exc:  # noqa: BLE001  the receipt must still record what ran
            error = f'{type(exc).__name__}: {exc}'
    seconds = time.perf_counter() - started
    per_function = {}
    for name, stats in dict(profiler.per_function_stats).items():
        entry = {}
        for side in ('gpu', 'cpu'):
            value = stats.get(side) if isinstance(stats, dict) else None
            if isinstance(value, (list, tuple)):
                entry[f'{side}_calls'] = len(value)
                entry[f'{side}_seconds'] = round(float(sum(value)), 4)
            elif isinstance(value, (int, float)):
                entry[f'{side}_calls'] = int(value)
            else:
                entry[f'{side}_calls'] = None
        entry['raw'] = repr(stats)[:300]
        per_function[str(name)] = entry
    fallback_calls = sum(e['cpu_calls'] or 0 for e in per_function.values())
    Path(result_path).write_text(json.dumps({
        'mechanism': 'cudf.pandas.install() before pandas import (the in-process form of python -m cudf.pandas), cudf.pandas.profiler.Profiler '
                     'around runpy.run_path; NX_CUGRAPH_AUTOCONFIG=True',
        'cudf_pandas_loaded': bool(getattr(cudf.pandas, 'LOADED', False)), 'script_seconds': round(seconds, 3), 'script_error': error,
        'fallback_calls': int(fallback_calls), 'functions_fell_back': sorted(n for n, e in per_function.items() if e['cpu_calls']),
        'gpu_calls': int(sum(e['gpu_calls'] or 0 for e in per_function.values())), 'per_function': per_function}) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', type=Path, help='receipt path (refused if it exists)')
    ap.add_argument('--script', type=Path, help='a script to run under cudf.pandas with the profiler')
    ap.add_argument('args', nargs='*', help='arguments for the script (after --)')
    ap.add_argument('--profile-worker', nargs=2, metavar=('SCRIPT', 'RESULT'), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.profile_worker:
        profile_worker(a.profile_worker[0], a.args, a.profile_worker[1])
        return 0
    if not a.output:
        ap.error('--output is required')
    if a.output.exists():
        ap.error(f'{a.output} exists; choose a fresh path')
    if importlib.util.find_spec('cudf') is None:
        sys.exit('GPU arm blocked: cudf is not importable in this Python (utilities/requirements-gpu.txt). No receipt written; '
                 'report the GPU arm as blocked and label every result a CPU control.')
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    import cudf
    receipt = {'tool': 'gpu_probe', 'backend': f'cudf.pandas {cudf.__version__}', 'endpoint': None, 'started_utc': started_utc,
               'device': nvidia_smi(),
               'library': {'cudf': cudf.__version__, 'cupy': version_of('cupy-cuda12x', 'cupy-cuda13x', 'cupy'),
                           'nx_cugraph': version_of('nx-cugraph-cu12', 'nx-cugraph-cu13', 'nx-cugraph'),
                           'cudf_pandas_available': importlib.util.find_spec('cudf.pandas') is not None,
                           'nx_cugraph_importable': importlib.util.find_spec('nx_cugraph') is not None},
               'inputs': {'script': str(a.script) if a.script else None, 'args': a.args}, 'outputs': None, 'fell_back': None}
    if a.script:
        if not a.script.exists():
            sys.exit(f'{a.script} not found')
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / 'profile.json'
            cmd = [sys.executable, str(Path(__file__).resolve()), '--profile-worker', str(a.script), str(result), *a.args]
            proc = subprocess.run(cmd, env={**os.environ, 'NX_CUGRAPH_AUTOCONFIG': 'True'}, text=True, capture_output=True)
            sys.stderr.write(proc.stderr)
            if not result.exists():
                sys.exit(f'profiled run failed (exit {proc.returncode}); no receipt written. Report the GPU arm as blocked.')
            receipt['outputs'] = json.loads(result.read_text())
            receipt['outputs']['stdout_tail'] = proc.stdout[-2000:]
            receipt['fell_back'] = receipt['outputs']['fallback_calls'] > 0
    receipt['seconds'] = round(time.perf_counter() - started, 3)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps({'device': receipt['device'].get('name'), 'backend': receipt['backend'], 'fell_back': receipt['fell_back'],
                      'fallback_calls': (receipt['outputs'] or {}).get('fallback_calls'), 'receipt': str(a.output)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
