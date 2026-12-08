#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run an analysis script on the GPU when this machine can, unchanged, and record which engine ran it.

  python3.12 utilities/accelerate.py status [--out answers/environment.json]
  python3.12 utilities/accelerate.py run scripts/q2.py [args...] [--engine auto|cpu|gpu]

Write analysis scripts in plain pandas, scikit-learn and NetworkX. `run` installs the RAPIDS accelerators (cudf.pandas,
cuml.accel, nx-cugraph) before the script imports anything when the machine has a usable GPU stack and settings.json
does not say `"gpu": "off"`, so the same script runs on cuDF, cuML and nx-cugraph. Inside the script,
`json.loads(os.environ['ACCELERATE_ENGINE'])` is the engine receipt to copy into the answer (device, the libraries that
ran, and host_gpu_usable: whether this machine could use the GPU). Each run's time is appended to outputs/timings.jsonl.
`status` probes once (one RAPIDS operation in a child process), so `gpu_usable` means the stack works.
"""
import importlib.metadata
import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RAPIDS = {'cudf': 'cudf', 'cuml': 'cuml', 'nx_cugraph': 'nx-cugraph'}


def version(name):
    for dist in importlib.metadata.distributions():
        found = (dist.metadata['Name'] or '').lower().replace('_', '-')
        if found == name or found.startswith(name + '-cu'):
            return dist.version
    return None


def gpu_status(probe=False):
    try:
        listed = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=30)
        present = listed.returncode == 0 and 'GPU' in listed.stdout
        detail = re.sub(r'\s*\(UUID: [^)]*\)', '', listed.stdout.strip().splitlines()[0]) if present else listed.stderr.strip()[:200]
    except (OSError, subprocess.SubprocessError) as error:
        present, detail = False, f'nvidia-smi unavailable: {error}'
    libraries = {name: version(dist) for name, dist in RAPIDS.items() if importlib.util.find_spec(name)}
    usable, error = present and len(libraries) == len(RAPIDS), None
    if usable and probe:  # nx-cugraph needs NVRTC loaded first, as install() does
        code = ("from cuda.pathfinder import load_nvidia_dynamic_lib; load_nvidia_dynamic_lib('nvrtc'); "
                "import cudf, cuml, nx_cugraph; assert int(cudf.Series([1, 2, 3]).sum()) == 6")
        done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300)
        usable, error = done.returncode == 0, (done.stderr.strip().splitlines() or [''])[-1][:300] or None
    return {'python': sys.version.split()[0], 'gpu_present': present, 'gpu_detail': detail, 'rapids': libraries,
            'gpu_usable': usable, 'probe_error': error}


def install():
    """cudf.pandas, cuml.accel and nx-cugraph; must run before pandas, scikit-learn or NetworkX is imported."""
    os.environ.setdefault('NX_CUGRAPH_AUTOCONFIG', 'True')
    from cuda.pathfinder import load_nvidia_dynamic_lib
    load_nvidia_dynamic_lib('nvrtc')
    import cudf.pandas
    cudf.pandas.install()
    import cuml.accel
    cuml.accel.install()


def main():
    args = sys.argv[1:]
    if args[:1] == ['status']:
        text = json.dumps(gpu_status(probe=True), indent=2) + '\n'
        if '--out' in args:
            out = Path(args[args.index('--out') + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text)
        print(text, end='')
        return
    if args[:1] != ['run'] or len(args) < 2:
        sys.exit(__doc__)
    engine = 'auto'
    if '--engine' in args:
        i = args.index('--engine')
        engine, args = args[i + 1], args[:i] + args[i + 2:]
    settings = json.loads((RUN / 'settings.json').read_text()) if (RUN / 'settings.json').exists() else {}
    status = gpu_status()
    device = 'gpu' if engine == 'gpu' or (engine == 'auto' and status['gpu_usable'] and settings.get('gpu') != 'off') else 'cpu'
    if device == 'gpu':
        if not status['gpu_usable']:
            sys.exit('--engine gpu, but this machine has no usable GPU stack')
        install()
    receipt = {'device': device, 'host_gpu_usable': status['gpu_usable'], 'settings_gpu': settings.get('gpu', 'auto'),
               'libraries': ({'pandas': f"cudf.pandas {status['rapids']['cudf']}", 'scikit-learn': f"cuml.accel {status['rapids']['cuml']}",
                              'networkx': f"nx-cugraph {status['rapids']['nx_cugraph']}"} if device == 'gpu' else
                             {lib: version(lib) for lib in ('pandas', 'scikit-learn', 'networkx')})}
    os.environ['ACCELERATE_ENGINE'] = json.dumps(receipt)
    script = args[1]
    sys.argv = [script, *args[2:]]
    started = time.perf_counter()
    try:
        runpy.run_path(script, run_name='__main__')
    finally:
        record = {'script': script, 'device': device, 'seconds': round(time.perf_counter() - started, 3)}
        (RUN / 'outputs').mkdir(exist_ok=True)
        with open(RUN / 'outputs' / 'timings.jsonl', 'a') as f:
            f.write(json.dumps(record) + '\n')
        print(json.dumps({'engine': receipt, **record}), file=sys.stderr)


if __name__ == '__main__':
    main()
