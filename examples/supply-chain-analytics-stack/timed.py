#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one analysis script and append one line about it to outputs/timings.jsonl.

  python3.12 timed.py scripts/q4_allocate.py [args...]
  $GPU_PYTHON -m cudf.pandas timed.py scripts/q4_allocate.py     # an accelerator wraps the wrapper

The line records the script, its wall-clock seconds and exit code, the libraries it loaded (so cuDF, cuML, cuGraph or
cuOpt show up only when they ran), and the seconds spent waiting on each remote host (hosted models, counted over
http.client, which urllib and requests use). Scoring reads time only from this file, never from the outputs.
"""
import http.client
import json
import os
import runpy
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
LIBRARIES = ('cudf', 'cudf.pandas', 'cuml', 'cuml.accel', 'cugraph', 'nx_cugraph', 'cuopt',
             'pandas', 'polars', 'numpy', 'sklearn', 'networkx', 'scipy', 'torch')
remote = {}


def watch_http():
    putrequest, getresponse = http.client.HTTPConnection.putrequest, http.client.HTTPConnection.getresponse

    def started(self, *args, **kwargs):
        self._timed_t0 = time.perf_counter()
        return putrequest(self, *args, **kwargs)

    def answered(self, *args, **kwargs):
        try:
            return getresponse(self, *args, **kwargs)
        finally:
            t0, self._timed_t0 = getattr(self, '_timed_t0', None), None
            if t0 is not None:
                host = remote.setdefault(self.host, {'calls': 0, 'seconds': 0.0})
                host['calls'] += 1
                host['seconds'] += time.perf_counter() - t0

    http.client.HTTPConnection.putrequest, http.client.HTTPConnection.getresponse = started, answered


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        sys.exit(__doc__)
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))  # as `python script.py` would
    watch_http()
    code, started = 0, time.perf_counter()
    try:
        runpy.run_path(script, run_name='__main__')
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
        raise
    except BaseException:
        code = 1
        raise
    finally:
        seconds = time.perf_counter() - started
        loaded = {name: str(getattr(sys.modules[name], '__version__', '') or '') for name in LIBRARIES if name in sys.modules}
        record = {'script': os.path.relpath(os.path.abspath(script), RUN), 'seconds': round(seconds, 3), 'exit': code,
                  'libraries': loaded, 'remote': {h: {'calls': v['calls'], 'seconds': round(v['seconds'], 3)} for h, v in remote.items()},
                  'python': sys.version.split()[0], 'finished': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        (RUN / 'outputs').mkdir(exist_ok=True)
        with open(RUN / 'outputs' / 'timings.jsonl', 'a') as f:
            f.write(json.dumps(record) + '\n')
        print(f"timed.py: {record['script']} {record['seconds']} s, exit {code}", file=sys.stderr)


if __name__ == '__main__':
    main()
