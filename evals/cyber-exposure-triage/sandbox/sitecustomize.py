# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installed into the GPU sandbox image's site-packages (Dockerfile.gpu), so it runs at the start of every Python
process in the sandbox, whatever environment the process was given: CUDA library preloads and cache paths.

The GPU spike on the L40S (2026-11-19) showed that `openshell sandbox exec` does not carry the image's ENV: inside the session
HOME is the run root /sandbox, which the policy keeps read-only, and cupy, numba and the CUDA driver all cache under
HOME by default, so every CUDA call failed with PermissionError on /sandbox/.cupy before any kernel ran. The paths below
are defaults only (setdefault): a caller that sets them keeps its own. /home/sandbox is read-write in base.yaml.
"""
import os

# Second GPU spike finding: libcuvs.so (a libcugraph dependency) links libnvrtc.so.12, which this image has only inside the
# nvidia-cuda-nvrtc-cu12 wheel, off the loader's search path; the RAPIDS loaders swallow the failure and nx-cugraph then
# dies on a bare "libcugraph.so: cannot open". The host venv worked because the Brev box has a system CUDA toolkit. The
# example's gpu_probe.py and gpu_benchmark.py preload nvrtc through cuda-pathfinder for the same reason; this does it for
# every Python process in the image. Failures are ignored here so a CPU-only invocation still starts.
try:
    from cuda.pathfinder import load_nvidia_dynamic_lib as _load
    for _lib in ('nvrtc', 'nvJitLink'):
        try:
            _load(_lib)
        except Exception:  # noqa: BLE001
            pass
except Exception:  # noqa: BLE001
    pass

_HOME = '/home/sandbox'
for _name, _path in (
    ('CUPY_CACHE_DIR', f'{_HOME}/.cupy'),
    ('NUMBA_CACHE_DIR', f'{_HOME}/.numba'),
    ('CUDA_CACHE_PATH', f'{_HOME}/.nv/ComputeCache'),
    ('XDG_CACHE_HOME', f'{_HOME}/.cache'),
):
    os.environ.setdefault(_name, _path)
    try:
        os.makedirs(os.environ[_name], exist_ok=True)
        if not os.access(os.environ[_name], os.W_OK):
            raise OSError('not writable')
    except OSError:
        # third GPU spike finding under test: writes under /home/sandbox were denied inside the sandbox although the base
        # policy grants it read-write; /tmp is a baseline read-write path, so the caches fall back there
        if os.environ[_name] == _path:
            _fallback = '/tmp/sandbox-cache/' + _name.lower()
            try:
                os.makedirs(_fallback, exist_ok=True)
                os.environ[_name] = _fallback
            except OSError:
                pass
