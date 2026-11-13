# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Engine selection: the GPU (RAPIDS) when the machine has a usable one, otherwise the CPU.

`install_gpu_accelerators` is from the Knowledge Foundation market demo's bootstrap.py. RAPIDS' zero-code-change
accelerators only take effect if they are installed before pandas, scikit-learn or NetworkX is imported, so this
module imports only the standard library, and the kit's gpu/benchmark.py calls it before importing anything else.
"""

import importlib.metadata
import importlib.util
import os
import re
import subprocess
import sys

RAPIDS_MODULES = {"cudf": "cudf", "cuml": "cuml", "nx_cugraph": "nx-cugraph"}


def _version(distribution_prefix: str) -> str | None:
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if name == distribution_prefix or name.startswith(distribution_prefix + "-cu"):
            return dist.version
    return None


def _probe() -> dict:
    """Whether RAPIDS really runs here: a child process imports cuDF, cuML and nx-cugraph and does one GPU operation. A
    machine can list a GPU and have the packages installed yet fail to initialize CUDA (a driver or CUDA-version mismatch)."""
    code = ("from cuda.pathfinder import load_nvidia_dynamic_lib; load_nvidia_dynamic_lib('nvrtc'); "  # as install_gpu_accelerators
            "import cudf, cuml, nx_cugraph; assert int(cudf.Series([1, 2, 3]).sum()) == 6")
    try:
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"[:300]}
    lines = done.stderr.strip().splitlines()
    return {"ok": done.returncode == 0, "error": None if done.returncode == 0 else (lines[-1] if lines else "exit " + str(done.returncode))[:300]}


def gpu_status(probe: bool = False) -> dict:
    """What this machine offers: an NVIDIA GPU the driver can use, and the RAPIDS modules. Without importing pandas.
    `probe=True` also runs RAPIDS once, so `gpu_usable` means the stack works, not just that it is installed."""
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        gpu_present = listed.returncode == 0 and "GPU" in listed.stdout
        detail = listed.stdout.strip().splitlines()[0] if gpu_present else (listed.stdout + listed.stderr).strip()[:200]
        detail = re.sub(r'\s*\(UUID: [^)]*\)', '', detail)  # the model, not the device's serial-like id
    except (OSError, subprocess.SubprocessError) as error:
        gpu_present, detail = False, f"nvidia-smi unavailable: {error}"
    libraries = {name: {"installed": importlib.util.find_spec(name) is not None, "version": _version(dist)}
                 for name, dist in RAPIDS_MODULES.items()}
    libraries["sklearn"] = {"installed": importlib.util.find_spec("sklearn") is not None, "version": _version("scikit-learn")}
    installed = gpu_present and all(libraries[name]["installed"] for name in RAPIDS_MODULES)
    result = _probe() if probe and installed else None
    return {"python": sys.version.split()[0], "gpu_present": gpu_present, "gpu_detail": detail, "libraries": libraries,
            "probe": result, "gpu_usable": installed and (result is None and not probe or bool(result and result["ok"]))}


def install_gpu_accelerators() -> None:
    """cudf.pandas, cuml.accel and nx-cugraph. Call it before pandas, scikit-learn or NetworkX is imported."""
    os.environ.setdefault("NX_CUGRAPH_AUTOCONFIG", "True")  # read when NetworkX is imported

    # nx-cugraph's libcugraph links libcuvs, which needs NVRTC, and the wheels do not load it: until a cudf
    # kernel happens to be compiled first, `import nx_cugraph` fails ("libcugraph.so: cannot open shared
    # object file"). Load it up front, from the CUDA wheels RAPIDS installs.
    from cuda.pathfinder import load_nvidia_dynamic_lib

    load_nvidia_dynamic_lib("nvrtc")

    import cudf.pandas

    cudf.pandas.install()

    import cuml.accel

    cuml.accel.install()
