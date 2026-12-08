# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record which runtimes actually exist. No credentials are printed or written."""
import importlib, os, platform, shutil, sys
from common import Timer, write_json, sha256, DB

t = Timer()
mods = {}
for m in ["pandas", "numpy", "networkx", "sklearn", "scipy", "cudf", "cugraph", "nx_cugraph", "cuml", "cuopt", "kumoai"]:
    try:
        mod = importlib.import_module(m)
        mods[m] = getattr(mod, "__version__", "present")
    except Exception as e:
        mods[m] = f"MISSING ({type(e).__name__})"
res = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "nvidia_smi": shutil.which("nvidia-smi") or "absent (no GPU visible)",
    "modules": mods,
    "nvidia_inference_endpoint_configured": bool(os.environ.get("NVIDIA_INFERENCE_ENDPOINT")),
    "nvidia_inference_key_configured": bool(os.environ.get("NVIDIA_INFERENCE_API_KEY")),
    "warehouse_sha256": sha256(DB),
    "not_used": {
        "GPU RAPIDS (cuDF/cuGraph/cuML/cuOpt)": "not installed and no GPU: CPU controls (pandas/networkx/scikit-learn/HiGHS) used and labelled; LP arrays saved for cuOpt",
        "Kumo relational prediction / GSF semantic layer": "not listed in RUNTIMES.md: not used",
        "nemotron-parse": "not needed: documents are plain markdown",
    },
}
write_json("runtime_receipt.json", res, "python stdlib import probe (CPU)", t.s())
print(res["modules"])
