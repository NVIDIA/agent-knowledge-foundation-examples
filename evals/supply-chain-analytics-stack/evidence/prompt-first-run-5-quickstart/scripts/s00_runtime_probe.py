# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probe which runtimes listed in RUNTIMES.md are actually reachable. No credentials are printed or written."""
import json, os, platform, shutil, subprocess, sys, urllib.request, time
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "outputs"
rec = {"python": sys.version.split()[0], "platform": platform.platform()}
import pandas, networkx, sklearn, scipy
rec["libs"] = {"pandas": pandas.__version__, "networkx": networkx.__version__,
               "scikit-learn": sklearn.__version__, "scipy": scipy.__version__}
rec["gpu"] = {"nvidia_smi_found": shutil.which("nvidia-smi") is not None}
for mod in ["cudf", "cugraph", "cuml", "cuopt"]:
    try:
        __import__(mod); rec[mod] = "importable"
    except Exception as e:
        rec[mod] = f"not available ({type(e).__name__})"
models = json.load(open(Path(__file__).resolve().parents[1] / "models.json"))
ep = os.environ.get("NVIDIA_INFERENCE_ENDPOINT", "").rstrip("/")
key = os.environ.get("NVIDIA_INFERENCE_API_KEY", "")
def post(route, body):
    req = urllib.request.Request(ep + route, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, json.loads(r.read()), round(time.time() - t, 2)
for name, route, body in [
    ("embed", "/embeddings", {"model": models["embed"]["model"], "input": ["query: probe"]}),
    ("rerank", "/rerank", {"model": models["rerank"]["model"], "query": "probe", "documents": ["a", "b"]}),
]:
    try:
        st, js, dt = post(route, body)
        rec[f"nvidia_{name}"] = {"status": st, "model": body["model"], "seconds": dt}
    except Exception as e:
        rec[f"nvidia_{name}"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
kp = os.environ.get("KUMO_PYTHON")
try:
    r = subprocess.run([kp, "-c", "import importlib.metadata as m; print(m.version('kumo-relational-client'))"],
                       capture_output=True, text=True, timeout=120)
    rec["kumo_client"] = r.stdout.strip() or r.stderr.strip()[-200:]
except Exception as e:
    rec["kumo_client"] = f"error {type(e).__name__}"
aod = os.environ.get("AUTO_ONTOLOGY_DIR")
rec["auto_ontology_dir_exists"] = bool(aod and Path(aod).is_dir() and (Path(aod) / ".venv/bin/python").exists())
json.dump(rec, open(OUT / "s00_runtime_probe.json", "w"), indent=2)
print(json.dumps(rec, indent=2))
