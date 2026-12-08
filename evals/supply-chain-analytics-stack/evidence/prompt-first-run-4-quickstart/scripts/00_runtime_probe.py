# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probe which runtimes listed in RUNTIMES.md are actually usable. Never writes credentials.
Output: outputs/runtime_probe.json
"""
import importlib, json, os, platform, subprocess, sys, time, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(exist_ok=True)
models = json.loads((OUT.parent / "models.json").read_text())
rec = {"probed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": sys.version.split()[0],
       "platform": platform.platform(), "machine": platform.machine(), "libraries": {}}

for name in ["pandas", "numpy", "networkx", "sklearn", "scipy", "cudf", "cugraph", "cuml", "cuopt"]:
    try:
        m = importlib.import_module(name)
        rec["libraries"][name] = {"available": True, "version": getattr(m, "__version__", "?")}
    except Exception as e:
        rec["libraries"][name] = {"available": False, "error": type(e).__name__}

try:
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
    rec["nvidia_gpu"] = smi.stdout.strip() or None
except Exception as e:
    rec["nvidia_gpu"] = None
    rec["nvidia_smi_error"] = type(e).__name__


def post(route, body):
    ep = os.environ["NVIDIA_INFERENCE_ENDPOINT"].rstrip("/")
    req = urllib.request.Request(ep + route, data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + os.environ["NVIDIA_INFERENCE_API_KEY"],
                                          "Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read()), round(time.time() - t, 2)

nv = {"endpoint_set": bool(os.environ.get("NVIDIA_INFERENCE_ENDPOINT")),
      "key_set": bool(os.environ.get("NVIDIA_INFERENCE_API_KEY"))}
try:
    r, dt = post("/embeddings", {"model": models["embed"]["model"], "input": ["query: probe"]})
    nv["embed"] = {"ok": True, "model": models["embed"]["model"], "dim": len(r["data"][0]["embedding"]), "latency_s": dt}
except Exception as e:
    nv["embed"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
try:
    r, dt = post("/rerank", {"model": models["rerank"]["model"], "query": "probe", "documents": ["a", "b"]})
    nv["rerank"] = {"ok": True, "model": models["rerank"]["model"], "response_keys": sorted(r.keys()), "latency_s": dt}
except Exception as e:
    nv["rerank"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
rec["nvidia_models"] = nv

kp = os.environ.get("KUMO_PYTHON")
try:
    v = subprocess.run([kp, "-c", "import importlib.metadata as m; print(m.version('kumo-relational-client'))"],
                       capture_output=True, text=True, timeout=60).stdout.strip()
    rec["kumo"] = {"python_present": bool(kp and Path(kp).exists()), "kumo_relational_client": v or None,
                   "nv_dev_key_set": bool(os.environ.get("NV_DEV_KEY")), "endpoint_called": False}
except Exception as e:
    rec["kumo"] = {"python_present": False, "error": type(e).__name__}

ao = os.environ.get("AUTO_ONTOLOGY_DIR")
rec["auto_ontology"] = {"dir_present": bool(ao and Path(ao).is_dir()),
                        "venv_python": bool(ao and (Path(ao) / ".venv/bin/python").exists())}

(OUT / "runtime_probe.json").write_text(json.dumps(rec, indent=2))
print(json.dumps(rec, indent=2))
