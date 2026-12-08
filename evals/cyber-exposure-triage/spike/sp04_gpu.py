#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SP-04: the GPU inside an OpenShell sandbox on the L40S (scenario S-SP-4; feeds OD-05).

  set -a; . examples/cyber-exposure-triage/.env; set +a
  ~/akf-venv/bin/python evals/cyber-exposure-triage/spike/sp04_gpu.py --runs runs \\
      --output-dir evals/cyber-exposure-triage/evidence/spike [--build] [--image cyber-triage-sandbox:gpu] [--keep]

Arms: retrieval=none, ontology=schema, gpu=gpu, model=nemotron (the gpu delta plus --gpu from create_args). Steps:
  1. host facts: nvidia-smi, `nvidia-ctk cdi list`, the device nodes the CDI spec names (/etc/cdi or /var/run/cdi),
     `docker info` lines about CDI, the gateway's `openshell status`;
  2. the GPU image: --build runs the documented docker build of sandbox/Dockerfile.gpu on top of the CPU image, else the
     image must exist; records the RAPIDS versions baked in;
  3. a probe run staged as in SP-03 (no documents), a per-run image layer (D-15), `openshell sandbox create --gpu ...` with
     the rendered gpu=gpu policy; a create failure is recorded with its message as the "not supported" outcome;
  4. inside the sandbox: `nvidia-smi -L` (if the CDI spec mounts it), the device nodes present, a cuDF groupby on the
     device with cudf and cupy versions and the device name cupy sees, an nx-cugraph BFS with the cugraph backend, and
     `python3.12 -m cudf.pandas` on a pandas groupby (the accelerator path the agent uses);
  5. copies out the sandbox log and the effective policy, deletes the sandbox and the run image, and writes
     <output-dir>/sp-04-gpu.json with the verdicts: gpu_sandbox_created, device_nodes_present, nvidia_smi,
     cudf_groupby_on_device, nx_cugraph_bfs, cudf_pandas_accelerator, and `outcome` = "supported" when the cuDF and
     cuGraph checks pass, else "not supported" with the attempted flags and messages. Exit 1 only on an error of the
     script itself: a "not supported" outcome is a valid, recorded result (OD-05).
Reuses sp03_sandbox.py's helpers. Prints no secrets. Standard library plus pyyaml through make_policy.py.
"""
import argparse
import importlib.util
import json
import os
import platform
import shlex
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
REPO = KIT.parents[1]
SANDBOX = KIT / 'sandbox'
EXAMPLE = REPO / 'examples' / 'cyber-exposure-triage'
DEFAULT_IMAGE = 'cyber-triage-sandbox:gpu'
CPU_IMAGE = 'cyber-triage-sandbox:cpu'
PYTHON = '/usr/local/bin/python3.12'
ARMS = {'retrieval': 'none', 'ontology': 'schema', 'gpu': 'gpu', 'model': 'nemotron'}

CUDA_INIT_PROBE = (
    "import ctypes, json, os\n"
    "out = {'home': os.environ.get('HOME'), 'cupy_cache': os.environ.get('CUPY_CACHE_DIR')}\n"
    "try:\n"
    "    lib = ctypes.CDLL('libcuda.so.1'); rc = lib.cuInit(0); n = ctypes.c_int()\n"
    "    out.update(cuInit=rc, device_count=(lib.cuDeviceGetCount(ctypes.byref(n)), n.value))\n"
    "except Exception as e:\n"
    "    out['error'] = type(e).__name__ + ': ' + str(e)[:300]\n"
    "print(json.dumps(out))\n"
)
CUDF_PROBE = (
    "import json\n"
    "try:\n"
    "    import cudf, cupy\n"
    "    df = cudf.DataFrame({'segment': ['a', 'b', 'a', 'c', 'b', 'a'], 'hits': [1, 2, 3, 4, 5, 6]})\n"
    "    g = df.groupby('segment').hits.sum().sort_index()\n"
    "    dev = cupy.cuda.runtime.getDeviceProperties(0)\n"
    "    free, total = cupy.cuda.runtime.memGetInfo()\n"
    "    print(json.dumps({'ok': True, 'cudf': cudf.__version__, 'cupy': cupy.__version__, 'groupby': g.to_pandas().to_dict(),\n"
    "                      'device': dev['name'].decode() if isinstance(dev['name'], bytes) else str(dev['name']),\n"
    "                      'memory_total_gb': round(total / 1e9, 1), 'memory_free_gb': round(free / 1e9, 1)}))\n"
    "except Exception as e:\n"
    "    print(json.dumps({'ok': False, 'error': type(e).__name__ + ': ' + str(e)[:400]}))\n"
)
NX_PROBE = (
    "import json, os, traceback\n"
    "try:\n"
    "    import networkx as nx\n"
    "    import nx_cugraph\n"
    "    g = nx.DiGraph([('internet', 'dmz'), ('dmz', 'app'), ('app', 'data'), ('mgmt', 'data')])\n"
    "    edges = list(nx.bfs_edges(g, 'internet', backend='cugraph'))\n"
    "    reach = sorted({v for _, v in edges})\n"
    "    print(json.dumps({'ok': True, 'nx_cugraph': nx_cugraph.__version__, 'networkx': nx.__version__, 'bfs_edges': edges,\n"
    "                      'reachable': reach, 'autoconfig': os.environ.get('NX_CUGRAPH_AUTOCONFIG'), 'home': os.environ.get('HOME')}))\n"
    "except BaseException as e:\n"
    "    tb = traceback.format_exc()\n"
    "    cause = e.__cause__ or e.__context__\n"
    "    print(json.dumps({'ok': False, 'error': type(e).__name__ + ': ' + str(e)[:300], 'cause': (type(cause).__name__ + ': ' + str(cause)[:300]) if cause else None,\n"
    "                      'traceback_tail': tb[-1800:], 'home': os.environ.get('HOME')}))\n"
)
PANDAS_PROBE = (  # written to /tmp and run with `python -m cudf.pandas FILE` (the module runner takes a script path, not -c)
    "import json, pandas as pd\n"
    "try:\n    import cudf.pandas; loaded = bool(getattr(cudf.pandas, 'LOADED', False))\n"
    "except Exception as e:\n    loaded = 'error: ' + str(e)[:200]\n"
    "df = pd.DataFrame({'segment': ['a', 'b', 'a'], 'hits': [1, 2, 3]})\n"
    "print(json.dumps({'module': type(df).__module__, 'loaded': loaded, 'groupby': df.groupby('segment').hits.sum().to_dict()}))\n"
)
LOADER_PROBE = (
    "import importlib.util, json, os\n"
    "from importlib.metadata import version, PackageNotFoundError\n"
    "out = {}\n"
    "for p in ('libcugraph-cu12', 'pylibcugraph-cu12', 'nx-cugraph-cu12', 'libcudf-cu12', 'cudf-cu12', 'libcuvs-cu12'):\n"
    "    try: out[p] = version(p)\n"
    "    except PackageNotFoundError: out[p] = None\n"
    "spec = importlib.util.find_spec('libcugraph')\n"
    "out['libcugraph_pkg'] = spec.origin if spec else None\n"
    "if spec:\n"
    "    d = os.path.dirname(spec.origin)\n"
    "    out['libcugraph_files'] = {s: sorted(os.listdir(os.path.join(d, s)))[:6] for s in os.listdir(d) if os.path.isdir(os.path.join(d, s))}\n"
    "try:\n    import libcugraph; out['load_library'] = str(libcugraph.load_library())[:200]\n"
    "except Exception as e:\n    out['load_library_error'] = type(e).__name__ + ': ' + str(e)[:300]\n"
    "print(json.dumps(out))\n"
)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def last_json(text):
    for line in reversed((text or '').strip().splitlines()):
        line = line.strip()
        if line.startswith('{'):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


def host_facts(sh, log):
    facts = {'nvidia_smi': sh(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], log),
             'cdi_list': sh(['nvidia-ctk', 'cdi', 'list'], log),
             'openshell_status': sh(['openshell', 'status'], log),
             'docker_info_cdi': sh(['docker', 'info', '--format', '{{json .CDISpecDirs}} {{json .SecurityOptions}}'], log)}
    nodes = []
    for spec in (Path('/etc/cdi'), Path('/var/run/cdi')):
        for f in sorted(spec.glob('*.y*ml')) if spec.exists() else []:
            try:
                for line in f.read_text().splitlines():
                    s = line.strip()
                    s = s[2:].strip() if s.startswith('- ') else s  # CDI lists device nodes as `- path: /dev/...`
                    if s.startswith('path: /dev/'):
                        nodes.append(s.split(':', 1)[1].strip())
            except OSError:
                pass
    facts['cdi_device_nodes'] = sorted(set(nodes))
    return facts


def verdicts(record):
    probes = record.get('probes') or {}
    cudf = last_json(probes.get('cudf', {}).get('stdout')) or {}
    nxr = last_json(probes.get('nx_cugraph', {}).get('stdout')) or {}
    nxh = last_json(probes.get('nx_cugraph_home', {}).get('stdout')) or {}
    acc = last_json(probes.get('cudf_pandas', {}).get('stdout')) or {}
    cuda = last_json(probes.get('cuda_init', {}).get('stdout')) or {}
    v = {
        'gpu_sandbox_created': record.get('steps', {}).get('create', {}).get('exit_status') == 0,
        'home_writable': '/home/sandbox writable' in (probes.get('writable_dirs', {}).get('stdout') or ''),
        'relay_log_dir_writable': '/home/sandbox/relay/logs writable' in (probes.get('writable_dirs', {}).get('stdout') or ''),
        'device_nodes_present': 'nvidiactl' in (probes.get('devices', {}).get('stdout') or '') or cuda.get('cuInit') == 0,
        'cuda_init': cuda.get('cuInit') == 0 and (cuda.get('device_count') or [1, 0])[1] >= 1,
        'nvidia_smi': probes.get('nvidia_smi', {}).get('exit_status') == 0 and 'NVIDIA' in (probes.get('nvidia_smi', {}).get('stdout') or ''),
        'cudf_groupby_on_device': bool(cudf.get('ok')) and cudf.get('groupby') == {'a': 10, 'b': 7, 'c': 4},
        'nx_cugraph_bfs': bool(nxr.get('ok')) and nxr.get('reachable') == ['app', 'data', 'dmz'],
        'nx_cugraph_bfs_with_home': bool(nxh.get('ok')) and nxh.get('reachable') == ['app', 'data', 'dmz'],
        'cudf_pandas_accelerator': acc.get('loaded') is True or 'cudf' in str(acc.get('module', '')),
    }
    # the runner exports HOME=/home/sandbox (SANDBOX_ENV), so the BFS under that HOME is the one that decides
    v['outcome'] = 'supported' if v['gpu_sandbox_created'] and v['cudf_groupby_on_device'] and (v['nx_cugraph_bfs'] or v['nx_cugraph_bfs_with_home']) else 'not supported'
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=Path, default=Path('runs'))
    ap.add_argument('--output-dir', type=Path, default=KIT / 'evidence' / 'spike')
    ap.add_argument('--image', default=DEFAULT_IMAGE)
    ap.add_argument('--cpu-image', default=CPU_IMAGE)
    ap.add_argument('--build', action='store_true', help='docker build the gpu image on top of the cpu image first')
    ap.add_argument('--keep', action='store_true')
    a = ap.parse_args()
    sp03 = load('sp03_sandbox', HERE / 'sp03_sandbox.py')
    sh, log = sp03.sh, print
    for binary in ('openshell', 'docker'):
        if shutil.which(binary) is None:
            sys.exit(f'{binary} not on PATH')
    if not os.environ.get('NVIDIA_API_KEY'):
        sys.exit('NVIDIA_API_KEY is not set in the environment (the nemotron model arm attaches the nvidia provider)')
    t0 = time.monotonic()
    record = {'tool': 'sp04_gpu.py', 'task': 'SP-04', 'scenario': 'S-SP-4', 'arm': dict(ARMS),
              'started_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
              'host': {'platform': platform.platform(), 'node': platform.node()}, 'image': a.image, 'steps': {}}
    record['host_facts'] = host_facts(sh, log)
    if a.build:
        build = ['docker', 'build', '-f', str(SANDBOX / 'Dockerfile.gpu'), '--build-context', f'example={EXAMPLE}',
                 '--build-arg', f'BASE_IMAGE={a.cpu_image}', '-t', a.image, str(SANDBOX)]
        record['steps']['build'] = sh(build, log, check=True, timeout=5400)
    inspect = sh(['docker', 'image', 'inspect', a.image, '--format', '{{.Id}} {{json .Config.Labels}}'], log)
    if inspect['exit_status'] != 0:
        sys.exit(f'image {a.image} not found: pass --build (needs {a.cpu_image} from SP-03)')
    record['image_id'] = inspect['stdout'].split()[0]
    record['steps']['providers'] = sp03.ensure_providers(log)
    record['versions'] = {'openshell': sh(['openshell', '--version'], log)['stdout'].strip(), 'docker': sh(['docker', '--version'], log)['stdout'].strip()}

    mp = sp03.load_make_policy()
    run, truth, staged = sp03.stage(a.runs.resolve(), 'gpu')
    policy = mp.render(ARMS, run)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    policy_path = a.output_dir / 'sp-04-gpu-policy.yaml'
    policy_path.write_text(mp.canonical_yaml(policy))
    plan = mp.image_plan(ARMS, run)
    record['policy'] = {'path': str(policy_path), 'sha256': mp.policy_sha256(policy), 'summary': mp.summarize(policy),
                        'providers_needed': list(mp.providers_needed(ARMS)), 'create_args': list(mp.create_args(ARMS))}
    name = 'sp04-gpu'
    sh(['openshell', 'sandbox', 'delete', name], log)
    run_image = f"{plan['tag_prefix']}:{name}"
    (staged / 'Dockerfile').write_text(plan['dockerfile'])
    record['steps']['build_run_image'] = sh(['docker', 'build', '--build-arg', f'BASE={a.image}', '-t', run_image, str(staged)], log, check=True, timeout=1800)
    create = ['openshell', 'sandbox', 'create', '--name', name, '--from', run_image, '--policy', str(policy_path)]
    for pname in mp.providers_needed(ARMS):
        create += ['--provider', pname]
    create += [*mp.create_args(ARMS), '--detach']
    record['steps']['create'] = sh(create, log, timeout=900)
    record['attempted_flags'] = [c for c in create if c.startswith('--')]
    try:
        if record['steps']['create']['exit_status'] == 0:
            q = shlex.quote
            record['probes'] = {
                # which policy-granted directories accept a write (base.yaml: /home/sandbox, /tmp and the four run dirs)
                'writable_dirs': sp03.probe(name, 'for d in /home/sandbox /home/sandbox/.cupy /home/sandbox/relay/logs /tmp /sandbox/scripts /sandbox/answers /sandbox; do if touch "$d/.sp04-write-test" 2>/dev/null; then echo "$d writable"; rm -f "$d/.sp04-write-test"; else echo "$d DENIED"; fi; done; ls -ld /home/sandbox /home/sandbox/.cupy 2>&1; id', log),
                'devices': sp03.probe(name, 'ls -la /dev | grep -i nvidia; stat -c "%n %F" /dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm 2>&1; ls /run/nvidia-persistenced 2>&1 | head -3; ls /proc/driver/nvidia/gpus 2>&1', log),
                'cuda_init': sp03.probe(name, f'{PYTHON} -c {q(CUDA_INIT_PROBE)}', log),
                'nvidia_smi': sp03.probe(name, 'command -v nvidia-smi && nvidia-smi -L && nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader', log),
                'cudf': sp03.probe(name, f'{PYTHON} -c {q(CUDF_PROBE)}', log),
                'nx_cugraph': sp03.probe(name, f'NX_CUGRAPH_AUTOCONFIG=True {PYTHON} -c {q(NX_PROBE)}', log),
                # the same BFS with HOME on the writable directory, as the runner's exec exports it (SANDBOX_ENV)
                'nx_cugraph_home': sp03.probe(name, f'HOME=/home/sandbox NX_CUGRAPH_AUTOCONFIG=True {PYTHON} -c {q(NX_PROBE)}', log),
                'cugraph_loader': sp03.probe(name, f'{PYTHON} -c {q(LOADER_PROBE)}', log),
                'cudf_pandas': sp03.probe(name, f'printf %s {q(PANDAS_PROBE)} > /tmp/pandas_probe.py && {PYTHON} -m cudf.pandas /tmp/pandas_probe.py', log),
                'versions': sp03.probe(name, f'{PYTHON} -c "from importlib.metadata import version; print({{p: version(p) for p in (\'cudf-cu12\', \'nx-cugraph-cu12\', \'cupy-cuda12x\', \'pandas\', \'networkx\')}})"', log),
            }
            logs = sh(['openshell', 'logs', name, '--source', 'sandbox'], log, timeout=120)
            (a.output_dir / 'sp-04-gpu-sandbox.log').write_text(logs['stdout'])
            effective = sh(['openshell', 'policy', 'get', name, '--full'], log, timeout=120)
            (a.output_dir / 'sp-04-gpu-policy-effective.yaml').write_text(effective['stdout'])
            record['sandbox_log'] = {'lines': len(logs['stdout'].splitlines()),
                                     'denied_lines': [l for l in logs['stdout'].splitlines() if 'DENIED' in l][:20],
                                     'gpu_lines': [l for l in logs['stdout'].splitlines() if 'nvidia' in l.lower() or 'gpu' in l.lower() or 'landlock' in l.lower()][:30]}
        else:
            record['probes'] = {}
            record['not_supported_message'] = (record['steps']['create']['stderr'] or record['steps']['create']['stdout'])[-1500:]
    finally:
        if not a.keep:
            record['steps']['delete'] = sh(['openshell', 'sandbox', 'delete', name], log)
            record['steps']['remove_run_image'] = sh(['docker', 'image', 'rm', run_image], log)
        shutil.rmtree(staged, ignore_errors=True)
    record['verdicts'] = verdicts(record)
    record['seconds'] = round(time.monotonic() - t0, 1)
    out = a.output_dir / 'sp-04-gpu.json'
    out.write_text(json.dumps(record, indent=1) + '\n')
    for k, v in record['verdicts'].items():
        print(f'  {k:26s} {v}')
    print(f"wrote {out}  outcome={record['verdicts']['outcome']}  {record['seconds']}s")
    return 0


if __name__ == '__main__':
    sys.exit(main())
