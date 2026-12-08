#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Set up and run the supply-chain example with every optional runtime, from one config file.

  python3.12 fullstack.py init [--workspace DIR]           # config from the template, paths detected, manual steps listed
  python3.12 fullstack.py check [--only keys,harness,...]  # smoke-test each component; one line each, JSON receipt
  python3.12 fullstack.py setup local|gpu|ontology         # install what a script can; print the steps a person must do
  python3.12 fullstack.py run simple|enterprise|benchmark|studies
  python3.12 fullstack.py report                           # one Markdown page from every receipt and score file
Common options: --config FILE (default: $FULLSTACK_CONFIG, else ../sc-work/fullstack.toml beside the repository),
--dry-run (print the commands, run nothing), --force (redo steps the state file marks done), --json.

Manual steps, checked and never done by the script: keys in the example's .env (NVIDIA_API_KEY from build.nvidia.com
for embed, rerank, parse, Kumo and the judge), the harness's own login, the
Brev login and `brev create` of the GPU machine (it spends money; `brev stop` when done), Docker for Auto Ontology, and
the Auto Ontology deployment itself (the nvidia-ontology-setup skill is its installer; this script connects to it, waits
for ingestion and loads the definitions). Every step is idempotent: state lives in WORKSPACE/fullstack-state.json. The
script never prints, logs or copies key values. Standard library only.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXAMPLE = ROOT / 'examples/supply-chain-analytics-stack'
KIT = ROOT / 'evals/supply-chain-analytics-stack'
TEMPLATE = HERE / 'fullstack.toml.example'
PYTHON = 'python3.12'
KUMO_CLIENT = 'kumo-relational-client[relational]==1.0.2'
BUILD = 'https://integrate.api.nvidia.com/v1'
JUDGE_ONLY = ('NVIDIA_INFERENCE_ENDPOINT', 'NVIDIA_INFERENCE_API_KEY')  # an optional endpoint for the judge; never the agent's
sys.path.insert(0, str(EXAMPLE / 'utilities'))
import prepare_run  # noqa: E402  the switch names, their variables and the shared-key rule, so they cannot drift
# switch -> the .env variables that must be set for the runtime to count as available
AVAILABLE_WHEN = {'gpu': ('GPU_PYTHON',), 'parse': ('NVIDIA_API_KEY',), 'retrieval': ('NVIDIA_API_KEY',),
                  'kumo': ('NVIDIA_API_KEY',), 'ontology': ('AUTO_ONTOLOGY_API_URL', 'AUTO_ONTOLOGY_API_TOKEN')}
SWITCHES = list(prepare_run.SWITCHES)
PROMPTS = {'simple': 'Read PROMPT.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory.',
           'enterprise': 'Read PROMPT-enterprise.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory.',
           'checkpoints': 'Read PROMPT-checkpoints.md and complete the task.'}
STUDIES = {'retrieval': ROOT / 'evals/studies/supply-chain-retrieval.json', 'ontology': ROOT / 'evals/studies/supply-chain-ontology.json'}
NOTE_IMAGES = KIT / 'evidence/prompt-first-run-3-full-stack/documents'


class Step(Exception):
    """A step that cannot proceed; the message is the fix."""


# ----- config, environment file, state

def default_config():
    return os.environ.get('FULLSTACK_CONFIG') or str(ROOT.parent / 'sc-work' / 'fullstack.toml')


def load_config(path):
    """The TOML config with every path resolved against the file (and ~ expanded); defaults from the template."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise Step(f'{path} is missing: run `{PYTHON} {HERE.name}/fullstack.py init` first')
    cfg = tomllib.loads(TEMPLATE.read_text())
    for section, values in tomllib.loads(path.read_text()).items():
        cfg.setdefault(section, {}).update(values)
    for key in ('workspace', 'env_file'):
        cfg['paths'][key] = (path.parent / Path(cfg['paths'][key]).expanduser()).resolve()
    cfg['_path'] = path
    return cfg


def read_env(path):
    """KEY -> value from a .env file (values are used in subprocess environments only, never printed)."""
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                out[key.strip()] = value.split(' #')[0].strip().strip('"').strip("'")
    return out


def update_env(path, values):
    """Set KEY=value lines in a .env file, keeping every other line (and the comments) as they are."""
    path = Path(path)
    lines = path.read_text().splitlines() if path.exists() else []
    seen = set()
    for i, line in enumerate(lines):
        key = line.split('=', 1)[0].strip()
        if '=' in line and not line.lstrip().startswith('#') and key in values:
            lines[i] = f'{key}={values[key]}'
            seen.add(key)
    lines += [f'{k}={v}' for k, v in values.items() if k not in seen]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')


class State:
    """Which steps finished, in WORKSPACE/fullstack-state.json; a dry run reads it and writes nothing."""

    def __init__(self, workspace, dry_run=False):
        self.path, self.dry_run = Path(workspace) / 'fullstack-state.json', dry_run
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def done(self, step):
        return bool(self.data.get(step, {}).get('ok'))

    def record(self, step, ok, detail=''):
        if self.dry_run:
            return
        self.data[step] = {'ok': ok, 'detail': detail[:300], 'at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1) + '\n')


# ----- running things

def done_before(state, a, r, step):
    """True, with a [skip] line, when STEP is recorded done and --force was not given."""
    if state.done(step) and not a.force:
        r.say('skip', step, 'done before (--force redoes it)')
        return True
    return False


class Runner:
    """Runs commands (or prints them with --dry-run) and collects one status line per step."""

    def __init__(self, dry_run=False, as_json=False):
        self.dry_run, self.as_json, self.lines = dry_run, as_json, []

    def say(self, status, step, detail=''):
        self.lines.append({'step': step, 'status': status, 'detail': detail})
        if not self.as_json:
            print(f'[{status}] {step}' + (f': {detail}' if detail else ''), flush=True)

    def sh(self, cmd, env=None, timeout=None, cwd=None, check=True, capture=True):
        """Run CMD (a list); with --dry-run print it and return an empty result. ENV adds to the current environment."""
        shown = ' '.join(quote(c) for c in cmd)
        if self.dry_run:
            print(f'$ {shown}' if not self.as_json else '', end='' if self.as_json else '\n', flush=True)
            return subprocess.CompletedProcess(cmd, 0, '', '')
        full = {**os.environ, **(env or {})}
        done = subprocess.run(cmd, env=full, cwd=cwd, capture_output=capture, text=True, timeout=timeout)
        if check and done.returncode != 0:
            raise Step(f'`{shown}` failed ({done.returncode}): {(done.stderr or done.stdout or "").strip()[-400:]}')
        return done

    def finish(self):
        failed = [x for x in self.lines if x['status'] == 'fail']
        if self.as_json:
            print(json.dumps({'steps': self.lines, 'ok': not failed}, indent=1))
        return 1 if failed else 0


def quote(s):
    return s if re.fullmatch(r'[\w./:=@%+,-]+', s) else "'" + s.replace("'", "'\\''") + "'"


def http(url, headers=None, method='GET', body=None, timeout=60):
    """(status, text) for one request; status 0 means no connection."""
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={**{'Content-Type': 'application/json'}, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors='replace')
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors='replace')[:300]
    except (urllib.error.URLError, OSError) as e:
        return 0, str(e)


def probe(url, headers=None, method='GET', body=None, timeout=60, wait=2):
    """http() for the checks, with one retry after a dropped connection (status 0), which a first call can hit."""
    status, text = http(url, headers, method, body, timeout)
    if status == 0:
        time.sleep(wait)
        status, text = http(url, headers, method, body, timeout)
    return status, text


def env_u(switches_off):
    """`env -u VAR ...` for what prepare_run.py says makes the switched-off runtimes callable (the shared key only when
    every runtime using it is off)."""
    unset = prepare_run.variables_to_unset(switches_off)
    return ['env'] + [a for v in unset for a in ('-u', v)] if unset else []


def switches_available(env):
    """The prepare_run.py switches whose variables are set in the environment file."""
    return [s for s, vs in AVAILABLE_WHEN.items() if all(env.get(v) for v in vs)]


def ssh_target(cfg):
    host = cfg['gpu']['host']
    if not host:
        raise Step('gpu.host is empty in the config: no GPU machine (brev create one, brev refresh, then set gpu.host)')
    return host


# ----- init

def cmd_init(a, r):
    path = Path(a.config).expanduser().resolve()
    env_path = Path(a.env_file).expanduser().resolve() if a.env_file else EXAMPLE / '.env'
    if path.exists() and not a.force:
        r.say('skip', 'config', f'{path} exists (--force rewrites it)')
    else:
        workspace = Path(a.workspace).expanduser().resolve() if a.workspace else path.parent
        text = TEMPLATE.read_text()
        text = re.sub(r'^workspace = .*$', f'workspace = "{rel(workspace, path.parent)}"', text, count=1, flags=re.M)
        text = re.sub(r'^env_file = .*$', f'env_file = "{rel(env_path, path.parent)}"', text, count=1, flags=re.M)
        if not r.dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        r.say('ok', 'config', f'wrote {path}; edit gpu.host, harness.name and runs.* as needed')
    if env_path.exists():
        r.say('skip', 'env', f'{env_path} exists')
    elif r.dry_run:
        r.say('ok', 'env', f'(dry run) would create {env_path} from .env.example')
    else:
        env_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(EXAMPLE / '.env.example', env_path)
        r.say('ok', 'env', f'created {env_path} from .env.example; fill in the keys')
    manual = ['NVIDIA_API_KEY (a build.nvidia.com key) in the example .env: embed, rerank, parse, Kumo and the judge',
              'log in to the harness (pi, claude or codex) once',
              'GPU: brev login; brev create <name> --gpu <type>; brev refresh; set gpu.host; `fullstack.py setup gpu`',
              'Auto Ontology: deploy it with the nvidia-ontology-setup skill; set AUTO_ONTOLOGY_API_URL and _TOKEN in .env']
    for i, m in enumerate(manual, 1):
        r.say('todo', f'manual {i}', m)
    return 0


def rel(path, base):
    """A path for the config file: relative when it is near BASE (at most two levels up), else as it is."""
    try:
        r = os.path.relpath(path, base)
    except ValueError:
        return str(path)
    return str(path) if r.startswith('../../..') else r


# ----- check

def judge_endpoint(env):
    """(base URL, key, name) the judge uses, by utilities/models.py's rule: NVIDIA_INFERENCE_* when both are set, else
    build.nvidia.com with NVIDIA_API_KEY."""
    if env.get('NVIDIA_INFERENCE_ENDPOINT') and env.get('NVIDIA_INFERENCE_API_KEY'):
        return env['NVIDIA_INFERENCE_ENDPOINT'], env['NVIDIA_INFERENCE_API_KEY'], 'NVIDIA_INFERENCE_ENDPOINT'
    return BUILD, env.get('NVIDIA_API_KEY', ''), 'build.nvidia.com'


def check_keys(cfg, env, r):
    """The build.nvidia.com key works (one one-word embed request: the model list there answers without a key), and the
    judge, when set, is listed by the endpoint evaluate_run.py will call."""
    if not env.get('NVIDIA_API_KEY'):
        raise Step(f'NVIDIA_API_KEY not set in {cfg["paths"]["env_file"]} (a build.nvidia.com key: embed, rerank, parse, Kumo and the judge)')
    if r.dry_run:
        return 'NVIDIA_API_KEY set'
    embed = json.loads((EXAMPLE / 'models.json').read_text())['embed']
    status, text = probe(embed['endpoint'], {'Authorization': 'Bearer ' + env['NVIDIA_API_KEY']}, method='POST',
                         body={'model': embed['model'], 'input': ['ping'], 'input_type': 'query'})
    if status != 200:
        got = f'HTTP {status}' if status else f'no response ({text[:120]})'
        raise Step(f'a one-word embed request to {embed["endpoint"]} got {got}: '
                   + ('the key is rejected' if status in (401, 403) else 'the service is unavailable, retry later'
                      if status >= 500 or not status else 'check the key, the network and models.json'))
    detail = f'NVIDIA_API_KEY accepted ({embed["model"]})'
    judge = cfg['runs']['judge']
    if judge:
        base, key, name = judge_endpoint(env)
        status, text = probe(base.rstrip('/') + '/models', {'Authorization': 'Bearer ' + key})
        ids = {m.get('id') for m in json.loads(text).get('data', [])} if status == 200 else set()
        if judge not in ids:
            raise Step(f'judge {judge} is not listed by {name} (status {status}); set runs.judge to one it lists')
        detail += f'; judge {judge} listed by {name}'
    return detail


def check_harness(cfg, env, r):
    name = cfg['harness']['name']
    if not shutil.which(name):
        raise Step(f'{name} is not on PATH (install it, or put a wrapper of that name on PATH)')
    done = r.sh([name, '--version'], check=False)
    return f'{name} {(done.stdout or done.stderr).strip().splitlines()[0][:60] if (done.stdout or done.stderr).strip() else "on PATH"}'


def check_kumo(cfg, env, r):
    done = r.sh([PYTHON, '-c', 'import kumo_relational_client as k; print(getattr(k, "__version__", "?"))'], check=False)
    if done.returncode != 0 and not r.dry_run:
        raise Step(f'kumo-relational-client is not installed for {PYTHON}: `fullstack.py setup local`')
    endpoint = json.loads((EXAMPLE / 'models.json').read_text()).get('kumo', {}).get('endpoint', '')
    if not r.dry_run and endpoint and env.get('NVIDIA_API_KEY'):
        url = endpoint.rstrip('/') + '/predictions'  # the route the kumo-prediction skill's adapter forwards to
        status, _ = probe(url, {'Authorization': 'Bearer ' + env['NVIDIA_API_KEY']}, method='POST', body={})
        if status in (0, 401, 403):
            raise Step(f'{url} answered {status}: unreachable or the key is not accepted')
        if status not in (400, 422):  # an empty request is rejected as invalid by a reachable, authenticated endpoint
            raise Step(f'{url} answered {status} to an empty request; expected 400 or 422 (check models.json)')
    return f'client {done.stdout.strip() or "?"}; endpoint accepts the key (a prediction is the real proof: run simple with Kumo on)'


def check_gpu(cfg, env, r):
    host = cfg['gpu']['host']
    if not host:
        return 'skip: gpu.host is empty'
    python = env.get('GPU_PYTHON')
    if not python:
        raise Step(f'GPU_PYTHON is not in the .env: `fullstack.py setup gpu` writes it after installing RAPIDS on {host}')
    probe = ('import cudf, cuml, nx_cugraph, cuopt; '
             'print("cudf", cudf.__version__, "cuml", cuml.__version__, "cuopt", cuopt.__version__)')
    done = r.sh(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, f'{python} -c {quote(probe)}'], check=False, timeout=120)
    if done.returncode != 0 and not r.dry_run:
        raise Step(f'ssh {host} or the RAPIDS environment failed: {(done.stderr or done.stdout).strip()[-200:]} '
                   f'(brev ls; brev refresh; `fullstack.py setup gpu`)')
    return f'{host}: {done.stdout.strip() or "reachable"}'


def check_ontology(cfg, env, r):
    url, token = env.get('AUTO_ONTOLOGY_API_URL'), env.get('AUTO_ONTOLOGY_API_TOKEN')
    if not (url and token):
        return 'skip: AUTO_ONTOLOGY_API_URL and AUTO_ONTOLOGY_API_TOKEN are not set (Auto Ontology off)'
    if r.dry_run:
        return 'export through the API'
    status, text = http(url.rstrip('/') + '/api/model/export', {'x-api-key': token}, method='POST',
                        body={'databases': [], 'format': 'auto_ontology'}, timeout=120)
    if status != 200:
        raise Step(f'POST {url}/api/model/export returned {status}: deployment down or token rejected')
    databases = sorted(set(re.findall(r'database_name: (\S+)', text)))
    return f'deployment answers; databases: {", ".join(databases) or "none yet"}'


def check_docker(cfg, env, r):
    if not env.get('AUTO_ONTOLOGY_API_URL'):
        return 'skip: only Auto Ontology needs Docker here'
    done = r.sh(['docker', 'info', '--format', '{{.ServerVersion}}'], check=False)
    if done.returncode != 0 and not r.dry_run:
        raise Step('docker is not running (Docker Desktop or `colima start`)')
    return f'docker {done.stdout.strip() or "?"}'


def check_skills(cfg, env, r):
    if not (ROOT / 'scripts/install_skills.py').exists() or not (ROOT / '.agents/skills').is_dir():
        raise Step('scripts/install_skills.py or .agents/skills is missing from the repository checkout')
    return f'{len(list((ROOT / ".agents/skills").iterdir()))} skills in .agents/skills'


CHECKS = {'keys': check_keys, 'harness': check_harness, 'skills': check_skills, 'kumo': check_kumo, 'gpu': check_gpu,
          'ontology': check_ontology, 'docker': check_docker}


def cmd_check(a, r, cfg):
    env = read_env(cfg['paths']['env_file'])
    only = set(a.only.split(',')) if a.only else set(CHECKS)
    unknown = only - set(CHECKS)
    if unknown:
        raise Step(f'unknown checks: {sorted(unknown)}; known: {", ".join(CHECKS)}')
    receipt = {}
    for name, fn in CHECKS.items():
        if name not in only:
            continue
        try:
            detail = fn(cfg, env, r)
            status = 'skip' if detail.startswith('skip:') else 'ok'
            r.say(status, name, detail.removeprefix('skip: '))
        except Step as e:
            r.say('fail', name, str(e))
            detail = str(e)
        receipt[name] = {'ok': r.lines[-1]['status'] != 'fail', 'detail': detail}
    if not r.dry_run:
        out = cfg['paths']['workspace'] / 'results' / 'check.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({'at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'checks': receipt}, indent=1) + '\n')
    return r.finish()


# ----- setup

def setup_local(a, r, cfg, state):
    if done_before(state, a, r, 'setup local'):
        return
    if shutil.which('uv'):
        r.sh(['uv', 'pip', 'install', '--quiet', '--python', PYTHON, KUMO_CLIENT])
    else:
        r.sh([PYTHON, '-m', 'pip', 'install', '--quiet', KUMO_CLIENT])
    r.sh([PYTHON, '-c', 'import kumo_relational_client'])
    state.record('setup local', True, f'{KUMO_CLIENT} for {PYTHON}')
    r.say('ok', 'setup local', f'{KUMO_CLIENT} installed for {PYTHON}; note images are copied into simple runs by `run simple`')


def setup_gpu(a, r, cfg, state):
    host = ssh_target(cfg)
    if done_before(state, a, r, 'setup gpu'):
        return
    gpu = cfg['gpu']
    r.sh(['scp', '-q', str(HERE / 'gpu_setup.py'), f'{host}:~/gpu_setup.py'])
    remote = f'python3 ~/gpu_setup.py --rapids {gpu["rapids"]} --venv {gpu["venv"]} --json' + (f' --cuda {gpu["cuda"]}' if gpu['cuda'] else '')
    done = r.sh(['ssh', '-o', 'BatchMode=yes', host, remote], check=False, timeout=3600)
    if r.dry_run:
        r.say('ok', 'setup gpu', f'(dry run) would write GPU_HOST={host} and GPU_PYTHON from the receipt into the .env')
        return
    receipt = last_json(done.stdout)
    if done.returncode != 0 or not receipt or not receipt.get('python'):
        raise Step(f'gpu_setup.py on {host} failed:\n{(done.stdout or "")[-800:]}\n{(done.stderr or "")[-400:]}')
    update_env(cfg['paths']['env_file'], {'GPU_HOST': host, 'GPU_PYTHON': receipt['python']})
    out = cfg['paths']['workspace'] / 'results' / 'gpu-setup.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1) + '\n')
    state.record('setup gpu', True, f'{host} rapids {receipt.get("rapids")} cuda {receipt.get("cuda")}')
    r.say('ok', 'setup gpu', f'GPU_HOST={host}, GPU_PYTHON={receipt["python"]} written to the .env; receipt in {out}')


def setup_ontology(a, r, cfg, state):
    env = read_env(cfg['paths']['env_file'])
    steps = ['deploy Auto Ontology with the nvidia-ontology-setup skill (Docker Compose locally, or Helm)',
             'sign in once in its UI and create an API token',
             'set AUTO_ONTOLOGY_API_URL and AUTO_ONTOLOGY_API_TOKEN in the example .env',
             'connect a data source: the run\'s data/warehouse.sqlite as database `warehouse` (`run enterprise` and `run studies` '
             'tell you the path per seed), wait for ingestion and the semantic compile, then they load the definitions']
    if not (env.get('AUTO_ONTOLOGY_API_URL') and env.get('AUTO_ONTOLOGY_API_TOKEN')):
        for i, s in enumerate(steps, 1):
            r.say('todo', f'ontology {i}', s)
        raise Step('Auto Ontology is not configured yet; the steps above are manual')
    detail = check_ontology(cfg, env, r)
    state.record('setup ontology', True, detail)
    r.say('ok', 'setup ontology', detail + '; definitions are loaded per seed by the run commands')


def last_json(text):
    """The JSON object that ends TEXT (gpu_setup.py prints its receipt last, indented), or None."""
    lines = (text or '').splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith('{'):
            try:
                return json.loads('\n'.join(lines[i:]))
            except ValueError:
                continue
    return None


def cmd_setup(a, r, cfg):
    state = State(cfg['paths']['workspace'], r.dry_run)
    try:
        {'local': setup_local, 'gpu': setup_gpu, 'ontology': setup_ontology}[a.what](a, r, cfg, state)
    except Step as e:
        r.say('fail', f'setup {a.what}', str(e))
    return r.finish()


# ----- runs

def agent_turn(r, cfg, run, prompt, cont, switches_off, env):
    """One run_agent.py turn in RUN with the switched-off runtimes' variables, and the judge's, removed from the environment."""
    harness = cfg['harness']
    unset = (env_u(switches_off) or ['env']) + [a for v in JUDGE_ONLY for a in ('-u', v)]
    cmd = unset + [PYTHON, str(ROOT / 'evals/shared/run_agent.py'), str(run), prompt, '--harness', harness['name'], '--no-spinner']
    cmd += ['--continue'] if cont else []
    cmd += ['--model', harness['model']] if harness['model'] else []
    code = run_with_time_limit(r, cmd, env, cfg['runs']['turn_timeout_s'])
    if code is None:
        raise Step(f'turn stopped after {cfg["runs"]["turn_timeout_s"]} s in {run}')
    if code != 0:
        raise Step(f'run_agent.py exited {code} in {run}')


def run_with_time_limit(r, cmd, env, seconds):
    """CMD with its output on the terminal; after SECONDS it gets SIGTERM (run_agent.py then stops the harness and closes
    the trace), then SIGKILL. Returns the exit code, or None when it was stopped."""
    if r.dry_run:
        r.sh(cmd, env=env)
        return 0
    proc = subprocess.Popen(cmd, env={**os.environ, **env})
    try:
        return proc.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return None


def generate(r, cfg, seed, preset=None, extra=()):
    out = cfg['paths']['workspace'] / 'data' / f'sc-{preset or cfg["runs"]["preset"]}-{seed}'
    if not (out / 'truth/truth.json').exists():
        r.sh([PYTHON, str(EXAMPLE / 'generate_data.py'), '--preset', preset or cfg['runs']['preset'], '--codes', 'opaque',
              '--seed', str(seed), '--out', str(out), *extra])
    return out


def run_simple(a, r, cfg, state, env):
    """The simple scenario once, with every runtime the .env makes available, then the checks and the judge."""
    run = cfg['paths']['workspace'] / 'runs' / 'simple'
    on = switches_available(env)
    off = [s for s in SWITCHES if s not in on]
    if done_before(state, a, r, 'run simple'):
        return
    if run.exists() and not r.dry_run:
        shutil.rmtree(run)
    r.sh([PYTHON, str(EXAMPLE / 'utilities/prepare_run.py'), str(run)] + [x for s in off for x in (f'--{s}', 'off')])
    if 'parse' in on and NOTE_IMAGES.is_dir() and not r.dry_run:
        (run / 'documents').mkdir(exist_ok=True)
        for png in sorted(NOTE_IMAGES.glob('N*.png')):
            shutil.copy(png, run / 'documents' / png.name)
    agent_turn(r, cfg, run, PROMPTS['simple'], False, off, env)
    out = cfg['paths']['workspace'] / 'results' / 'simple-eval'
    if out.exists() and not r.dry_run:
        shutil.rmtree(out)
    judge = ['--judge', cfg['runs']['judge']] if cfg['runs']['judge'] else ['--no-judge']
    done = r.sh([PYTHON, str(KIT / 'evaluate_run.py'), str(run), str(out), *judge, '--trace', str(run.with_name('simple-turn1.jsonl'))],
                env=env, check=False)
    if done.returncode != 0 and not r.dry_run:
        raise Step(f'evaluate_run.py exited {done.returncode}: {(done.stderr or done.stdout).strip()[-300:]}')
    state.record('run simple', True, f'on: {", ".join(on) or "python only"}')
    r.say('ok', 'run simple', f'on: {", ".join(on) or "python only"}; evaluation in {out}')


def enterprise_arms(on, wanted):
    """Arm name -> switches off. `all` keeps every available runtime; `no-X` turns one off."""
    arms = {'all': [s for s in SWITCHES if s not in on]}
    for s in on:
        arms[f'no-{s}'] = sorted(set(arms['all']) | {s})
    if wanted:
        unknown = set(wanted) - set(arms)
        if unknown:
            raise Step(f'unknown arms {sorted(unknown)}; available: {", ".join(arms)}')
        arms = {k: arms[k] for k in wanted}
    return arms


def load_definitions(r, cfg, out, env):
    """Wait until Auto Ontology has ingested this seed's warehouse (a person connects it), then load the definitions."""
    tables = sorted(json.loads((out / 'ontology/metadata.json').read_text())) if (out / 'ontology/metadata.json').exists() else []
    r.say('todo', 'ontology source', f'connect {out / "data/warehouse.sqlite"} as database `warehouse` in Auto Ontology '
                                     f'(replacing the previous seed\'s); waiting up to {cfg["auto_ontology"]["ingest_wait_s"]} s for ingestion')
    if not r.dry_run:
        wait_for_warehouse(env, tables, cfg['auto_ontology']['ingest_wait_s'])
    r.sh([PYTHON, str(KIT / 'ontology/load_definitions.py'), str(out)], env=env)


def wait_for_warehouse(env, tables, seconds, every=30):
    """Poll the Auto Ontology export until database `warehouse` lists every table in TABLES."""
    deadline = time.monotonic() + seconds
    while True:
        status, text = http(env['AUTO_ONTOLOGY_API_URL'].rstrip('/') + '/api/model/export', {'x-api-key': env['AUTO_ONTOLOGY_API_TOKEN']},
                            method='POST', body={'databases': [], 'format': 'auto_ontology'}, timeout=120)
        if status == 200:
            block = text.split('database_name: warehouse', 1)
            present = len(block) == 2 and all(f'name: {t}\n' in block[1].split('database_name: ', 1)[0] for t in tables)
            if present:
                return
        if time.monotonic() > deadline:
            raise Step(f'database `warehouse` with {len(tables)} tables did not appear in Auto Ontology within {seconds} s (status {status})')
        time.sleep(every)


def run_enterprise(a, r, cfg, state, env):
    """Per seed: data, one run per arm (two turns each), then score_run.py over the arms."""
    on = switches_available(env)
    arms = enterprise_arms(on, a.arms.split(',') if a.arms else None)
    for seed in (a.seeds or cfg['runs']['seeds']):
        out = generate(r, cfg, seed)
        if any('ontology' not in off for off in arms.values()) and not state.done(f'definitions {seed}'):  # an arm uses Auto Ontology
            load_definitions(r, cfg, out, env)
            state.record(f'definitions {seed}', True)
        runs = []
        for arm, off in arms.items():
            run = cfg['paths']['workspace'] / 'runs' / f'ent-{seed}-{arm}'
            runs.append(run)
            step = f'run enterprise {seed} {arm}'
            if done_before(state, a, r, step):
                continue
            if run.exists() and not r.dry_run:
                shutil.rmtree(run)
            r.sh([PYTHON, str(EXAMPLE / 'utilities/prepare_run.py'), str(run), '--enterprise', str(out)] + [x for s in off for x in (f'--{s}', 'off')])
            agent_turn(r, cfg, run, PROMPTS['enterprise'], False, off, env)
            r.sh([PYTHON, str(EXAMPLE / 'utilities/prepare_run.py'), str(run), '--checkpoints', str(out)])
            agent_turn(r, cfg, run, PROMPTS['checkpoints'], True, off, env)
            state.record(step, True, f'off: {", ".join(off) or "nothing"}')
            r.say('ok', step, f'off: {", ".join(off) or "nothing"}')
        scores = cfg['paths']['workspace'] / 'results' / f'ent-{seed}-scores.json'
        if not r.dry_run:
            scores.parent.mkdir(parents=True, exist_ok=True)
        r.sh([PYTHON, str(KIT / 'enterprise/score_run.py'), str(out), *map(str, runs), '--json', str(scores)], env=env)
        r.say('ok', f'score {seed}', f'{scores} and its .md')


def run_benchmark(a, r, cfg, state, env):
    """gpu/benchmark.py on the GPU machine at the large preset: cpu, gpu, compare, and cuOpt on the saved LP."""
    host = ssh_target(cfg)
    python = env.get('GPU_PYTHON')
    if not python:
        raise Step('GPU_PYTHON is not in the .env: `fullstack.py setup gpu` first')
    if done_before(state, a, r, 'run benchmark'):
        return
    files = [EXAMPLE / 'generate_data.py', KIT / 'gpu/benchmark.py', KIT / 'gpu/solve_lp.py']
    r.sh(['scp', '-q', *map(str, files), f'{host}:~/'])
    seed = (a.seeds or cfg['runs']['seeds'])[0]
    remote = ' && '.join([
        f'test -f ~/sc-large-{seed}/truth/truth.json || {python} ~/generate_data.py --preset large --codes opaque --seed {seed} --out ~/sc-large-{seed}',
        'rm -f ~/bench-rows.jsonl',
        f'{python} ~/benchmark.py ~/sc-large-{seed} ~/bench-cpu.json --engine cpu --repeats {cfg["runs"]["repeats"]} --rows ~/bench-rows.jsonl',
        f'{python} ~/benchmark.py ~/sc-large-{seed} ~/bench-gpu.json --engine gpu --repeats {cfg["runs"]["repeats"]} --rows ~/bench-rows.jsonl',
        f'{python} ~/benchmark.py --compare ~/bench-cpu.json ~/bench-gpu.json',
        f'{python} ~/solve_lp.py ~/bench-gpu.lp.npz --result ~/bench-gpu.json --json ~/bench-cuopt.json'])
    done = r.sh(['ssh', '-o', 'BatchMode=yes', host, remote], check=False, timeout=7200, capture=False)
    out = cfg['paths']['workspace'] / 'results' / 'benchmark'
    if not r.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    r.sh(['scp', '-q', f'{host}:~/bench-cpu.json', f'{host}:~/bench-gpu.json', f'{host}:~/bench-cuopt.json', f'{host}:~/bench-rows.jsonl', str(out) + '/'],
         check=False)  # whatever was written, also after a failure
    if done.returncode != 0 and not r.dry_run:
        raise Step(f'benchmark on {host} exited {done.returncode}; see the output above and {out}')
    state.record('run benchmark', True, f'{host} seed {seed}')
    r.say('ok', 'run benchmark', f'results in {out}')


def run_studies(a, r, cfg, state, env):
    """run_study.py (Pi only: its tool shell is what makes off mean absent) for the retrieval and ontology specs."""
    if cfg['harness']['name'] != 'pi':
        r.say('todo', 'studies', 'run_study.py runs the studies with pi; harness.name is ' + cfg['harness']['name'] + ', pi is used for this step')
    env_file = cfg['paths']['env_file']
    for name, spec in STUDIES.items():
        if name == 'ontology' and not (env.get('AUTO_ONTOLOGY_API_URL') and env.get('AUTO_ONTOLOGY_API_TOKEN')):
            r.say('skip', f'study {name}', 'Auto Ontology is not configured')
            continue
        work = cfg['paths']['workspace'] / 'studies' / name
        seeds = [str(s) for s in (a.seeds or cfg['runs']['seeds'])]
        cmd = [PYTHON, str(KIT / 'enterprise/run_study.py'), str(spec), str(work), '--env-file', str(env_file), '--seeds', *seeds,
               '--repeats', str(cfg['runs']['repeats']), '--timeout', str(cfg['runs']['turn_timeout_s'])]
        if name == 'ontology':
            r.sh(cmd + ['--prepare-only'], env=env)
            for seed in seeds:
                data = work / 'data' / f'sc-{seed}'
                if not state.done(f'study definitions {seed}'):
                    load_definitions(r, cfg, data, env)
                    state.record(f'study definitions {seed}', True)
        done = r.sh(cmd, env={**env, 'AUTO_ONTOLOGY_TIMEOUT_S': str(cfg['auto_ontology']['timeout_s'])}, check=False, capture=False)
        if done.returncode != 0 and not r.dry_run:
            raise Step(f'run_study.py exited {done.returncode} for {name}; it resumes where it stopped')
        state.record(f'study {name}', True, f'seeds {", ".join(seeds)}')
        r.say('ok', f'study {name}', f'{work}/verdicts.json')


def cmd_run(a, r, cfg):
    state = State(cfg['paths']['workspace'], r.dry_run)
    env = read_env(cfg['paths']['env_file'])
    try:
        {'simple': run_simple, 'enterprise': run_enterprise, 'benchmark': run_benchmark, 'studies': run_studies}[a.what](a, r, cfg, state, env)
    except Step as e:
        r.say('fail', f'run {a.what}', str(e))
    return r.finish()


# ----- report

def report_checks(ws):
    check = ws / 'results' / 'check.json'
    if not check.exists():
        return []
    c = json.loads(check.read_text())
    return ['## Checks\n', '| Component | Result |', '| --- | --- |'] + [
        f'| {k} | {"ok" if v["ok"] else "fail"}: {v["detail"]} |' for k, v in c['checks'].items()] + ['']


def report_steps(ws):
    state = State(ws)
    if not state.data:
        return []
    return ['## Steps\n', '| Step | Done | Detail |', '| --- | --- | --- |'] + [
        f'| {k} | {v["at"][:16]} | {v["detail"]} |' for k, v in state.data.items() if v.get('ok')] + ['']


def report_scores(ws):
    lines = []
    for md in sorted((ws / 'results').glob('ent-*-scores.md')) if (ws / 'results').is_dir() else []:
        lines += [f'## Enterprise scores: {md.stem}\n', md.read_text().split('\n\n', 2)[-1].strip(), '']
    return lines


def report_simple(ws):
    simple = ws / 'results' / 'simple-eval' / 'checks.json'
    if not simple.exists():
        return []
    s = json.loads(simple.read_text())
    passed = sum(bool(v) for v in s.get('checks', {}).values())
    lines = ['## Simple run\n', f'{passed}/{len(s.get("checks", {}))} checks passed; not applicable: {len(s.get("not_applicable", []))}.', '']
    ev = ws / 'results' / 'simple-eval' / 'evaluation.json'
    if ev.exists():
        lines += [f'Judge: {"passed" if json.loads(ev.read_text()).get("passed") else "not passed"}.', '']
    return lines


def report_benchmark(ws):
    bench = ws / 'results' / 'benchmark'
    if not ((bench / 'bench-cpu.json').exists() and (bench / 'bench-gpu.json').exists()):
        return []
    cpu, gpu = (json.loads((bench / f'bench-{e}.json').read_text()) for e in ('cpu', 'gpu'))
    lines = ['## GPU benchmark\n', f'Repeats: {cpu.get("repeats")}; warm medians in seconds.\n',
             '| Stage | CPU | GPU | Speedup |', '| --- | --- | --- | --- |']
    for name, c in (cpu.get('stages') or {}).items():
        cs, gs = c.get('warm_median_s'), ((gpu.get('stages') or {}).get(name) or {}).get('warm_median_s')
        lines.append(f'| {name} | {cs} | {gs} | {round(cs / gs, 2) if cs and gs else ""} |')
    lines.append('')
    if (bench / 'bench-cuopt.json').exists():
        k = json.loads((bench / 'bench-cuopt.json').read_text())
        lines += [f'cuOpt on the allocation LP: status {k.get("status")}, objective {k.get("objective")}, '
                  f'agrees with HiGHS: {k.get("agrees")}, {k.get("solve_s")} s.', '']
    return lines


def report_studies(ws):
    lines = []
    for v in sorted((ws / 'studies').glob('*/verdicts.json')) if (ws / 'studies').is_dir() else []:
        lines += [f'## Study: {v.parent.name}\n', '```json', json.dumps(json.loads(v.read_text()), indent=1)[:3000], '```', '']
    return lines


def cmd_report(a, r, cfg):
    ws = cfg['paths']['workspace']
    lines = [f'# Full-stack results\n', f'Workspace: `{ws}`. Generated {time.strftime("%Y-%m-%d %H:%M")}.\n']
    for section in (report_checks, report_steps, report_scores, report_simple, report_benchmark, report_studies):
        lines += section(ws)
    out = ws / 'REPORT.md'
    if not r.dry_run:
        out.write_text('\n'.join(lines) + '\n')
    r.say('ok', 'report', str(out))
    return r.finish()


# ----- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog='\n'.join(__doc__.splitlines()[1:]))
    p.add_argument('--config', default=default_config(), help='fullstack.toml (default: $FULLSTACK_CONFIG or ../sc-work/fullstack.toml)')
    p.add_argument('--dry-run', action='store_true', help='print the commands, run nothing')
    p.add_argument('--force', action='store_true', help='redo steps the state file marks done')
    p.add_argument('--json', action='store_true', help='machine-readable step results')
    sub = p.add_subparsers(dest='cmd', required=True)
    init = sub.add_parser('init')
    init.add_argument('--workspace', help='where data, runs and results go (default: the config directory)')
    init.add_argument('--env-file', help="the example's .env to use (default: examples/supply-chain-analytics-stack/.env)")
    check = sub.add_parser('check')
    check.add_argument('--only', help=f'comma-separated subset of {", ".join(CHECKS)}')
    setup = sub.add_parser('setup')
    setup.add_argument('what', choices=['local', 'gpu', 'ontology'])
    run = sub.add_parser('run')
    run.add_argument('what', choices=['simple', 'enterprise', 'benchmark', 'studies'])
    run.add_argument('--arms', help='enterprise: comma-separated arms, e.g. all,no-retrieval (default: all and one no-X per runtime on)')
    run.add_argument('--seeds', type=int, nargs='+', help='override runs.seeds')
    sub.add_parser('report')
    a = p.parse_args(argv)
    r = Runner(a.dry_run, a.json)
    if a.cmd == 'init':
        return cmd_init(a, r) or r.finish()
    try:
        cfg = load_config(a.config)
        return {'check': cmd_check, 'setup': cmd_setup, 'run': cmd_run, 'report': cmd_report}[a.cmd](a, r, cfg)
    except Step as e:
        r.say('fail', a.cmd, str(e))
        return r.finish()


if __name__ == '__main__':
    sys.exit(main())
