#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Eval runner for the cyber exposure triage agent, one arm combination per run: build the run directory with the
example's prepare_run.py, render its sandbox policy, run Pi under NeMo Relay inside an OpenShell sandbox, and copy the
traces beside the run (tasks AG-06 and AG-07). Customers who only want to run the agent use prepare_run.py and their
own harness; this runner exists so arm comparisons hold the harness fixed, and it runs Pi only.

  python3.12 evals/cyber-exposure-triage/run_agent.py OUT --arms retrieval=nemotron,ontology=schema,gpu=cpu,model=nemotron \\
      --run RUN [--dry-run] [--no-sandbox-demo] [--docker-sandbox NAME] [--image IMAGE] [--instruction TEXT] [--provider NAME ...]

OUT is what generate_data.py wrote; its evaluator-only sibling OUT-truth is never read, copied or mounted, and the
runner refuses a RUN that would contain it. Steps (contract C-01 for the layout, C-07 for the policy):

  1. RUN as examples/cyber-exposure-triage/prepare_run.py builds it (its docstring lists the contents; the skills in
     RUN/.agents/skills are accelerated-computing-cudf and cugraph-graph-analysis, plus nvidia-ontology-query when
     ontology=auto_ontology).
  2. sandbox/make_policy.py renders the arm policy to RUN-policy.yaml beside the run; its sha256 goes into the meta.
  3. OpenShell: the sequence documented in sandbox/README.md (build a per-run image on the host, FROM the sandbox
     image with the staged RUN copied to /sandbox and the documents to /sandbox-documents unless retrieval=none, per
     make_policy.image_plan (D-15: uploads run under the sandbox's Landlock policy, so a read-only run root cannot be
     filled after start); create from that image with --policy and --provider;
     exec `nemo-relay --config /home/sandbox/relay/config-<model arm>.toml pi -- --mode json --provider <pi provider>
     --model <model id> -p "<instruction>"` from /sandbox (SP-02: Pi has no default model, so the arm selects it; the
     provider names come from sandbox/pi/models.json, the model id from the example's models.json or, for model=frontier, frontier_model.json);
     copy out the ATOF file, answers/, scripts/, outputs/, receipts/, the sandbox log and the pending rules; delete).
     Traces land beside the run: RUN-pi.jsonl (Pi JSON events), RUN-atof.jsonl (Relay ATOF sink), RUN-sandbox.log
     (`openshell logs NAME --source sandbox`), RUN-sandbox-rules.json (`openshell rule get NAME --status pending`).
  4. --no-sandbox-demo (laptop only): runs `pi --mode json --provider ... --model ... -p "<instruction>"` directly in RUN and writes
     "sandbox": "none (demo, not eval)"; grade.py refuses such a run unless --demo is passed. --docker-sandbox NAME
     runs the same command inside an existing Docker Sandbox container (also a demo).
  5. --dry-run: steps 1 and 2 only, "sandbox": "dry-run (not executed)", exit 0, nothing started.

RUN-meta.json records: run, out, arms, models (models.json entries for the chosen model arm), image, image_digest, run_image
and run_image_id (the per-run layer, D-15),
policy_sha256, policy_path, versions {openshell, nemo_relay, pi}, started_utc, ended_utc, exit_status, denial_count,
sandbox, instruction, skills, runtimes_kept, plus harness ("pi"), providers, excluded (source paths left out of the
copy: anything named truth, __pycache__, and data/documents under retrieval=none) and the command lines that ran. The
fixed instruction is the same for every arm. The sandbox name is RUN's basename. Standard library plus pyyaml (through
make_policy.py).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import sys
from datetime import datetime, timezone
from pathlib import Path

KIT = Path(__file__).resolve().parent
REPO = KIT.parents[1]
EXAMPLE = REPO / 'examples' / 'cyber-exposure-triage'
SANDBOX = KIT / 'sandbox'
MAKE_POLICY = SANDBOX / 'make_policy.py'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = _load('cyber_prepare_run', EXAMPLE / 'prepare_run.py')
RunnerError, copy_tree, build_run, skills_for = prepare.RunnerError, prepare.copy_tree, prepare.build_run, prepare.skills_for
filter_runtimes, INSTRUCTION, WRITABLE, DOCUMENTS = prepare.filter_runtimes, prepare.INSTRUCTION, prepare.WRITABLE, prepare.DOCUMENTS

ARMS = {**prepare.ARMS, 'model': ('nemotron', 'frontier')}
HARNESS = 'pi'  # the one harness of eval runs: arm comparisons hold the harness fixed
# Pi provider per model arm, as defined in sandbox/pi/models.json (installed into Pi's agent directory by the image).
# The model id is the example's models.json entry (model=frontier: this kit's frontier_model.json): `route_model` when the
# provider routes under its own name, else `id`.
PI_PROVIDERS = {'nemotron': 'nvidia', 'frontier': 'inference-hub'}
DRY_RUN_SANDBOX = 'dry-run (not executed)'
DEMO_SANDBOX = 'none (demo, not eval)'
DOCKER_SBX_SANDBOX = 'docker-sbx (demo, not eval)'
OPENSHELL_SANDBOX = 'openshell'
DEFAULT_IMAGE = 'cyber-triage-sandbox:cpu'
DEFAULT_IMAGE_GPU = 'cyber-triage-sandbox:gpu'
DEFAULT_BUDGET = 3600  # seconds of wall clock per run (FA-03); FA-01's small run took 22 minutes
TIMED_OUT_STATUS = 124  # the exit status recorded for a run that hit its budget (the convention of timeout(1))
# Paths inside the sandbox, from sandbox/README.md, sandbox/Dockerfile and sandbox/relay/plugins.toml.
SANDBOX_ROOT = '/sandbox'
SANDBOX_DOCUMENTS = '/sandbox-documents'
RELAY_CONFIG = '/home/sandbox/relay/config-{model}.toml'  # one Relay upstream per model arm (sandbox/relay/)
ATOF_FILE = '/home/sandbox/relay/logs/events.jsonl'
# `openshell sandbox exec` runs the command with its own environment, not the image's ENV (SP-04 on the host: HOME was
# the read-only run root and the image variables were absent), so the exec string exports what Pi, Relay and the GPU
# stack need. Values mirror sandbox/Dockerfile and Dockerfile.gpu.
SANDBOX_ENV = {'HOME': '/home/sandbox', 'PI_CODING_AGENT_DIR': '/home/sandbox/.pi/agent', 'NEMO_RELAY_PI_FAIL': 'closed',
               'NX_CUGRAPH_AUTOCONFIG': 'True', 'CUPY_CACHE_DIR': '/home/sandbox/.cupy', 'NUMBA_CACHE_DIR': '/home/sandbox/.numba',
               'CUDA_CACHE_PATH': '/home/sandbox/.nv/ComputeCache', 'XDG_CACHE_HOME': '/home/sandbox/.cache'}
SANDBOX_EXPORTS = 'export ' + ' '.join(f'{k}={v}' for k, v in SANDBOX_ENV.items())


ENV_FILE = EXAMPLE / '.env'  # the file the RUNBOOK has the operator fill (git-excluded); values never leave this process


def env_with_file(path, base):
    """base (the process environment) over the KEY=VALUE lines of an env file, read as the shell would: comment lines, blanks,
    an `export ` prefix, quotes around a value and an inline comment after an unquoted value (`VALUE   # note`) are all
    handled; a missing file contributes nothing. Values stay in the returned dict only."""
    merged = {}
    path = Path(path)
    if path.is_file():
        for line in path.read_text(errors='replace').splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            if key.startswith('export '):
                key = key[len('export '):].strip()
            value = value.strip()
            if value[:1] in ('"', "'") and value.count(value[0]) >= 2:  # quoted: up to the closing quote
                value = value[1:value.index(value[0], 1)]
            else:  # unquoted: an inline comment starts at whitespace + '#', as the shell reads it
                value = re.split(r'\s+#', value, 1)[0].strip()
            merged[key] = value
    merged.update({k: v for k, v in base.items() if v})
    return merged


def ontology_host(arms, env=None, env_file=None, required=True):
    """For the ontology arm, the deployment origin as the sandbox must reach it (host:port or http(s)://host[:port], e.g. the
    Docker bridge address 172.17.0.1:3000; an address, never a token), from AUTO_ONTOLOGY_HOST in the environment or else the
    example's .env. None for the other arms. The arm with no host is blocked, never run against the policy's placeholder:
    FA-03's first ontology attempt (2026-11-30) ran with the placeholder in the policy and nothing exported into the sandbox,
    and the agent reported Auto Ontology 'not configured'. The token travels separately, through the OpenShell provider."""
    if arms.get('ontology') != 'auto_ontology':
        return None
    env = env_with_file(ENV_FILE if env_file is None else env_file, os.environ if env is None else env)
    host = (env.get('AUTO_ONTOLOGY_HOST') or '').strip()
    if not host and not required:  # a dry run or demo renders the placeholder and starts no sandbox
        return None
    if not host:
        raise RunnerError('AUTO_ONTOLOGY_HOST is not set (environment or examples/cyber-exposure-triage/.env): the ontology arm is '
                          'blocked, not run against a placeholder deployment')
    return host


def now_utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def parse_arms(text):
    """'retrieval=none,ontology=schema,gpu=cpu,model=nemotron' -> dict, every arm once with a known value."""
    return prepare.parse_arms(text, ARMS)


def arms_text(arms):
    return ','.join(f'{k}={arms[k]}' for k in ARMS)


# ------------------------------------------------------------------ policy


def load_make_policy():
    """sandbox/make_policy.py as a module (lazy: the sandbox task may land after this file)."""
    if not MAKE_POLICY.is_file():
        raise RunnerError(f'{MAKE_POLICY} is missing: the arm policy cannot be rendered (task AG-05)')
    spec = importlib.util.spec_from_file_location('cyber_make_policy', MAKE_POLICY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_policy(mp, arms, run):
    """RUN-policy.yaml beside the run, and its sha256 (make_policy's canonical form when it offers one)."""
    policy = mp.render(dict(arms), str(run))
    if hasattr(mp, 'canonical_yaml'):
        body = mp.canonical_yaml(policy)
    else:
        import yaml  # noqa: E402
        body = yaml.safe_dump(policy, sort_keys=True, default_flow_style=False)
    sha = mp.policy_sha256(policy) if hasattr(mp, 'policy_sha256') else hashlib.sha256(body.encode('utf-8')).hexdigest()
    header = mp.header(dict(arms), str(run), sha) if hasattr(mp, 'header') else ''
    path = beside(run, '-policy.yaml')
    path.write_text(header + body)
    return path, sha, policy


def beside(run, suffix):
    run = Path(run)
    return run.parent / (run.name + suffix)


# ------------------------------------------------------------------ tool versions and image


def version_of(binary):
    if shutil.which(binary) is None:
        return None
    try:
        proc = subprocess.run([binary, '--version'], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    text = (proc.stdout or proc.stderr or '').strip().splitlines()
    return text[0].strip() if text else None


def versions():
    return {'openshell': version_of('openshell'), 'nemo_relay': version_of('nemo-relay'), 'pi': version_of('pi')}


def image_digest(image):
    """The local image digest through Docker when it is installed; null otherwise."""
    if shutil.which('docker') is None:
        return None
    try:
        proc = subprocess.run(['docker', 'image', 'inspect', image, '--format', '{{json .RepoDigests}} {{.Id}}'],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    parts = proc.stdout.strip().split(' ', 1)
    try:
        digests = json.loads(parts[0])
    except ValueError:
        digests = []
    return (digests[0] if digests else parts[-1].strip()) or None


# ------------------------------------------------------------------ Pi event stream


def tool_name(event):
    for key in ('toolName', 'tool_name', 'name'):
        if event.get(key):
            return event[key]
    call = event.get('toolCall') or event.get('tool_call') or {}
    return call.get('name') if isinstance(call, dict) else None


def stream_pi(proc, trace_path, log=print):
    """Write every stdout line of a Pi `--mode json` process to trace_path, print one line per tool call and the final
    usage, and return the usage totals."""
    totals = {'input': 0, 'output': 0, 'cost_usd': 0.0, 'tool_calls': 0, 'agent_end': False}
    with open(trace_path, 'w') as trace:
        for raw in proc.stdout:
            trace.write(raw)
            trace.flush()
            line = raw.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                log(line[:200])
                continue
            kind = event.get('type')
            if kind == 'agent_end':
                totals['agent_end'] = True
            if kind == 'tool_execution_start':
                totals['tool_calls'] += 1
                log(f'  tool {totals["tool_calls"]}: {tool_name(event) or "?"}')
            elif kind == 'tool_execution_end' and event.get('isError'):
                log(f'  tool {totals["tool_calls"]} failed: {tool_name(event) or "?"}')
            elif kind == 'message_end':
                msg = event.get('message') or {}
                usage = msg.get('usage') or {}
                if msg.get('role') == 'assistant' and usage:
                    totals['input'] += int(usage.get('input') or 0)
                    totals['output'] += int(usage.get('output') or 0)
                    totals['cost_usd'] += float((usage.get('cost') or {}).get('total') or 0)
    log(f'usage: input {totals["input"]} output {totals["output"]} cost {totals["cost_usd"]:.4f} USD, '
        f'{totals["tool_calls"]} tool calls')
    return totals


def run_streamed(cmd, trace_path, cwd=None, log=print, budget=None):
    """Run the harness command, streaming its Pi events into trace_path. `budget` (seconds) is the run's wall-clock
    budget: when it elapses the process is killed and the third return value is True; what the agent wrote until then
    stays in place for the grader (FA-03: a run that hits its budget is recorded as timed_out, never re-run with more time)."""
    log('$ ' + ' '.join(shlex.quote(c) for c in cmd))
    proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=sys.stderr,
                            text=True, bufsize=1)
    timed_out = threading.Event()

    def expire():
        timed_out.set()
        log(f'wall-clock budget of {budget} s reached; stopping the agent')
        proc.kill()

    timer = threading.Timer(budget, expire) if budget else None
    if timer:
        timer.daemon = True
        timer.start()
    try:
        totals = stream_pi(proc, trace_path, log)
    finally:
        proc.wait()
        if timer:
            timer.cancel()
    return proc.returncode, totals, timed_out.is_set()


def run_capture(cmd, log=print, check=False):
    log('$ ' + ' '.join(shlex.quote(c) for c in cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RunnerError(f'{cmd[0]} {cmd[1] if len(cmd) > 1 else ""} failed ({proc.returncode}): {proc.stderr.strip()}')
    if proc.stderr.strip():
        log(proc.stderr.strip()[:2000])
    return proc


# ------------------------------------------------------------------ OpenShell


SANDBOX_NAME_MAX = 19  # OpenShell 0.1.x refuses a longer sandbox name: "name exceeds maximum length (24 > 19)" (FA-03, 2026-11-23)


def sandbox_name(run):
    """The sandbox and run-image name from the run directory: lowercase [a-z0-9-], at most SANDBOX_NAME_MAX characters. A
    longer run name keeps its first 12 characters plus a 6-character digest of the whole, so arms with long names stay distinct
    (recorded as sandbox_name in RUN-meta.json)."""
    name = re.sub(r'[^a-z0-9-]+', '-', Path(run).name.lower()).strip('-') or 'cyber-run'
    if len(name) > SANDBOX_NAME_MAX:
        digest = hashlib.sha1(name.encode()).hexdigest()[:6]
        name = name[:SANDBOX_NAME_MAX - 7].rstrip('-') + '-' + digest
    return name


def stage_context(run, excluded, arms, mp):
    """The build context of the per-run image beside the run (make_policy.image_plan, D-15): sandbox/ is RUN without
    data/documents, sandbox-documents/ the documents when the arm mounts them, plus the Dockerfile."""
    staged = beside(run, '-staged')
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir()
    plan = mp.image_plan(dict(arms), run)
    for item in plan['context']:
        if item['context_path'] == 'sandbox':
            copy_tree(run, staged / 'sandbox', excluded, skip=lambda rel: Path(rel) == DOCUMENTS)
        else:
            copy_tree(Path(run) / DOCUMENTS, staged / item['context_path'], excluded)
    (staged / 'Dockerfile').write_text(plan['dockerfile'])
    return staged, f"{plan['tag_prefix']}:{sandbox_name(run)}"


DENIED_COUNT = re.compile(r'denied_action_count=(\d+)')


def count_denials(log_path, rules_path):
    """DENIED decision lines in the sandbox log plus the supervisor's denied_action_count=N sums, plus pending rule
    proposals. The lowercase word is not matched: the supervisor's heartbeat line says denied_action_count=0 every few
    seconds (FA-01's first run counted 45 of them as denials)."""
    count = 0
    try:
        for line in Path(log_path).read_text(errors='replace').splitlines():
            if 'DENIED' in line:
                count += 1
            else:
                m = DENIED_COUNT.search(line)
                if m:
                    count += int(m.group(1))
    except OSError:
        pass
    try:
        text = Path(rules_path).read_text(errors='replace')
    except OSError:
        return count
    try:
        doc = json.loads(text)
        items = doc if isinstance(doc, list) else (doc.get('rules') or doc.get('items') or [doc]) if isinstance(doc, dict) else []
        count += len(items)
    except ValueError:
        count += sum(1 for line in text.splitlines() if line.strip().startswith('{'))
    return count


def run_sandboxed(run, arms, image, policy_path, instruction, providers, mp, log=print, budget=None, ontology_host=None):
    """Step 3: the OpenShell sequence from sandbox/README.md. Every command line is printed before it runs.

    Documented in the OpenShell docs cited there: `sandbox create --name --from --policy --provider --gpu --upload
    src:dest`, `sandbox upload NAME SRC DEST`, `sandbox exec -n NAME -- CMD`, `sandbox download NAME PATH DEST`,
    `logs NAME --source sandbox`, `rule get NAME --status pending`, `sandbox delete NAME`.
    Unverified until the runtime spike runs on the host: `--detach` with `--upload` at create, repeating
    `--provider` for several profiles, the argument order of `sandbox download`, whether `rule get` prints JSON,
    and whether `exec` returns the inner command's exit status."""
    for binary in ('openshell', 'docker'):
        if shutil.which(binary) is None:
            raise RunnerError(f'{binary} is not installed; use --dry-run or --no-sandbox-demo on a laptop')
    name = sandbox_name(run)
    excluded = []
    staged, run_image = stage_context(run, excluded, arms, mp)
    commands = []
    pi_trace, atof_trace = beside(run, '-pi.jsonl'), beside(run, '-atof.jsonl')
    sandbox_log, rules_path = beside(run, '-sandbox.log'), beside(run, '-sandbox-rules.json')
    build = ['docker', 'build', '--build-arg', f'BASE={image}', '-t', run_image, str(staged)]
    create = ['openshell', 'sandbox', 'create', '--name', name, '--from', run_image, '--policy', str(policy_path)]
    for provider in providers:
        create += ['--provider', provider]
    create += list(mp.create_args(dict(arms))) if hasattr(mp, 'create_args') else (['--gpu'] if arms['gpu'] == 'gpu' else [])
    create += ['--detach']
    relay_config = RELAY_CONFIG.format(model=arms['model'])
    pi_args = ' '.join(shlex.quote(x) for x in pi_model_args(dict(arms)))
    exports = SANDBOX_EXPORTS + (f' AUTO_ONTOLOGY_HOST={shlex.quote(ontology_host)}' if ontology_host else '')
    inner = (f'cd {SANDBOX_ROOT} && {exports} && nemo-relay --config {relay_config} {HARNESS} -- --mode json {pi_args} -p '
             f'{shlex.quote(instruction)} < /dev/null')
    agent = ['openshell', 'sandbox', 'exec', '-n', name, '--', 'sh', '-c', inner]
    exit_status, totals, run_image_id, relay_exit_status, timed_out = None, None, None, None, False
    try:
        commands.append(build)
        run_capture(build, log, check=True)
        run_image_id = image_digest(run_image)
        commands.append(create)
        run_capture(create, log, check=True)
        commands.append(agent)
        exit_status, totals, timed_out = run_streamed(agent, pi_trace, log=log, budget=budget)
        relay_exit_status = exit_status
        if timed_out:
            # the sandbox is deleted in `finally`, which ends whatever the agent left running; the downloads below keep
            # what it produced inside the budget, and the grader scores that (FA-03)
            exit_status = TIMED_OUT_STATUS
        elif exit_status != 0 and totals.get('agent_end'):
            # Relay exits non-zero when its cleanup cannot kill processes the agent left behind (FA-01's first run:
            # 'terminate remaining coding-agent descendants: Operation not permitted' after Pi had finished); the run's
            # status follows the agent's own completion, and Relay's exit is kept beside it
            log(f'nemo-relay exited {exit_status} after the agent finished; recording the run as completed')
            exit_status = 0
        cat = ['openshell', 'sandbox', 'exec', '-n', name, '--', 'cat', ATOF_FILE]
        commands.append(cat)
        atof_trace.write_text(run_capture(cat, log).stdout)
        for directory in WRITABLE:
            # `sandbox download NAME SRC DEST` writes SRC's contents into DEST (FA-01's first run put every answer,
            # script and receipt flat into the run root), so DEST is the matching directory of the run
            download = ['openshell', 'sandbox', 'download', name, directory, str(Path(run) / directory) + '/']
            commands.append(download)
            run_capture(download, log)
        logs = ['openshell', 'logs', name, '--source', 'sandbox']
        commands.append(logs)
        sandbox_log.write_text(run_capture(logs, log).stdout)
        rules = ['openshell', 'rule', 'get', name, '--status', 'pending']
        commands.append(rules)
        rules_path.write_text(run_capture(rules, log).stdout)
    finally:
        delete = ['openshell', 'sandbox', 'delete', name]
        commands.append(delete)
        run_capture(delete, log)
        remove = ['docker', 'image', 'rm', run_image]
        commands.append(remove)
        run_capture(remove, log)
        shutil.rmtree(staged, ignore_errors=True)
    return {'exit_status': exit_status, 'denial_count': count_denials(sandbox_log, rules_path), 'usage': totals,
            'sandbox_name': name, 'run_image': run_image, 'run_image_id': run_image_id, 'relay_exit_status': relay_exit_status,
            'timed_out': timed_out,
            'commands': [' '.join(shlex.quote(c) for c in cmd) for cmd in commands]}


def run_demo(run, instruction, arms, log=print):
    """Step 4: Pi directly in RUN, no sandbox, no Relay. Never an eval."""
    if shutil.which(HARNESS) is None:
        raise RunnerError(f'{HARNESS} is not installed; the demo needs Pi on this machine')
    cmd = [HARNESS, '--mode', 'json', *pi_model_args(dict(arms)), '-p', instruction]
    exit_status, totals, _ = run_streamed(cmd, beside(run, '-pi.jsonl'), cwd=str(run), log=log)
    return {'exit_status': exit_status, 'denial_count': None, 'usage': totals, 'sandbox_name': None,
            'commands': [' '.join(shlex.quote(c) for c in cmd)]}


def run_docker_sandbox(run, instruction, sandbox_name, arms, log=print):
    """Step 4 (demo variant): Pi inside an existing Docker Sandbox (`sbx`) container that mounts the project at
    the same absolute path. Docker Sandbox isolates the file system but its network policy is whatever the machine or
    organization configures, not the per-arm OpenShell policy of C-07, so this is a demo, never an eval: a model or
    embedding host the sandbox policy denies shows up as a blocked component and must be reported as blocked."""
    if shutil.which('sbx') is None:
        raise RunnerError('sbx is not installed; the Docker Sandbox demo needs the sbx CLI (docs.docker.com, Docker Sandbox)')
    run = Path(run).resolve()
    pi_args = ' '.join(shlex.quote(x) for x in pi_model_args(dict(arms)))
    inner = f'cd {shlex.quote(str(run))} && exec {HARNESS} --mode json {pi_args} -p {shlex.quote(instruction)}'
    cmd = ['sbx', 'exec', '-i', sandbox_name, 'bash', '-lc', inner]
    exit_status, totals, _ = run_streamed(cmd, beside(run, '-pi.jsonl'), cwd=None, log=log)
    return {'exit_status': exit_status, 'denial_count': None, 'usage': totals, 'sandbox_name': sandbox_name,
            'commands': [' '.join(shlex.quote(c) for c in cmd)]}


# ------------------------------------------------------------------ meta


def pi_model_args(arms):
    """`--provider P --model M` for Pi, from the model arm (SP-02 showed Pi runs nothing without them)."""
    agent = models_for({**arms, 'retrieval': 'none'})
    model = agent.get('route_model') or agent.get('id')
    if not model:
        raise RunnerError(f"no agent model for arm model={arms['model']} (example models.json or evals frontier_model.json)")
    return ['--provider', PI_PROVIDERS[arms['model']], '--model', model]


def models_for(arms):
    data = json.loads((EXAMPLE / 'models.json').read_text())
    kit = json.loads((KIT / 'frontier_model.json').read_text())  # the frontier arm lives with the evals, not the example
    agent = {**(kit.get('agent_models') or {}), **(data.get('agent_models') or {})}.get(arms['model']) or {}
    models = {'arm': arms['model'], **agent}
    if arms['retrieval'] == 'nemotron':
        models['embed'] = (data.get('embed') or {}).get('model')
        models['rerank'] = (data.get('rerank') or {}).get('model')
    return models


def write_meta(run, meta):
    path = beside(run, '-meta.json')
    path.write_text(json.dumps(meta, indent=2) + '\n')
    return path


# ------------------------------------------------------------------ main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, help='generator output (OUT); its sibling OUT-truth is never touched')
    ap.add_argument('--arms', required=True, help='retrieval=...,ontology=...,gpu=...,model=...')
    ap.add_argument('--run', required=True, type=Path, help='run directory to create (RUN); traces land beside it')
    ap.add_argument('--dry-run', action='store_true', help='build RUN and the policy, start nothing')
    ap.add_argument('--no-sandbox-demo', action='store_true', help='laptop only: run Pi directly, not an eval')
    ap.add_argument('--docker-sandbox', metavar='NAME',
                    help='laptop only: run Pi inside the existing Docker Sandbox (sbx) container NAME that mounts this project; RUN must '
                         'lie inside the mounted project; records sandbox "docker-sbx (demo, not eval)", not an eval')
    ap.add_argument('--image', help=f'sandbox image (default {DEFAULT_IMAGE}, {DEFAULT_IMAGE_GPU} for gpu=gpu)')
    ap.add_argument('--instruction', default=INSTRUCTION, help='the one instruction sent to the agent')
    ap.add_argument('--provider', action='append', help='OpenShell provider profile to attach (default: make_policy.providers_needed)')
    ap.add_argument('--budget', type=int, default=DEFAULT_BUDGET, metavar='SECONDS',
                    help=f'wall-clock budget of the sandboxed run (default {DEFAULT_BUDGET}); recorded in RUN-meta.json as budget_s; a run that '
                         f'hits it is stopped, recorded timed_out with exit_status {TIMED_OUT_STATUS}, and graded on what it produced')
    args = ap.parse_args(argv)
    if sum(bool(x) for x in (args.dry_run, args.no_sandbox_demo, args.docker_sandbox)) > 1:
        ap.error('--dry-run, --no-sandbox-demo and --docker-sandbox exclude each other')
    try:
        arms = parse_arms(args.arms)
    except RunnerError as exc:
        ap.error(str(exc))
    image = args.image or (DEFAULT_IMAGE_GPU if arms['gpu'] == 'gpu' else DEFAULT_IMAGE)
    run = args.run
    started = now_utc()
    meta = {'run': str(run), 'out': str(args.out), 'arms': arms, 'models': models_for(arms), 'image': image,
            'image_digest': None, 'policy_sha256': None, 'policy_path': None, 'versions': versions(),
            'started_utc': started, 'ended_utc': None, 'exit_status': None, 'denial_count': None, 'sandbox': None,
            'instruction': args.instruction, 'skills': None, 'runtimes_kept': None, 'harness': HARNESS,
            'providers': None, 'excluded': None, 'commands': [], 'budget_s': args.budget, 'timed_out': False, 'ontology_host': None}
    try:
        built = build_run(args.out, run, arms)
        meta.update(skills=built['skills'], runtimes_kept=built['runtimes_kept'], excluded=built['excluded'])
        print(f'RUN {run}: {len(built["skills"])} skills, runtimes kept {built["runtimes_kept"]}')
        host = ontology_host(arms, required=not (args.dry_run or args.no_sandbox_demo or args.docker_sandbox))
        if host:
            os.environ['AUTO_ONTOLOGY_HOST'] = host  # make_policy renders the deployment endpoint from the environment
            meta['ontology_host'] = host
        if arms.get('model') == 'frontier' and not (args.dry_run or args.no_sandbox_demo or args.docker_sandbox) \
                and not os.environ.get('FRONTIER_CHAT_HOST', '').strip():
            raise RunnerError('FRONTIER_CHAT_HOST is not set: model=frontier is blocked, not run against the policy placeholder '
                              '(no chat endpoint is built in; set FRONTIER_CHAT_HOST and FRONTIER_MODEL_API_KEY, see sandbox/README.md)')
        mp = load_make_policy()
        policy_path, sha, _ = render_policy(mp, arms, run)
        meta.update(policy_sha256=sha, policy_path=str(policy_path))
        providers = args.provider or (list(mp.providers_needed(dict(arms))) if hasattr(mp, 'providers_needed') else [])
        meta['providers'] = providers
        print(f'policy {policy_path} sha256 {sha}')
        if args.dry_run:
            meta['sandbox'] = DRY_RUN_SANDBOX
            result = None
        elif args.no_sandbox_demo:
            meta['sandbox'] = DEMO_SANDBOX
            result = run_demo(run, args.instruction, arms)
        elif args.docker_sandbox:
            meta['sandbox'] = DOCKER_SBX_SANDBOX
            result = run_docker_sandbox(run, args.instruction, args.docker_sandbox, arms)
        else:
            meta['sandbox'] = OPENSHELL_SANDBOX
            meta['image_digest'] = image_digest(image)
            result = run_sandboxed(run, arms, image, policy_path, args.instruction, providers, mp, budget=args.budget, ontology_host=host)
        if result:
            meta.update(exit_status=result['exit_status'], denial_count=result['denial_count'], usage=result['usage'],
                        sandbox_name=result['sandbox_name'], commands=result['commands'],
                        run_image=result.get('run_image'), run_image_id=result.get('run_image_id'),
                        relay_exit_status=result.get('relay_exit_status'), timed_out=bool(result.get('timed_out')))
    except RunnerError as exc:
        meta.update(ended_utc=now_utc(), error=str(exc))
        if Path(run).is_dir():
            write_meta(run, meta)
        print(f'error: {exc}', file=sys.stderr)
        return 2
    meta['ended_utc'] = now_utc()
    path = write_meta(run, meta)
    print(f'meta {path} sandbox {meta["sandbox"]!r} exit_status {meta["exit_status"]}' + (' (timed out)' if meta['timed_out'] else ''))
    if args.dry_run:
        return 0
    return 0 if meta['exit_status'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
