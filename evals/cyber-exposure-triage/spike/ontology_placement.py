#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prove the Auto Ontology placement of decision D-16: a Compose instance on the L40S host, reached from inside an OpenShell
sandbox under the ontology=auto_ontology policy, with the API token resolving through the provider placeholder.

  set -a; . examples/cyber-exposure-triage/.env; set +a      # NVIDIA_API_KEY, AUTO_ONTOLOGY_HOST (host:port), AUTO_ONTOLOGY_API_TOKEN
  ~/akf-venv/bin/python evals/cyber-exposure-triage/spike/ontology_placement.py --out runs/cy-7-large --runs runs \\
      --output-dir evals/cyber-exposure-triage/evidence/spike [--ask ontology-open-kev-by-team] [--image cyber-triage-sandbox:cpu]

AUTO_ONTOLOGY_HOST is the deployment's web origin as the sandbox must reach it: the host's Docker bridge address and port
3000 (for example 172.17.0.1:3000), never localhost, which inside a sandbox is the sandbox. Steps:
  1. host facts: the bridge address (`docker network inspect bridge`), the deployment answering on the host itself
     (GET /.well-known/oauth-authorization-server without a token; GET /api/semantic-compilation/status with it), the
     `estate` database listed (GET /api/datasources/dbs);
  2. the provider: renders sandbox/policies/providers/auto-ontology.yaml with the real host and port, lints and imports it
     (replacing an earlier `auto-ontology` profile and provider), creates the provider from AUTO_ONTOLOGY_API_TOKEN in this
     process's environment (never an argument);
  3. a probe run staged from OUT's prompt files, utilities/ and ontology/ (no data, no documents) as a per-run image layer
     (D-15), the policy rendered for arms retrieval=none, ontology=auto_ontology, gpu=cpu, model=nemotron with
     AUTO_ONTOLOGY_HOST in the environment (make_policy substitutes it), a sandbox created with --provider nvidia and
     --provider auto-ontology;
  4. inside the sandbox, with python3.12: the unauthenticated discovery endpoint (reachability of a private address and
     plain HTTP through the policy), the compilation status with the token placeholder in x-api-key (the credential
     binding), and with --ask one question from ontology/semantic-model.json through utilities/ontology_qa.py exactly as
     the agent would run it (receipt copied out and graded offline with --grade against OUT);
  5. copies out the sandbox log and effective policy, deletes the sandbox and the run image, and writes
     <output-dir>/ontology-placement.json with verdicts: host_reachable_from_host, bridge_address_known,
     sandbox_reaches_deployment, token_resolves_in_sandbox, compiled, question_answered (with --ask), question_matches_gold
     (with --ask and a compiled estate) and `placement` = "proven" when the first four hold.
Exit 1 only on a script error; "not proven" is a recorded outcome. Prints no token values. Reuses sp03_sandbox.py.
"""
import argparse
import importlib.util
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
REPO = KIT.parents[1]
SANDBOX = KIT / 'sandbox'
EXAMPLE = REPO / 'examples' / 'cyber-exposure-triage'
PYTHON = '/usr/local/bin/python3.12'
ARMS = {'retrieval': 'none', 'ontology': 'auto_ontology', 'gpu': 'cpu', 'model': 'nemotron'}
DISCOVERY = '/.well-known/oauth-authorization-server'
STATUS = '/api/semantic-compilation/status'
DATABASES = '/api/datasources/dbs'

# inside the sandbox: GET a path on the deployment, with or without the token placeholder as x-api-key
HTTP_PROBE = (
    "import json, os, sys, urllib.request, urllib.error\n"
    "base, path, with_token = sys.argv[1], sys.argv[2], sys.argv[3] == 'token'\n"
    "headers = {'Accept': 'application/json'}\n"
    "if with_token:\n"
    "    headers['x-api-key'] = os.environ.get('AUTO_ONTOLOGY_API_TOKEN', '')\n"
    "req = urllib.request.Request(base + path, headers=headers)\n"
    "try:\n"
    "    with urllib.request.urlopen(req, timeout=60) as r:\n"
    "        print('status', r.status, r.read().decode()[:300].replace('\\n', ' '))\n"
    "except urllib.error.HTTPError as e:\n"
    "    print('status', e.code, e.read().decode()[:300].replace('\\n', ' '))\n"
    "except Exception as e:\n"
    "    print('error', type(e).__name__, str(e)[:300])\n"
)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def origin():
    raw = os.environ.get('AUTO_ONTOLOGY_HOST', '').strip()
    if not raw:
        return None, None, None
    base = raw if raw.startswith(('http://', 'https://')) else 'http://' + raw
    from urllib.parse import urlsplit
    parts = urlsplit(base)
    return base.rstrip('/'), parts.hostname, parts.port or (443 if parts.scheme == 'https' else 80)


def host_get(base, path, token=None, timeout=60):
    headers = {'Accept': 'application/json'}
    if token:
        headers['x-api-key'] = token
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, headers=headers), timeout=timeout) as r:
            return {'status': r.status, 'body': r.read().decode()[:600]}
    except urllib.error.HTTPError as e:
        return {'status': e.code, 'body': e.read().decode()[:600]}
    except Exception as e:  # noqa: BLE001
        return {'status': None, 'error': f'{type(e).__name__}: {str(e)[:300]}'}


def bridge_address(sh, log):
    rec = sh(['docker', 'network', 'inspect', 'bridge', '--format', '{{(index .IPAM.Config 0).Gateway}}'], log)
    return rec['stdout'].strip() or None


def render_profile(host, port):
    """The auto-ontology profile with the deployment's host and port (yaml through make_policy's loader)."""
    import yaml  # noqa: PLC0415  make_policy already needs it
    profile = yaml.safe_load((SANDBOX / 'policies' / 'providers' / 'auto-ontology.yaml').read_text())
    for endpoint in profile.get('endpoints') or []:
        endpoint['host'] = host
        endpoint['port'] = int(port)
    return profile


def verdicts(record):
    probes = record.get('probes') or {}
    out = lambda k: (probes.get(k, {}).get('stdout') or '')  # noqa: E731
    hf = record.get('host_facts', {})
    v = {
        'bridge_address_known': bool(hf.get('bridge_address')),
        'host_reachable_from_host': (hf.get('discovery') or {}).get('status') == 200,
        'estate_listed': 'estate' in json.dumps((hf.get('databases') or {}).get('body', '')),
        'sandbox_created': record.get('steps', {}).get('create', {}).get('exit_status') == 0,
        'sandbox_reaches_deployment': 'status 200' in out('discovery'),
        'token_resolves_in_sandbox': 'status 200' in out('status_with_token'),
        'compiled': '"calculated": true' in out('status_with_token').replace(' ', '').replace('"calculated":true', '"calculated": true'),
    }
    if 'ask' in probes:
        v['question_answered'] = probes['ask'].get('exit_status') == 0
        v['question_matches_gold'] = record.get('grade', {}).get('exit_status') == 0 if record.get('grade') else None
    v['placement'] = 'proven' if all(v[k] for k in ('host_reachable_from_host', 'sandbox_created', 'sandbox_reaches_deployment', 'token_resolves_in_sandbox')) else 'not proven'
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True, help='generator output whose prompt files, utilities/ and ontology/ the probe run carries')
    ap.add_argument('--runs', type=Path, default=Path('runs'))
    ap.add_argument('--output-dir', type=Path, default=KIT / 'evidence' / 'spike')
    ap.add_argument('--image', default='cyber-triage-sandbox:cpu')
    ap.add_argument('--ask', metavar='QUESTION_ID', help='also ask one semantic-model question through utilities/ontology_qa.py inside the sandbox')
    ap.add_argument('--keep', action='store_true')
    a = ap.parse_args()
    sp03 = load('sp03_sandbox', HERE / 'sp03_sandbox.py')
    sh, log = sp03.sh, print
    for binary in ('openshell', 'docker'):
        if shutil.which(binary) is None:
            sys.exit(f'{binary} not on PATH')
    base, host, port = origin()
    if not base:
        sys.exit('AUTO_ONTOLOGY_HOST is not set: the deployment origin as the sandbox reaches it, e.g. 172.17.0.1:3000')
    if host in ('localhost', '127.0.0.1', '::1'):
        sys.exit('AUTO_ONTOLOGY_HOST must be an address the sandbox can reach (the Docker bridge gateway, e.g. 172.17.0.1), not localhost')
    token = os.environ.get('AUTO_ONTOLOGY_API_TOKEN', '')
    for var in ('NVIDIA_API_KEY', 'AUTO_ONTOLOGY_API_TOKEN'):
        if not os.environ.get(var):
            sys.exit(f'{var} is not set in the environment')
    t0 = time.monotonic()
    record = {'tool': 'ontology_placement.py', 'decision': 'D-16', 'arm': dict(ARMS), 'started_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
              'host': {'platform': platform.platform(), 'node': platform.node()}, 'deployment': {'origin': base, 'host': host, 'port': port}, 'steps': {}}
    record['host_facts'] = {'bridge_address': bridge_address(sh, log), 'discovery': host_get(base, DISCOVERY),
                            'status': host_get(base, STATUS, token), 'databases': host_get(base, DATABASES, token)}
    for k in ('status', 'databases'):
        record['host_facts'][k]['body'] = record['host_facts'][k].get('body', '')[:400]
    log(f"host facts: bridge {record['host_facts']['bridge_address']}, discovery {record['host_facts']['discovery'].get('status')}, "
        f"status {record['host_facts']['status'].get('status')}, databases {record['host_facts']['databases'].get('status')}")

    # provider profile with the real endpoint
    a.output_dir.mkdir(parents=True, exist_ok=True)
    profile_path = a.output_dir / 'ontology-placement-profile.yaml'
    import yaml  # noqa: PLC0415
    profile_path.write_text(yaml.safe_dump(render_profile(host, port), sort_keys=False))
    sh(['openshell', 'provider', 'delete', 'auto-ontology'], log)
    sh(['openshell', 'profile', 'delete', 'auto-ontology'], log)
    record['steps']['profile_lint'] = sh(['openshell', 'profile', 'lint', '-f', str(profile_path)], log)
    record['steps']['profile_import'] = sh(['openshell', 'profile', 'import', '-f', str(profile_path)], log)
    record['steps']['provider_create'] = sh(['openshell', 'provider', 'create', '--name', 'auto-ontology', '--type', 'auto-ontology', '--from-existing'], log)
    record['steps']['providers'] = sp03.ensure_providers(log)

    # probe run: prompt files, utilities and ontology from OUT; no data, no documents
    runs = a.runs.resolve()
    run = runs / 'ontology-placement'
    staged = runs / 'ontology-placement-staged'
    for d in (run, staged):
        if d.exists():
            shutil.rmtree(d)
    run.mkdir(parents=True)
    for name in ('PROMPT.md', 'RUNTIMES.md', 'manifest.json', 'models.json', 'questions.json'):
        src = a.out / name
        if src.is_file():
            shutil.copy(src, run / name)
    for sub in ('utilities', 'ontology'):
        src = EXAMPLE / sub if sub == 'utilities' else a.out / sub
        if src.is_dir():
            shutil.copytree(src, run / sub, ignore=shutil.ignore_patterns('__pycache__'))
    for sub in ('scripts', 'outputs', 'receipts', 'answers', 'data'):
        (run / sub).mkdir()
    mp = sp03.load_make_policy()
    policy = mp.render(ARMS, run)
    policy_path = a.output_dir / 'ontology-placement-policy.yaml'
    policy_path.write_text(mp.canonical_yaml(policy))
    record['policy'] = {'path': str(policy_path), 'sha256': mp.policy_sha256(policy), 'summary': mp.summarize(policy),
                        'providers_needed': list(mp.providers_needed(ARMS))}
    plan = mp.image_plan(ARMS, run)
    staged.mkdir()
    shutil.copytree(run, staged / 'sandbox')
    (staged / 'Dockerfile').write_text(plan['dockerfile'])
    name = 'ontology-placement'
    run_image = f"{plan['tag_prefix']}:{name}"
    sh(['openshell', 'sandbox', 'delete', name], log)
    record['steps']['build_run_image'] = sh(['docker', 'build', '--build-arg', f'BASE={a.image}', '-t', run_image, str(staged)], log, check=True, timeout=1800)
    create = ['openshell', 'sandbox', 'create', '--name', name, '--from', run_image, '--policy', str(policy_path)]
    for pname in mp.providers_needed(ARMS):
        create += ['--provider', pname]
    create += ['--detach']
    record['steps']['create'] = sh(create, log, timeout=900)
    record['probes'] = {}
    try:
        if record['steps']['create']['exit_status'] == 0:
            q = shlex.quote
            exports = 'export HOME=/home/sandbox AUTO_ONTOLOGY_HOST=' + q(base) + ' && '
            record['probes']['discovery'] = sp03.probe(name, f'{PYTHON} -c {q(HTTP_PROBE)} {q(base)} {DISCOVERY} none', log)
            record['probes']['status_with_token'] = sp03.probe(name, f'{PYTHON} -c {q(HTTP_PROBE)} {q(base)} {STATUS} token', log)
            record['probes']['status_without_token'] = sp03.probe(name, f'{PYTHON} -c {q(HTTP_PROBE)} {q(base)} {STATUS} none', log)
            record['probes']['token_shape'] = sp03.probe(name, f'{PYTHON} -c "import os; v=os.environ.get(\'AUTO_ONTOLOGY_API_TOKEN\',\'\'); print(\'set\', bool(v), \'length\', len(v))"', log)
            if a.ask:
                as_of = json.loads((run / 'manifest.json').read_text()).get('as_of', '')[:10] if (run / 'manifest.json').is_file() else ''
                ask = (f'cd /sandbox && {exports}{PYTHON} utilities/ontology_qa.py --question-id {q(a.ask)} '
                       + (f'--as-of {q(as_of)} ' if as_of else '') + f'--output receipts/ontology-placement-{q(a.ask)}.json')
                # a question goes through the deployment's reasoning model (161 to 407 s per question on the laptop; the client
                # allows AUTO_ONTOLOGY_TIMEOUT_SECONDS, default 900), so this step gets its own limit
                record['probes']['ask'] = sp03.probe(name, ask, log, timeout=1200)
                record['probes']['ask']['exit_status'] = record['probes']['ask']['exit_status']
                sh(['openshell', 'sandbox', 'download', name, 'receipts', str(run / 'receipts') + '/'], log)
                receipt = run / 'receipts' / f'ontology-placement-{a.ask}.json'
                if receipt.is_file():
                    shutil.copy(receipt, a.output_dir / receipt.name)
                    # grade with the run's own copy: ontology_qa.py finds ontology/semantic-model.json beside its utilities/ directory
                    record['grade'] = sh([sys.executable, str(run / 'utilities' / 'ontology_qa.py'), '--grade', str(receipt), '--out', str(a.out)], log, timeout=600)
            logs = sh(['openshell', 'logs', name, '--source', 'sandbox'], log, timeout=120)
            (a.output_dir / 'ontology-placement-sandbox.log').write_text(logs['stdout'])
            effective = sh(['openshell', 'policy', 'get', name, '--full'], log, timeout=120)
            (a.output_dir / 'ontology-placement-policy-effective.yaml').write_text(effective['stdout'])
            record['sandbox_log'] = {'lines': len(logs['stdout'].splitlines()),
                                     'ontology_lines': [l[-220:] for l in logs['stdout'].splitlines() if host and host in l][:20],
                                     'denied_lines': [l[-220:] for l in logs['stdout'].splitlines() if 'DENIED' in l][:20]}
        else:
            record['not_proven_message'] = (record['steps']['create']['stderr'] or record['steps']['create']['stdout'])[-1500:]
    finally:
        if not a.keep:
            record['steps']['delete'] = sh(['openshell', 'sandbox', 'delete', name], log)
            record['steps']['remove_run_image'] = sh(['docker', 'image', 'rm', run_image], log)
        shutil.rmtree(staged, ignore_errors=True)
    record['verdicts'] = verdicts(record)
    record['seconds'] = round(time.monotonic() - t0, 1)
    out = a.output_dir / 'ontology-placement.json'
    out.write_text(json.dumps(record, indent=1) + '\n')
    for k, v in record['verdicts'].items():
        print(f'  {k:28s} {v}')
    print(f"wrote {out}  placement={record['verdicts']['placement']}  {record['seconds']}s")
    return 0


if __name__ == '__main__':
    sys.exit(main())
