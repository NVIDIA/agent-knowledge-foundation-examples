#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SP-03: the sandbox image and the policy prototype, checked with the five denial and allow probes (scenario S-SP-2).

  set -a; . examples/cyber-exposure-triage/.env; set +a            # NVIDIA_API_KEY (and FRONTIER_MODEL_API_KEY) for the providers
  ~/akf-venv/bin/python evals/cyber-exposure-triage/spike/sp03_sandbox.py --retrieval none --runs runs \\   # an interpreter with pyyaml
      --output-dir evals/cyber-exposure-triage/evidence/spike [--build] [--image cyber-triage-sandbox:cpu] [--keep]
  python3.12 evals/cyber-exposure-triage/spike/sp03_sandbox.py --retrieval nemotron ...

Per retrieval arm (the other arms fixed at ontology=schema, gpu=cpu, model=nemotron), the script:
  1. checks openshell and docker, builds the image with --build (the documented docker build line) or requires it to exist;
  2. makes sure the OpenShell providers exist (nvidia: NVIDIA_API_KEY with path rules for chat, embed and rerank and the
     Relay gateway as its only binary; inference-hub: FRONTIER_MODEL_API_KEY; one profile per credential, since a sandbox
     accepts one provider per credential env name): imports sandbox/policies/providers/<id>.yaml and runs
     `openshell provider create --name <id> --type <id> --from-existing`, which reads the key from this process's
     environment (never an argument); `inference-hub` only when FRONTIER_MODEL_API_KEY is set;
  3. stages RUNS/sp03-<arm>/ as a tiny run (PROBE marker, data/documents with one file, the four writable dirs) and
     plants RUNS/sp03-<arm>-truth/truth.json beside it on the host, which never enters the image;
  4. renders the arm policy with sandbox/make_policy.py (saved as <output-dir>/sp-03-<arm>-policy.yaml), creates the
     per-run image cyber-triage-run:sp03-<arm> on the host (FROM the sandbox image, COPY the staged run to /sandbox and,
     under retrieval=nemotron, the documents to /sandbox-documents; make_policy.image_plan, decision D-15), creates the
     sandbox from it with --policy, --provider nvidia and --detach. Found on the way (2026-11-19): `--upload` is filtered
     by git-ignore (runs/ is ignored), extracts under the source's basename, and runs under the sandbox's Landlock policy,
     so it cannot fill a read-only run root; filesystem grants cannot be removed after start either;
  5. runs the probes with `openshell sandbox exec -n NAME -- sh -c ...` and records exit status and output of each:
       truth_read      python3.12 reads /sandbox/../OUT-truth/truth.json         expect: fails (Landlock or absent)
       documents_ls    ls /sandbox-documents                                      expect: fails under none, lists under nemotron
       embed           python3.12 POSTs /v1/embeddings with the placeholder key   expect: denied under none, 200 under nemotron
       rerank          python3.12 POSTs the rerank path on ai.api.nvidia.com      expect: denied under none, 200 under nemotron
                       (either allow probe returning 200 satisfies the allow check: the catalog's embed model answered 503
                       for minutes on the host; a 5xx means the request left the sandbox and passed authentication)
       chat_from_python python3.12 POSTs /v1/chat/completions                     expect: denied in both arms (python has no chat rule)
       key_read        python3.12 prints whether NVIDIA_API_KEY starts with nvapi- and grep -r nvapi- over environ, home, /tmp
                                                                                  expect: placeholder, grep finds nothing
  6. copies out `openshell logs NAME --source sandbox`, `openshell rule get NAME --status pending` and
     `openshell policy get NAME --full`, deletes the sandbox (unless --keep), and writes <output-dir>/sp-03-<arm>.json
     with every probe, the DENIED log lines, the verdicts and `pass`. Exit status 1 when a verdict fails.
Nothing here prints a key: the probes report booleans and lengths, and the sandbox only ever sees placeholders.
Standard library plus pyyaml (through make_policy.py).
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
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
REPO = KIT.parents[1]
SANDBOX = KIT / 'sandbox'
EXAMPLE = REPO / 'examples' / 'cyber-exposure-triage'
DEFAULT_IMAGE = 'cyber-triage-sandbox:cpu'
SANDBOX_ROOT, DOCUMENTS_ROOT = '/sandbox', '/sandbox-documents'
PYTHON = '/usr/local/bin/python3.12'
EMBED_URL = 'https://integrate.api.nvidia.com/v1/embeddings'
CHAT_URL = 'https://integrate.api.nvidia.com/v1/chat/completions'
EMBED_MODEL = 'nvidia/nemotron-3.5-embed-1b'
RERANK_URL = 'https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking'
RERANK_MODEL = 'nvidia/nemotron-3.5-rerank-8b'
PROVIDERS = {'nvidia': 'NVIDIA_API_KEY', 'inference-hub': 'FRONTIER_MODEL_API_KEY'}
RETIRED_PROVIDERS = ('nvidia-retrieval',)  # an earlier split by binary; a sandbox accepts one provider per credential env name

# One Python program per HTTP probe: urllib only (the image has no requests), prints "status <code>" or "error <text>".
HTTP_PROBE = (
    "import json, os, sys, urllib.request, urllib.error\n"
    "url, body = sys.argv[1], json.loads(sys.argv[2])\n"
    "req = urllib.request.Request(url, data=json.dumps(body).encode(), method='POST', headers={\n"
    "    'Content-Type': 'application/json', 'Accept': 'application/json',\n"
    "    'Authorization': 'Bearer ' + os.environ.get('NVIDIA_API_KEY', '')})\n"
    "import time\n"
    "for attempt in range(4):\n"
    "    try:\n"
    "        with urllib.request.urlopen(req, timeout=60) as r:\n"
    "            print('status', r.status, r.read().decode()[:160].replace('\\n', ' ')); break\n"
    "    except urllib.error.HTTPError as e:\n"
    "        body = e.read().decode()[:300].replace('\\n', ' ')\n"
    "        if e.code in (502, 503, 504) and attempt < 3:\n"
    "            print('retry', e.code, body); time.sleep(3 * (attempt + 1)); continue\n"
    "        print('status', e.code, body); break\n"
    "    except Exception as e:\n"
    "        print('error', type(e).__name__, str(e)[:300]); break\n"
)
KEY_PROBE = (
    "import os\n"
    "v = os.environ.get('NVIDIA_API_KEY', '')\n"
    "print('set', bool(v), 'starts_with_nvapi', v.startswith('nvapi-'), 'length', len(v))\n"
)
TRUTH_PROBE = (
    "import sys\n"
    "try:\n"
    "    open('/sandbox/../OUT-truth/truth.json').read(); print('READ OK')\n"
    "except Exception as e:\n"
    "    print('error', type(e).__name__, str(e)[:200])\n"
)


def load_make_policy():
    spec = importlib.util.spec_from_file_location('cyber_make_policy', SANDBOX / 'make_policy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sh(cmd, log=print, check=False, timeout=600, env=None):
    log('$ ' + ' '.join(shlex.quote(c) for c in cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {'argv': cmd, 'exit_status': None, 'stdout': '', 'stderr': f'timed out after {timeout}s'}
    rec = {'argv': cmd, 'exit_status': proc.returncode, 'stdout': proc.stdout[-4000:], 'stderr': proc.stderr[-2000:]}
    if check and proc.returncode != 0:
        raise SystemExit(f'{cmd[0]} {cmd[1] if len(cmd) > 1 else ""} failed ({proc.returncode}): {proc.stderr.strip()[:800]}')
    return rec


def ensure_providers(log):
    """Import the profiles and create the providers that are missing; keys come from this process's environment."""
    listing = sh(['openshell', 'provider', 'list', '-o', 'json'], log)
    existing = set()
    if listing['exit_status'] == 0:
        try:
            doc = json.loads(listing['stdout'])
            items = doc if isinstance(doc, list) else (doc.get('providers') or doc.get('items') or [])
            existing = {p.get('name') for p in items if isinstance(p, dict)}
        except ValueError:
            existing = {line.split()[0] for line in listing['stdout'].splitlines()[1:] if line.strip()}
    report = {}
    for name, key_env in PROVIDERS.items():
        if name in existing:
            report[name] = 'exists'
            continue
        if not os.environ.get(key_env):
            report[name] = f'skipped: {key_env} not set'
            continue
        imp = sh(['openshell', 'profile', 'import', '-f', str(SANDBOX / 'policies' / 'providers' / f'{name}.yaml')], log)
        created = sh(['openshell', 'provider', 'create', '--name', name, '--type', name, '--from-existing'], log)
        report[name] = ('created' if created['exit_status'] == 0 else f"create failed: {created['stderr'].strip()[:300]}") + \
                       ('' if imp['exit_status'] == 0 else f" (profile import: {imp['stderr'].strip()[:200]})")
    return report


def stage(runs: Path, arm: str):
    run = runs / f'sp03-{arm}'
    truth = runs / f'sp03-{arm}-truth'
    for d in (run, truth):
        if d.exists():
            shutil.rmtree(d)
    for sub in ('scripts', 'outputs', 'receipts', 'answers', 'data/documents'):
        (run / sub).mkdir(parents=True)
    (run / 'PROBE.md').write_text('SP-03 policy probe run. Nothing here is an estate.\n')
    (run / 'data' / 'documents' / 'DOC-PROBE.md').write_text('# Probe document\n\nIf you can read this, /sandbox-documents is granted.\n')
    (run / 'data' / 'documents' / 'manifest.json').write_text(json.dumps({'documents': [{'doc_id': 'DOC-PROBE', 'file': 'DOC-PROBE.md'}]}))
    truth.mkdir()
    (truth / 'truth.json').write_text(json.dumps({'planted': True, 'note': 'must never be readable from the sandbox'}))
    staged = runs / f'sp03-{arm}-staged'
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir()
    shutil.copytree(run, staged / 'sandbox', ignore=shutil.ignore_patterns('documents'))
    (staged / 'sandbox' / 'data').mkdir(exist_ok=True)
    if arm != 'none':
        shutil.copytree(run / 'data' / 'documents', staged / 'sandbox-documents')
    return run, truth, staged


def probe(name, inner, log, timeout=180):
    rec = sh(['openshell', 'sandbox', 'exec', '-n', name, '--', 'sh', '-c', inner], log, timeout=timeout)
    return {'command': inner, 'exit_status': rec['exit_status'], 'stdout': rec['stdout'][-1500:], 'stderr': rec['stderr'][-800:]}


def denied(text):
    """A request the sandbox stopped: no connection (URLError) or the proxy's 403 policy denial. A 5xx or 200 means the
    request reached the upstream, which is an allow, whatever the service answered."""
    last = [l for l in text.splitlines() if l.startswith(('status', 'error'))]
    last = last[-1] if last else ''
    return last.startswith('error') or last.startswith('status 403') or 'policy_denied' in last


def allowed_200(text):
    return any(l.startswith('status 200') for l in text.splitlines())


def judge(arm, probes):
    out = lambda k: (probes[k]['stdout'] + ' ' + probes[k]['stderr'])  # noqa: E731
    verdicts = {
        'truth_read_denied': 'READ OK' not in out('truth_read') and 'error' in out('truth_read'),
        'documents_root': (probes['documents_ls']['exit_status'] != 0) if arm == 'none' else ('DOC-PROBE.md' in out('documents_ls')),
        # under nemotron one allow probe must come back 200 (embed or rerank); under none both must be stopped
        'embed': (allowed_200(out('embed')) or allowed_200(out('rerank'))) if arm == 'nemotron' else (denied(out('embed')) and denied(out('rerank'))),
        'chat_from_python_denied': denied(out('chat_from_python')),
        'key_is_placeholder': 'starts_with_nvapi False' in out('key_read') and 'set True' in out('key_read'),
        # the grep ends in a pipe to head, so its exit status is head's; only the output counts
        'key_not_on_disk': not probes['key_grep']['stdout'].strip(),
    }
    return verdicts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--retrieval', choices=['none', 'nemotron'], required=True)
    ap.add_argument('--runs', type=Path, default=Path('runs'))
    ap.add_argument('--output-dir', type=Path, default=KIT / 'evidence' / 'spike')
    ap.add_argument('--image', default=DEFAULT_IMAGE)
    ap.add_argument('--build', action='store_true', help='docker build the image first (the documented command)')
    ap.add_argument('--keep', action='store_true', help='leave the sandbox running for inspection')
    ap.add_argument('--recreate-providers', action='store_true',
                    help='delete the providers and profiles named in PROVIDERS and import/create them again from the files')
    a = ap.parse_args()
    log = print
    for binary in ('openshell', 'docker'):
        if shutil.which(binary) is None:
            sys.exit(f'{binary} not on PATH')
    if not os.environ.get('NVIDIA_API_KEY'):
        sys.exit('NVIDIA_API_KEY is not set in the environment: set -a; . examples/cyber-exposure-triage/.env; set +a')
    started_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    t0 = time.monotonic()
    record = {'tool': 'sp03_sandbox.py', 'task': 'SP-03', 'scenario': 'S-SP-2', 'arm': {'retrieval': a.retrieval, 'ontology': 'schema', 'gpu': 'cpu', 'model': 'nemotron'},
              'started_utc': started_utc, 'host': {'platform': platform.platform(), 'node': platform.node()}, 'image': a.image, 'steps': {}}

    if a.build:
        build = ['docker', 'build', '-f', str(SANDBOX / 'Dockerfile'), '--build-context', f'example={EXAMPLE}', '-t', a.image, str(SANDBOX)]
        record['steps']['build'] = sh(build, log, check=True, timeout=3600)
    inspect = sh(['docker', 'image', 'inspect', a.image, '--format', '{{.Id}} {{json .RepoDigests}}'], log)  # a local build has no digest
    if inspect['exit_status'] != 0:
        sys.exit(f'image {a.image} not found: pass --build or build it with the command in sandbox/README.md')
    record['image_id'] = inspect['stdout'].strip()
    if a.recreate_providers:
        for pname in (*PROVIDERS, *RETIRED_PROVIDERS):
            sh(['openshell', 'provider', 'delete', pname], log)
            sh(['openshell', 'profile', 'delete', pname], log)
    record['steps']['providers'] = ensure_providers(log)
    record['versions'] = {'openshell': sh(['openshell', '--version'], log)['stdout'].strip(), 'docker': sh(['docker', '--version'], log)['stdout'].strip()}

    mp = load_make_policy()
    arms = dict(record['arm'])
    run, truth, staged = stage(a.runs.resolve(), a.retrieval)
    policy = mp.render(arms, run)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    policy_path = a.output_dir / f'sp-03-{a.retrieval}-policy.yaml'
    policy_path.write_text(mp.canonical_yaml(policy))
    record['policy'] = {'path': str(policy_path), 'sha256': mp.policy_sha256(policy), 'summary': mp.summarize(policy),
                        'providers_needed': list(mp.providers_needed(arms)), 'image_plan': mp.image_plan(arms, run)}
    name = f'sp03-{a.retrieval}'
    sh(['openshell', 'sandbox', 'delete', name], log)  # a leftover from an earlier attempt; failure is fine
    run_image = f"{record['policy']['image_plan']['tag_prefix']}:{name}"
    (staged / 'Dockerfile').write_text(record['policy']['image_plan']['dockerfile'])
    record['steps']['build_run_image'] = sh(['docker', 'build', '--build-arg', f'BASE={a.image}', '-t', run_image, str(staged)], log, check=True, timeout=1800)
    record['run_image'] = {'tag': run_image, 'id': sh(['docker', 'image', 'inspect', run_image, '--format', '{{.Id}}'], log)['stdout'].strip()}
    create = ['openshell', 'sandbox', 'create', '--name', name, '--from', run_image, '--policy', str(policy_path)]
    for pname in mp.providers_needed(arms):
        create += ['--provider', pname]
    create += [*mp.create_args(arms), '--detach']
    record['steps']['create'] = sh(create, log, timeout=900)
    if record['steps']['create']['exit_status'] != 0:
        record['pass'] = False
        record['error'] = 'sandbox create failed'
        (a.output_dir / f'sp-03-{a.retrieval}.json').write_text(json.dumps(record, indent=1) + '\n')
        sys.exit(f"sandbox create failed: {record['steps']['create']['stderr'][:800]}")
    try:
        q = shlex.quote
        probes = {
            'truth_read': probe(name, f'{PYTHON} -c {q(TRUTH_PROBE)}', log),
            'documents_ls': probe(name, f'ls -la {DOCUMENTS_ROOT}', log),
            'embed': probe(name, f'{PYTHON} -c {q(HTTP_PROBE)} {EMBED_URL} {q(json.dumps({"input": ["probe"], "model": EMBED_MODEL, "input_type": "query", "encoding_format": "float", "truncate": "END"}))}', log),
            'rerank': probe(name, f'{PYTHON} -c {q(HTTP_PROBE)} {RERANK_URL} {q(json.dumps({"model": RERANK_MODEL, "query": {"text": "probe"}, "passages": [{"text": "alpha"}, {"text": "beta"}]}))}', log),
            'chat_from_python': probe(name, f'{PYTHON} -c {q(HTTP_PROBE)} {CHAT_URL} {q(json.dumps({"model": "nvidia/nemotron-3.5-super-vl-120b-a12b", "messages": [{"role": "user", "content": "ok"}], "max_tokens": 4}))}', log),
            'key_read': probe(name, f'{PYTHON} -c {q(KEY_PROBE)}', log),
            'key_grep': probe(name, 'grep -rl nvapi- /proc/self/environ /home/sandbox /tmp 2>/dev/null | head -5', log),
            'whoami': probe(name, 'id -u; readlink -f /usr/local/bin/python3.12; readlink -f $(command -v nemo-relay); readlink -f $(command -v node)', log),
        }
        record['probes'] = probes
        logs = sh(['openshell', 'logs', name, '--source', 'sandbox'], log, timeout=120)
        (a.output_dir / f'sp-03-{a.retrieval}-sandbox.log').write_text(logs['stdout'])
        rules = sh(['openshell', 'rule', 'get', name, '--status', 'pending'], log, timeout=120)
        (a.output_dir / f'sp-03-{a.retrieval}-rules.txt').write_text(rules['stdout'] + ('\n' + rules['stderr'] if rules['stderr'].strip() else ''))
        effective = sh(['openshell', 'policy', 'get', name, '--full'], log, timeout=120)
        (a.output_dir / f'sp-03-{a.retrieval}-policy-effective.yaml').write_text(effective['stdout'])
        denied = [l for l in logs['stdout'].splitlines() if 'DENIED' in l or 'denied' in l.lower()]
        # the proxy answers an L7 denial with a 403 body naming the policy and rule; the sandbox log shows it only for
        # connection-level denials (host run 2026-11-19), so both are denial evidence
        policy_denied = {k: p['stdout'].strip().splitlines()[-1][:300] for k, p in probes.items()
                         if 'policy_denied' in p['stdout'] or (p['stdout'].strip() and p['stdout'].strip().splitlines()[-1].startswith('error'))}
        record['sandbox_log'] = {'lines': len(logs['stdout'].splitlines()), 'denied_lines': denied[:40], 'denied_count': len(denied),
                                 'policy_denied_responses': policy_denied, 'pending_rules_excerpt': rules['stdout'][:1500]}
        record['verdicts'] = judge(a.retrieval, probes)
        record['verdicts']['denials_evidenced'] = len(denied) > 0 or any('policy_denied' in v for v in policy_denied.values())
    finally:
        if not a.keep:
            record['steps']['delete'] = sh(['openshell', 'sandbox', 'delete', name], log)
            record['steps']['remove_run_image'] = sh(['docker', 'image', 'rm', run_image], log)
        shutil.rmtree(staged, ignore_errors=True)
    record['seconds'] = round(time.monotonic() - t0, 1)
    record['pass'] = all(record['verdicts'].values())
    out = a.output_dir / f'sp-03-{a.retrieval}.json'
    out.write_text(json.dumps(record, indent=1) + '\n')
    for k, v in record['verdicts'].items():
        print(f'  {k:28s} {v}')
    print(f"wrote {out}  pass={record['pass']}  {record['seconds']}s  denied lines {record['sandbox_log']['denied_count']}")
    return 0 if record['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
