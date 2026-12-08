#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a supply-chain study spec with Pi: data per seed, two-turn agent runs per arm and repeat, then the verdicts.

  python3.12 evals/supply-chain-analytics-stack/enterprise/run_study.py evals/studies/supply-chain-retrieval.json WORK \
      [--concurrency 3] [--seeds 3 11] [--prepare-only] [--score-only] [--env-file .env] \
      [--provider P --model M --model-key VAR]

The agent is Pi with any provider: --provider and --model default to Pi's own settings.json, and --model-key names the
environment variable that holds the model's key (default: the $NAME that Pi's models.json gives that provider). The key
comes from the environment, since each arm's Pi configuration copies models.json and settings, never auth.json.

WORK holds data/sc-SEED (generate_data.py output, made read-only), one directory per run (sc-SEED-ARM-REP, data cloned
copy-on-write), its traces beside it (sc-SEED-ARM-REP-turn1.jsonl, -turn2.jsonl, .meta.json), the per-arm Pi configuration
(.pi-ARM) and, after scoring, rows.jsonl and verdicts.json. Runs that finished are skipped, so the command resumes.

Off means absent. Each arm gets its own Pi agent directory (PI_CODING_AGENT_DIR) whose shellPath is a wrapper, so the
model's own key stays with Pi and never reaches the tools: an arm with no NVIDIA models runs its tools with every
NVIDIA key removed and outbound network blocked (sandbox-exec on macOS, unshare -n on Linux; without either the arm
refuses to run); the retrieval arm's tools get NVIDIA_API_KEY (and NVIDIA_INFERENCE_* when set) and the network. Runs are interleaved across arms in
a fixed random order so time of day and provider rate limits fall on both arms alike.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / 'examples/supply-chain-analytics-stack'
KIT = ROOT / 'evals/supply-chain-analytics-stack'
sys.path.insert(0, str(EXAMPLE / 'utilities'))
import prepare_run  # noqa: E402  the example's run setup: RUNTIMES.md trimming, data clone, skills, turn 2
PI_DIR = Path(os.environ.get('PI_CODING_AGENT_DIR', Path.home() / '.pi/agent'))  # the user's own Pi configuration
TURN1 = 'Read PROMPT-enterprise.md and RUNTIMES.md in this directory, then complete the task. Work only in this directory.'
TURN2 = 'Read PROMPT-checkpoints.md and complete the task.'
NVIDIA_KEYS = ('NVIDIA_API_KEY', 'NVIDIA_INFERENCE_API_KEY', 'NVIDIA_INFERENCE_ENDPOINT', 'NV_DEV_KEY', 'KUMO_RFM_API_KEY',
               'KUMO_RELATIONAL_NIM_API_KEY', 'GSF_API_TOKEN', 'AUTO_ONTOLOGY_API_TOKEN', 'AUTO_ONTOLOGY_API_URL')
# arm -> (prepare_run.py switches off, tool network, tool variables passed)
ARMS = {'python-only': (('gpu', 'parse', 'retrieval', 'kumo', 'ontology'), False, ()),
        'embed,rerank': (('gpu', 'parse', 'kumo', 'ontology'), True,
                         ('NVIDIA_API_KEY', 'NVIDIA_INFERENCE_API_KEY', 'NVIDIA_INFERENCE_ENDPOINT')),
        'auto_ontology': (('gpu', 'parse', 'retrieval', 'kumo'), True, ('AUTO_ONTOLOGY_API_URL', 'AUTO_ONTOLOGY_API_TOKEN'))}


def runtimes_for(arm):
    return prepare_run.trim_runtimes((EXAMPLE / 'RUNTIMES.md').read_text(), ARMS[arm][0])


def agent_model(provider=None, model=None, key=None):
    """{'provider', 'model', 'key'} for Pi: the arguments, else Pi's settings.json and the provider's $NAME in models.json."""
    settings = json.loads((PI_DIR / 'settings.json').read_text()) if (PI_DIR / 'settings.json').exists() else {}
    provider, model = provider or settings.get('defaultProvider'), model or settings.get('defaultModel')
    if not (provider and model):
        sys.exit(f'no Pi provider and model: pass --provider and --model, or set defaultProvider and defaultModel in {PI_DIR}/settings.json')
    if not key:
        providers = json.loads((PI_DIR / 'models.json').read_text()).get('providers', {}) if (PI_DIR / 'models.json').exists() else {}
        named = str((providers.get(provider) or {}).get('apiKey', ''))
        key = named.strip('${}') if named.startswith('$') else None
    return {'provider': provider, 'model': model, 'key': key}


def tool_shell(work, arm, agent):
    """The arm's tool shell: drops the model's key (and NVIDIA keys when they are off), the network when it is off, and
    (macOS) reading the study's data and truth or the repository's evals/, so no run can see an answer."""
    _, network, passed = ARMS[arm]
    drop = ([agent['key']] if agent['key'] else []) + [k for k in NVIDIA_KEYS if k not in passed]
    unset = ' '.join(f'-u {k}' for k in drop)
    hidden = [str((work / 'data').resolve()), str((ROOT / 'evals').resolve())]
    if shutil.which('sandbox-exec'):
        profile = '(version 1)(allow default)' + ''.join(f'(deny file-read* (subpath "{h}"))' for h in hidden)
        if not network:
            profile += '(deny network-outbound)(allow network-outbound (remote unix-socket))'
        body = f"exec /usr/bin/sandbox-exec -p '{profile}' /usr/bin/env {unset} /bin/bash \"$@\""
    elif not network and shutil.which('unshare'):
        print(f'{arm}: unshare blocks the network but not reads of {hidden}; keep WORK outside the repository', file=sys.stderr)
        body = f'exec unshare -rn /usr/bin/env {unset} /bin/bash "$@"'
    elif network:
        print(f'{arm}: no sandbox-exec, so reads of {hidden} are not blocked', file=sys.stderr)
        body = f'exec /usr/bin/env {unset} /bin/bash "$@"'
    else:
        sys.exit(f'{arm}: no way to block the network for its tools (sandbox-exec or unshare); refusing to run')
    path = work / f'.pi-{arm}' / 'tool-shell'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/bash\n# Tool shell for arm {arm}.\n{body}\n')
    path.chmod(0o755)
    if (PI_DIR / 'models.json').exists():  # the harness's provider definitions (keys are environment names there, not values)
        shutil.copy(PI_DIR / 'models.json', path.parent / 'models.json')
    (path.parent / 'settings.json').write_text(json.dumps({'defaultProvider': agent['provider'], 'defaultModel': agent['model'],
                                                           'shellPath': str(path)}, indent=1) + '\n')
    return path.parent


def generate(spec, work, seed):
    out = work / 'data' / f'sc-{seed}'
    if (out / 'truth' / 'truth.json').exists():
        return out
    cmd = spec['data'].replace('SEED', str(seed)).replace(f'runs/sc-{seed}', str(out)).split()
    cmd[0] = sys.executable
    cmd[1] = str(ROOT / cmd[1])
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    for f in (out / 'data').rglob('*'):  # the source stays as generated (files only, so WORK can still be removed)
        if f.is_file():
            f.chmod(0o444)
    return out


def prepare(work, out, arm, rep):
    run = work / f'{out.name}-{arm.replace(",", "+")}-{rep}'
    if not (run / 'PROMPT-enterprise.md').exists():
        prepare_run.prepare(run, enterprise=out, off=ARMS[arm][0])  # data cloned, prompt, RUNTIMES.md, timed.py, skills
    return run


def pi(run, agent_dir, env, prompt, trace, cont, timeout, agent):
    cmd = ['pi'] + (['--continue'] if cont else []) + ['--provider', agent['provider'], '--model', agent['model'],
                                                       '--tools', 'read,bash,write,edit', '--mode', 'json', prompt]
    with open(trace, 'w') as f:
        try:
            done = subprocess.run(cmd, cwd=run, env={**env, 'PI_CODING_AGENT_DIR': str(agent_dir)}, stdout=f,
                                  stderr=subprocess.DEVNULL, timeout=timeout)
            return done.returncode
        except subprocess.TimeoutExpired:
            return 'timeout'


def execute(job, timeout, agent):
    run, out, arm, agent_dir, env = job
    meta_path = run.with_name(run.name + '.meta.json')
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta.get('turn2_exit') == 0:
        return run.name, 'done before'
    meta.update({'arm': arm, 'seed': out.name, 'provider': agent['provider'], 'model': agent['model'],
                 'pi': subprocess.run(['pi', '--version'], capture_output=True, text=True).stdout.strip(),
                 'tool_network': ARMS[arm][1], 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    t = time.time()
    meta['turn1_exit'] = pi(run, agent_dir, env, TURN1, run.with_name(run.name + '-turn1.jsonl'), False, timeout, agent)
    meta['turn1_s'] = round(time.time() - t, 1)
    if meta['turn1_exit'] != 0:  # a provider or harness failure: reported apart from accuracy, no checkpoint turn
        meta['turn2_exit'], meta['turn2_s'] = 'skipped', 0
        meta_path.write_text(json.dumps(meta, indent=1) + '\n')
        return run.name, f"turn1 {meta['turn1_exit']} ({meta['turn1_s']} s); turn 2 skipped"
    prepare_run.checkpoints(run, out)  # answers frozen, checkpoints.json and its prompt added
    t = time.time()
    meta['turn2_exit'] = pi(run, agent_dir, env, TURN2, run.with_name(run.name + '-turn2.jsonl'), True, timeout, agent)
    meta['turn2_s'] = round(time.time() - t, 1)
    meta['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    meta_path.write_text(json.dumps(meta, indent=1) + '\n')
    return run.name, f"turn1 {meta['turn1_exit']} ({meta['turn1_s']} s), turn2 {meta['turn2_exit']} ({meta['turn2_s']} s)"


def score(spec, work, seeds):
    rows = work / 'rows.jsonl'
    rows.unlink(missing_ok=True)
    for seed in seeds:
        out = work / 'data' / f'sc-{seed}'
        runs = sorted(p for p in work.glob(f'sc-{seed}-*') if p.is_dir())
        if runs:
            table = subprocess.run([sys.executable, str(KIT / 'enterprise/score_run.py'), str(out), *map(str, runs),
                                    '--rows', str(rows), '--json', str(work / f'scores-{seed}.json')],
                                   capture_output=True, text=True, check=True).stdout
            print(table)
    verdicts = subprocess.run([sys.executable, str(ROOT / 'evals/shared/uplift_stats.py'), str(Path(spec['_path'])), str(rows),
                               '--json', str(work / 'verdicts.json')], capture_output=True, text=True, check=True).stdout
    print(verdicts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('spec', type=Path)
    ap.add_argument('work', type=Path)
    ap.add_argument('--concurrency', type=int, default=3)
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--repeats', type=int)
    ap.add_argument('--arms', nargs='+', help="run only these of the spec's arms")
    ap.add_argument('--timeout', type=int, default=5400, help='seconds per turn')
    ap.add_argument('--env-file', type=Path, help='KEY=VALUE lines for the arms that pass NVIDIA variables')
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--score-only', action='store_true')
    ap.add_argument('--provider', help="Pi provider for the agent (default: Pi's settings.json)")
    ap.add_argument('--model', help="model for the agent (default: Pi's settings.json)")
    ap.add_argument('--model-key', help="environment variable with the model's key, kept from the tools (default: from Pi's models.json)")
    a = ap.parse_args()
    spec = {**json.loads(a.spec.read_text()), '_path': str(a.spec.resolve())}
    arms = a.arms or list(spec['arms'])
    unknown = set(arms) - set(ARMS)
    if unknown:
        sys.exit(f'arms not supported by this runner: {sorted(unknown)}')
    seeds, repeats = a.seeds or spec['seeds'], a.repeats or spec['repeats']
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if a.score_only:
        return score(spec, work, seeds)
    extra = {}
    if a.env_file:
        for line in a.env_file.read_text().splitlines():
            if '=' in line and not line.lstrip().startswith('#'):
                k, v = line.split('=', 1)
                extra[k.strip()] = v.strip().strip('"').strip("'")
    agent = agent_model(a.provider, a.model, a.model_key)
    if not agent['key']:
        print(f"no --model-key and none in Pi's models.json for {agent['provider']}: make sure the model key is not "
              'readable by the tools', file=sys.stderr)
    base_env = {k: v for k, v in os.environ.items() if k not in NVIDIA_KEYS}
    with ThreadPoolExecutor(max_workers=min(len(seeds), 3)) as pool:
        outs = dict(zip(seeds, pool.map(lambda s: generate(spec, work, s), seeds)))
    jobs = []
    for arm in arms:
        agent_dir = tool_shell(work, arm, agent)
        env = {**base_env, **{k: extra[k] for k in ARMS[arm][2] if k in extra}}
        if ARMS[arm][2] and not any(k in env for k in ARMS[arm][2]):
            sys.exit(f'{arm}: needs one of {list(ARMS[arm][2])} (use --env-file)')
        for seed in seeds:
            for rep in range(1, repeats + 1):
                jobs.append((prepare(work, outs[seed], arm, rep), outs[seed], arm, agent_dir, env))
    random.Random(20261109).shuffle(jobs)
    jobs.sort(key=lambda j: int(j[0].name.rsplit('-', 1)[1]))  # repeat 1 of every seed and arm first, then 2, then 3
    print(f'{len(jobs)} runs prepared in {work}', flush=True)
    if a.prepare_only:
        return
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        for name, status in pool.map(lambda j: execute(j, a.timeout, agent), jobs):
            print(time.strftime('%H:%M:%S'), name, status, flush=True)
    score(spec, work, seeds)


if __name__ == '__main__':
    main()
