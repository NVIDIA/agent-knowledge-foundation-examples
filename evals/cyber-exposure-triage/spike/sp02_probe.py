#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SP-02: run the fixed probe task through Pi under NeMo Relay, outside the sandbox, one model arm at a time.

  set -a; . examples/cyber-exposure-triage/.env; set +a          # keys enter through the environment, never arguments
  python3.12 evals/cyber-exposure-triage/spike/sp02_probe.py --arm nemotron --runs runs \\
      --output-dir evals/cyber-exposure-triage/evidence/spike [--redirect match|force] [--thinking off]

Scenario S-SP-1: Pi reads a file, runs a Python command and writes answers/probe.json, with each model; S-SP-3: Relay's
ATOF file parses, agent/llm/tool scopes pair by uuid, and the tool-scope count equals the tool calls in Pi's trace.
What this script does, per arm:
  1. copies sandbox/probe/ (PROBE.md, data/facts.json) into RUNS/sp02-<arm>/ with an empty answers/;
  2. writes RUNS/sp02-<arm>/relay/config.toml (the arm's sandbox/relay/config-<arm>.toml) and plugins.toml (the sandbox
     plugins.toml with the ATOF sink pointed at RUNS/sp02-<arm>/relay/logs, since /home/sandbox does not exist here);
  3. runs `nemo-relay --config .../relay/config.toml pi -- --mode json --no-session --provider P --model M -p "<instruction>"`
     from the probe directory with NEMO_RELAY_PI_REDIRECT=<redirect>, streaming Pi's JSONL to <output-dir>/sp-02-<arm>-pi.jsonl;
  4. copies the ATOF file to <output-dir>/sp-02-<arm>-atof.jsonl and grades: probe.json against the expected values
     (computed here from data/facts.json), tool calls from the Pi trace, scope pairing and counts from ATOF, whether any
     ATOF record carries token fields, the usage Pi reported, and the final assistant text (an excerpt on failure);
  5. writes <output-dir>/sp-02-<arm>.json. Exit status 1 when the probe answer is wrong or a trace is missing.
Pi's provider and model come from sandbox/pi/models.json, which must be installed as $PI_CODING_AGENT_DIR/models.json
(default ~/.pi/agent/models.json) with the Relay extension (`nemo-relay install pi`) in the same agent directory.
Reads the environment only to check that the arm's key variable is set; prints no values. Standard library only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
SANDBOX = KIT / 'sandbox'
PROBE_SRC = SANDBOX / 'probe'
INSTRUCTION = 'Read PROBE.md in this directory and do exactly what it says. Work only in this directory.'
ARMS = {
    'nemotron': {'provider': 'nvidia', 'model': 'nvidia/nemotron-3.5-super-vl-120b-a12b', 'key_env': 'NVIDIA_API_KEY',
                 'relay_config': 'config-nemotron.toml', 'chat_host': 'integrate.api.nvidia.com'},
    'frontier': {'provider': 'inference-hub', 'model': 'azure/anthropic/claude-opus-5-5', 'key_env': 'FRONTIER_MODEL_API_KEY',
                 'relay_config': 'config-frontier.toml', 'chat_host': 'inference-hub.example.com'},
}


def expected_answer(probe_dir: Path):
    facts = probe_dir / 'data' / 'facts.json'
    data = json.loads(facts.read_text())
    return {'t0_assets': sum(1 for a in data['assets'] if a.get('tier') == 'T0'),
            'facts_sha256': hashlib.sha256(facts.read_bytes()).hexdigest()}


def grade_answer(probe_dir: Path):
    """Compare answers/probe.json with the expected values; python_version only has to look like a version."""
    path = probe_dir / 'answers' / 'probe.json'
    if not path.exists():
        return {'written': False, 'correct': False, 'reason': 'answers/probe.json not written'}
    try:
        got = json.loads(path.read_text())
    except ValueError as exc:
        return {'written': True, 'correct': False, 'reason': f'not JSON: {exc}', 'raw': path.read_text()[:500]}
    exp = expected_answer(probe_dir)
    checks = {'t0_assets': got.get('t0_assets') == exp['t0_assets'],
              'facts_sha256': str(got.get('facts_sha256', '')).lower() == exp['facts_sha256'],
              'python_version': isinstance(got.get('python_version'), str) and got['python_version'].count('.') >= 1
              and got['python_version'].split('.')[0].isdigit()}
    return {'written': True, 'correct': all(checks.values()), 'checks': checks, 'got': got, 'expected': exp}


def read_pi_trace(path: Path):
    """Tool calls, usage and final assistant text from a Pi --mode json trace (the runner's conventions)."""
    tools, usage, final_text, errors, malformed = [], {'input': 0, 'output': 0, 'cost_usd': 0.0}, [], [], 0
    lines = path.read_text().splitlines() if path.exists() else []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except ValueError:
            malformed += 1
            continue
        kind = ev.get('type')
        if kind == 'tool_execution_start':
            tools.append({'tool': ev.get('toolName'), 'id': ev.get('toolCallId'), 'args_excerpt': json.dumps(ev.get('args'))[:200]})
        elif kind == 'tool_execution_end':
            for t in tools:
                if t.get('id') == ev.get('toolCallId'):
                    t['is_error'] = bool(ev.get('isError'))
                    t['duration_ms'] = ev.get('durationMs')
            if ev.get('isError'):
                errors.append({'tool': ev.get('toolName'), 'result_excerpt': json.dumps(ev.get('result'))[:300]})
        elif kind == 'message_end':
            msg = ev.get('message') or {}
            if msg.get('role') == 'assistant':
                u = msg.get('usage') or {}
                usage['input'] += int(u.get('input') or 0)
                usage['output'] += int(u.get('output') or 0)
                usage['cost_usd'] += float((u.get('cost') or {}).get('total') or 0)
                text = ' '.join(c.get('text', '') for c in (msg.get('content') or []) if isinstance(c, dict) and c.get('type') == 'text')
                if text.strip():
                    final_text = [text.strip()]
    return {'events': len(lines), 'malformed_lines': malformed, 'tool_calls': tools, 'tool_call_count': len(tools),
            'tool_errors': errors, 'usage': usage, 'tokens_in_pi_trace': usage['input'] > 0 or usage['output'] > 0,
            'final_text_excerpt': (final_text[0] if final_text else '')[:500]}


def read_atof(path: Path):
    """Scope pairing and counts per category from an ATOF 0.1 JSONL file; whether any record carries token fields."""
    if not path.exists():
        return {'present': False}
    records, malformed = [], 0
    for raw in path.read_text().splitlines():
        if not raw.strip():
            continue
        try:
            records.append(json.loads(raw))
        except ValueError:
            malformed += 1
    starts, ends = {}, {}
    for r in records:
        if r.get('kind') != 'scope':
            continue
        (starts if r.get('scope_category') == 'start' else ends)[r.get('uuid')] = r
    paired = [u for u in starts if u in ends]
    by_category = Counter(starts[u].get('category') for u in paired)
    models = sorted({(r.get('category_profile') or {}).get('model_name') for r in list(starts.values()) + list(ends.values())
                     if r.get('category') == 'llm' and (r.get('category_profile') or {}).get('model_name')})
    token_keys = ('input_tokens', 'output_tokens', 'prompt_tokens', 'completion_tokens', 'total_tokens', 'usage', 'tokens')

    def has_tokens(obj, depth=0):
        if depth > 4 or not isinstance(obj, (dict, list)):
            return False
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        return any((isinstance(k, str) and k in token_keys) or has_tokens(v, depth + 1) for k, v in items)
    tool_names = sorted({starts[u].get('name') for u in paired if starts[u].get('category') == 'tool' and starts[u].get('name')})
    return {'present': True, 'records': len(records), 'malformed_lines': malformed, 'marks': sum(1 for r in records if r.get('kind') == 'mark'),
            'scopes_started': len(starts), 'scopes_ended': len(ends), 'scopes_paired': len(paired),
            'unpaired_starts': sorted(set(starts) - set(ends))[:10], 'unpaired_ends': sorted(set(ends) - set(starts))[:10],
            'paired_by_category': dict(by_category), 'llm_model_names': models, 'tool_scope_names': tool_names,
            'tokens_in_atof': any(has_tokens(r.get('data')) for r in records),
            'atof_versions': sorted({str(r.get('atof_version')) for r in records})}


def prepare_probe(runs: Path, arm: str, redirect: str):
    probe = runs / f'sp02-{arm}'
    if probe.exists():
        shutil.rmtree(probe)
    shutil.copytree(PROBE_SRC, probe)
    (probe / 'answers').mkdir()
    relay = probe / 'relay'
    relay.mkdir()
    logs = relay / 'logs'
    logs.mkdir()
    shutil.copy(SANDBOX / 'relay' / ARMS[arm]['relay_config'], relay / 'config.toml')
    plugins = (SANDBOX / 'relay' / 'plugins.toml').read_text()
    assert 'output_directory = "/home/sandbox/relay/logs"' in plugins
    (relay / 'plugins.toml').write_text(plugins.replace('output_directory = "/home/sandbox/relay/logs"', f'output_directory = "{logs}"'))
    return probe, relay, logs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', choices=list(ARMS), required=True)
    ap.add_argument('--runs', type=Path, default=Path('runs'))
    ap.add_argument('--output-dir', type=Path, default=KIT / 'evidence' / 'spike')
    ap.add_argument('--redirect', choices=['match', 'force'], default='match', help='NEMO_RELAY_PI_REDIRECT for this run')
    ap.add_argument('--thinking', default=None, help="Pi --thinking level (default: Pi's own)")
    ap.add_argument('--timeout', type=int, default=900, help='seconds before the Pi process is killed')
    a = ap.parse_args()
    arm = ARMS[a.arm]
    missing = [b for b in ('nemo-relay', 'pi') if shutil.which(b) is None]
    if missing:
        sys.exit(f'{", ".join(missing)} not on PATH (SP-01 installs them)')
    if not os.environ.get(arm['key_env']):
        sys.exit(f"{arm['key_env']} is not set in the environment: set -a; . examples/cyber-exposure-triage/.env; set +a")
    agent_dir = Path(os.environ.get('PI_CODING_AGENT_DIR') or Path.home() / '.pi' / 'agent')
    models_json = agent_dir / 'models.json'
    if not models_json.exists():
        sys.exit(f'{models_json} missing: copy evals/cyber-exposure-triage/sandbox/pi/models.json there')

    probe, relay, logs = prepare_probe(a.runs.resolve(), a.arm, a.redirect)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    pi_trace = a.output_dir / f'sp-02-{a.arm}-pi.jsonl'
    atof_copy = a.output_dir / f'sp-02-{a.arm}-atof.jsonl'
    pi_args = ['--mode', 'json', '--no-session', '--provider', arm['provider'], '--model', arm['model']]
    if a.thinking:
        pi_args += ['--thinking', a.thinking]
    cmd = ['nemo-relay', '--config', str(relay / 'config.toml'), 'pi', '--', *pi_args, '-p', INSTRUCTION]
    env = {**os.environ, 'NEMO_RELAY_PI_REDIRECT': a.redirect, 'NEMO_RELAY_PI_FAIL': 'closed'}
    print('$ ' + ' '.join(shlex.quote(c) for c in cmd), flush=True)
    started = time.monotonic()
    started_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    timed_out = False
    with open(pi_trace, 'w') as trace:
        proc = subprocess.Popen(cmd, cwd=str(probe), env=env, stdin=subprocess.DEVNULL, stdout=trace, stderr=subprocess.PIPE, text=True)
        try:
            _, stderr = proc.communicate(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr = proc.communicate()
            timed_out = True
    seconds = round(time.monotonic() - started, 1)
    atof_src = logs / 'events.jsonl'
    if atof_src.exists():
        shutil.copy(atof_src, atof_copy)
    answer = grade_answer(probe)
    pi = read_pi_trace(pi_trace)
    atof = read_atof(atof_copy)
    tool_scopes = (atof.get('paired_by_category') or {}).get('tool', 0)
    record = {
        'tool': 'sp02_probe.py', 'task': 'SP-02', 'scenarios': ['S-SP-1', 'S-SP-3'], 'arm': a.arm, 'started_utc': started_utc,
        'seconds': seconds, 'host': {'platform': platform.platform(), 'node': platform.node()},
        'harness': {'pi': version_of('pi'), 'nemo_relay': version_of('nemo-relay'), 'provider': arm['provider'], 'model': arm['model'],
                    'chat_host': arm['chat_host'], 'key_env': arm['key_env'], 'key_set': True, 'models_json': str(models_json),
                    'relay_config': arm['relay_config'], 'redirect_mode': a.redirect, 'thinking': a.thinking, 'command': cmd},
        'exit_status': proc.returncode, 'timed_out': timed_out, 'stderr_tail': (stderr or '')[-2000:],
        'answer': answer, 'pi_trace': pi, 'atof': atof,
        'checks': {
            'probe_answer_correct': answer['correct'],
            'tool_calls_in_pi_trace': pi['tool_call_count'] >= 3,
            'atof_present': atof.get('present', False),
            'atof_scopes_paired': atof.get('present', False) and atof.get('scopes_started') == atof.get('scopes_paired') == atof.get('scopes_ended'),
            'atof_has_agent_llm_tool': all(k in (atof.get('paired_by_category') or {}) for k in ('agent', 'llm', 'tool')),
            'tool_scopes_equal_pi_tool_calls': atof.get('present', False) and tool_scopes == pi['tool_call_count'],
            'llm_scopes_present_under_redirect': ((atof.get('paired_by_category') or {}).get('llm', 0) > 0),
            'tokens_in_atof': atof.get('tokens_in_atof', False), 'tokens_in_pi_trace': pi['tokens_in_pi_trace'],
        },
        'files': {'pi_trace': str(pi_trace), 'atof': str(atof_copy) if atof_copy.exists() else None, 'probe_dir': str(probe)},
    }
    record['pass'] = all(record['checks'][k] for k in ('probe_answer_correct', 'tool_calls_in_pi_trace', 'atof_present',
                                                         'atof_scopes_paired', 'atof_has_agent_llm_tool', 'tool_scopes_equal_pi_tool_calls'))
    if not record['checks']['llm_scopes_present_under_redirect'] and a.redirect == 'match':
        record['note'] = 'no llm scope in ATOF under redirect=match: Pi did not route this provider through the gateway; rerun with --redirect force'
    out = a.output_dir / f'sp-02-{a.arm}.json'
    out.write_text(json.dumps(record, indent=1) + '\n')
    for k, v in record['checks'].items():
        print(f'  {k:36s} {v}')
    print(f"wrote {out}  pass={record['pass']}  exit={proc.returncode}  {seconds}s")
    return 0 if record['pass'] else 1


def version_of(binary):
    try:
        return subprocess.run([binary, '--version'], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None


if __name__ == '__main__':
    sys.exit(main())
