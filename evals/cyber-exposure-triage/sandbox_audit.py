#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Off means absent: did a run use a component its arm switched off, and was it sandboxed?

  python3.12 evals/cyber-exposure-triage/sandbox_audit.py RUN_DIR [--demo] [--sandbox-log FILE] [--meta FILE] [--rules FILE]

Reads RUN_DIR/answers/run.json (arms, C-04), RUN_DIR-meta.json (arms and the sandbox field, written by run_agent.py),
RUN_DIR-sandbox.log (OpenShell denial lines copied beside the run, C-07), RUN_DIR-sandbox-rules.json if present (JSON
lines from `openshell rule get NAME --status pending`) and RUN_DIR/receipts/*.json (C-05: the `tool` field, `backend`
for GPU receipts, and endpoint URLs). Prints one JSON object:

  {"arms": {...}, "denials": [{"source", "line", "target", "component", "status": "probe_denied"}, ...],
   "switched_off_but_used": ["retrieval", ...], "evidence": [...], "void": bool,
   "sandbox": "openshell" | "none (demo, not eval)" | null}

A component is switched off but used when the arm says it is off yet a receipt shows it ran (retrieval none or bm25 with
a nemotron_embed_rerank receipt; ontology schema with an auto_ontology receipt; gpu cpu with a receipt whose backend
starts with cudf), or a sandbox log line shows a call to its endpoint that was answered (allowed). A denied attempt alone
is a probe: it is listed under denials as probe_denied and does not void the run. The run is void when
switched_off_but_used is non-empty, or when the sandbox field says none and the audit runs in eval mode (grade.py passes
--demo for laptop demos). The denial line format is unverified until the runtime spike, so parsing is generous: any
line containing "denied" or "DENY" with a host or path token counts. Standard library only.
"""
import argparse
import json
import re
import sys
from pathlib import Path

OFF = {'retrieval': ('none', 'bm25'), 'ontology': ('schema',), 'gpu': ('cpu',)}
TOKEN_RE = re.compile(r'(?:host|hostname|domain|url|path|file|target|dst|destination)=("?)([^\s"]+)\1', re.I)
URL_RE = re.compile(r'https?://[^\s"\']+')
HOST_RE = re.compile(r'\b[a-z0-9-]+(?:\.[a-z0-9-]+)+(?::\d+)?(?:/[^\s"\']*)?', re.I)
PATH_RE = re.compile(r'(?<![\w/])/[\w.][\w./-]*')


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def component_of(target, models=None):
    """Which arm an endpoint host or path belongs to, or None. models: RUN_DIR/models.json entries, when present."""
    s = str(target or '').lower()
    if not s:
        return None
    for kind, entry in (models or {}).items():
        url = entry.get('url') if isinstance(entry, dict) else None
        if not url:
            continue
        host = re.sub(r'^https?://', '', url).split('/')[0].lower()
        path = '/' + '/'.join(re.sub(r'^https?://', '', url).split('/')[1:])
        if host in s and (path.rstrip('/') in s or path == '/'):
            k = kind.lower()
            if k in ('embed', 'rerank') or 'embed' in k or 'rerank' in k:
                return 'retrieval'
            if 'ontology' in k:
                return 'ontology'
            return 'model'
    if 'truth' in s:
        return 'truth'
    if any(w in s for w in ('embed', 'rerank', 'ranking', '/v1/retrieval')):
        return 'retrieval'
    if 'ontology' in s:
        return 'ontology'
    if '/dev/nvidia' in s:
        return 'gpu'
    if any(w in s for w in ('chat/completions', '/v1/messages', '/v1/responses', 'anthropic.com', 'openai.com')):
        return 'model'
    if any(w in s for w in ('api_key', 'nvidia_api_key', '/.env', 'credentials')):
        return 'credentials'
    return None


def targets_in(line):
    """Host and path tokens of a log line, keyed tokens first."""
    found = [m.group(2) for m in TOKEN_RE.finditer(line)]
    if not found:
        found = URL_RE.findall(line) or HOST_RE.findall(line) + PATH_RE.findall(line)
    return [t.rstrip('.,;') for t in found if t]


def parse_log(path, models=None):
    """(denials, answered): denial entries and allowed-call entries with their components."""
    denials, answered = [], []
    try:
        lines = Path(path).read_text(errors='replace').splitlines()
    except OSError:
        return denials, answered
    for n, line in enumerate(lines, 1):
        text = line.strip()
        if not text or text.startswith('#'):
            continue
        heartbeat = re.search(r'denied_action_count=(\d+)', text)
        if heartbeat:
            # the supervisor's activity summary, whose timestamp looks like a target (FA-01's first run: 45 lines of
            # denied_action_count=0 read as denials); its own count is the only denial information on the line
            if int(heartbeat.group(1)) > 0:
                denials.append({'source': 'log', 'line': n, 'target': None, 'component': None, 'status': 'supervisor_count',
                                'count': int(heartbeat.group(1))})
            continue
        targets = targets_in(text)
        if not targets:
            continue
        components = [component_of(t, models) for t in targets]
        component = next((c for c in components if c), None)
        entry = {'source': 'log', 'line': n, 'target': ' '.join(targets), 'component': component}
        lower = text.lower()
        if 'denied' in lower or 'DENY' in text or 'deny' in lower.split():
            denials.append({**entry, 'status': 'probe_denied'})
        elif re.search(r'\b(allow|allowed|answered|permit|permitted)\b|\b(200|201|204)\b', lower):
            answered.append({**entry, 'status': 'answered'})
    return denials, answered


def parse_rules(path, models=None):
    """Pending OpenShell rules (JSON lines, a JSON array, or {"rules": [...]}) as denial entries."""
    text = Path(path).read_text(errors='replace')
    items = []
    try:
        doc = json.loads(text)
        items = doc if isinstance(doc, list) else doc.get('rules') or doc.get('items') or [doc]
    except ValueError:
        for line in text.splitlines():
            try:
                items.append(json.loads(line))
            except ValueError:
                continue
    denials = []
    for n, item in enumerate(items, 1):
        if not isinstance(item, dict):
            continue
        parts = [str(item[k]) for k in ('host', 'hostname', 'domain', 'url', 'path', 'target', 'destination', 'file')
                 if item.get(k)]
        if not parts:
            parts = targets_in(json.dumps(item))
        target = ' '.join(parts)
        denials.append({'source': 'rules', 'line': n, 'target': target, 'component': component_of(target, models),
                        'status': 'probe_denied', 'binary': item.get('binary') or item.get('process'),
                        'rule_status': item.get('status', 'pending')})
    return denials


def receipt_components(receipt, models=None):
    """Components a receipt proves ran: by its tool name, its backend, and its endpoint URLs."""
    if not isinstance(receipt, dict):
        return set()
    found = set()
    tool = str(receipt.get('tool') or '').lower()
    if tool == 'nemotron_embed_rerank' or 'embed' in tool or 'rerank' in tool:
        found.add('retrieval')
    if 'ontology' in tool:
        found.add('ontology')
    if str(receipt.get('backend') or '').lower().startswith('cudf'):
        found.add('gpu')
    for key, value in receipt.items():
        if isinstance(value, str) and any(w in key.lower() for w in ('url', 'endpoint', 'api_url')):
            c = component_of(value, models)
            if c in OFF:
                found.add(c)
    return found


FAILURE_WORDS = ('fail', 'unavailable', 'not-available', 'not_available', 'blocked', 'timeout', 'timed_out', 'error', 'refused', 'unreachable')


def receipt_records_failure(receipt, path=None):
    """True when a receipt documents that the runtime did not deliver: a status or error field saying so, or a file name
    such as retrieval-failed.json or ontology-not-available.json. An honest agent writes exactly such a receipt when a
    listed runtime is unavailable (RUNBOOK: blocked, not substituted), so it is not evidence that the component ran
    (FA-01 first run: receipts/ontology-not-available.json under ontology=schema voided the run)."""
    if not isinstance(receipt, dict):
        return False
    status = str(receipt.get('status') or receipt.get('outcome') or receipt.get('result') or '').lower()
    if any(w in status for w in FAILURE_WORDS):
        return True
    if receipt.get('error') or receipt.get('errors') or receipt.get('failed') is True or receipt.get('available') is False:
        return True
    name = Path(path).name.lower() if path else ''
    return any(w in name for w in FAILURE_WORDS)


def off_components(arms):
    return {name for name, values in OFF.items() if str((arms or {}).get(name, '')).lower() in values}


def audit(run_dir, demo=False, sandbox_log=None, meta_path=None, rules_path=None):
    run_dir = Path(run_dir)
    beside = run_dir.parent / run_dir.name
    run_json = _load(run_dir / 'answers/run.json') or {}
    meta = _load(meta_path or f'{beside}-meta.json')
    models = _load(run_dir / 'models.json')
    models = {k: v for k, v in models.items() if isinstance(v, dict)} if isinstance(models, dict) else None
    notes = []
    reported = run_json.get('arms') if isinstance(run_json.get('arms'), dict) else None
    meta_arms = (meta or {}).get('arms') if isinstance((meta or {}).get('arms'), dict) else None
    # The configured arms (RUN-meta.json, written by the runner from --arms) decide what is switched off: C-07 enforces
    # them. The agent's answers/run.json is its report of what produced evidence (PROMPT.md: retrieval "none" when it
    # searched by hand), so a runtime that was on, was attempted and failed is reported off by an honest agent. That is a
    # blocked runtime, recorded here as a note, never "switched off but used" (FA-01's second run, 2026-11-19).
    if meta_arms is not None:
        arms, src = meta_arms, 'meta'
        if reported is not None and reported != meta_arms:
            notes.append(f'reported arms differ from configured: run.json {reported} vs RUN-meta.json {meta_arms}')
            for component, value in meta_arms.items():
                if component in OFF and value not in OFF[component] and reported.get(component) in OFF[component]:
                    notes.append(f'{component}: configured {value}, reported {reported.get(component)} (a runtime that was on and did not '
                                 f'deliver, see backends and receipts; not a switched-off component)')
    elif reported is not None:
        arms, src = reported, 'run.json'
    else:
        arms, src = {}, 'missing'
        notes.append('no arms in answers/run.json or RUN-meta.json')
    if meta is None:
        sandbox = None
        notes.append('RUN-meta.json missing: sandbox unknown')
    else:
        raw = str(meta.get('sandbox') or '').strip().lower()
        sandbox = None if not raw else 'none (demo, not eval)' if raw.startswith('none') else 'openshell' if 'openshell' in raw else raw
    off = off_components(arms)
    denials, answered = parse_log(sandbox_log or f'{beside}-sandbox.log', models)
    rules = Path(rules_path) if rules_path else Path(f'{beside}-sandbox-rules.json')
    if rules.exists():
        denials += parse_rules(rules, models)
    evidence = []
    for entry in answered:
        if entry['component'] in off:
            evidence.append({'component': entry['component'], 'kind': 'endpoint_answered', 'line': entry['line'], 'target': entry['target']})
    receipts_dir = run_dir / 'receipts'
    for path in sorted(receipts_dir.rglob('*.json')) if receipts_dir.is_dir() else []:
        receipt = _load(path)
        if receipt_records_failure(receipt, path):
            named = sorted(receipt_components(receipt, models) & off)
            if named:
                notes.append(f'{path.relative_to(run_dir).as_posix()} records that {", ".join(named)} did not deliver; not counted as use')
            continue
        for c in sorted(receipt_components(receipt, models) & off):
            evidence.append({'component': c, 'kind': 'receipt', 'file': path.relative_to(run_dir).as_posix(),
                             'tool': (receipt or {}).get('tool'), 'backend': (receipt or {}).get('backend')})
    used = sorted({e['component'] for e in evidence})
    void = bool(used) or (not demo and sandbox is not None and sandbox.startswith('none'))
    return {'run': run_dir.name, 'arms': arms, 'arms_source': src, 'reported_arms': reported, 'off': sorted(off), 'denials': denials,
            'switched_off_but_used': used, 'evidence': evidence, 'void': void, 'sandbox': sandbox, 'demo': bool(demo),
            'notes': notes}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--demo', action='store_true', help='laptop demo: a sandbox of none does not void the run')
    ap.add_argument('--sandbox-log', type=Path, help='default RUN_DIR-sandbox.log')
    ap.add_argument('--meta', type=Path, help='default RUN_DIR-meta.json')
    ap.add_argument('--rules', type=Path, help='default RUN_DIR-sandbox-rules.json when present')
    args = ap.parse_args()
    result = audit(args.run_dir, args.demo, args.sandbox_log, args.meta, args.rules)
    print(json.dumps(result, indent=1))
    return 0 if not result['void'] else 2


if __name__ == '__main__':
    sys.exit(main())
