#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ask an Auto Ontology deployment the grounded questions in ontology/semantic-model.json and record a receipt.

  python3 utilities/ontology_qa.py --question-id cluster-paid --output receipts/ontology-cluster-paid.json
  python3 utilities/ontology_qa.py --question-id cluster-paid --dry-run        # print the requests, no network

For each question it checks the semantic layer is compiled (GET /api/semantic-compilation/status), asks how well the layer
covers the question (POST /api/question-entity-coverage), then asks it (POST /api/chat/completions, a Server-Sent Events
stream) against the `provider_billing` database and stores every event, so the generated SQL, rows and answer can be
validated against the gold SQL and expected rows from the model file (see the nvidia-ontology-query skill). The receipt does
not grade the answer: compare the returned SQL and rows with `gold_sql` and `expected_rows`, and for the not_answerable
question check the answer declines. Standard library only.

Needs a running Auto Ontology that ingested the database from utilities/build_database.py (nvidia-ontology-setup).
  AUTO_ONTOLOGY_API_URL    web origin, default http://localhost:3000
  AUTO_ONTOLOGY_API_TOKEN  an API token (x-api-key); never commit it
  AUTO_ONTOLOGY_TIMEOUT_SECONDS  per-request timeout for the chat stream, default 900 (a reasoning model can take minutes)
`--grade RECEIPT` compares the executed rows with the expected rows (offline). A failed or unreachable call is reported and nothing is faked: answer the ontology question as blocked. This script has not
been run against a live deployment that holds the provider_billing database; the request shapes follow the deployment's
OpenAPI file (docs/openapi/auto-ontology-api.json) and the SSE parsing keeps raw events for that reason.
"""
import argparse
import ast
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

MODEL = json.loads((Path(__file__).resolve().parent.parent / 'ontology' / 'semantic-model.json').read_text())
TARGET_DB = MODEL['source']['database']


def request(base, token, method, path, body=None, timeout=None):
    timeout = timeout or int(os.environ.get('AUTO_ONTOLOGY_TIMEOUT_SECONDS', '900'))
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base.rstrip('/') + path, data=data, method=method,
                                 headers={'x-api-key': token, 'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'})
    return urllib.request.urlopen(req, timeout=timeout)


def read_events(response):
    events = []
    for raw in response:
        line = raw.decode('utf-8', 'replace').strip()
        if not line.startswith('data:'):
            continue
        payload = line[5:].strip()
        if payload == '[DONE]':
            break
        try:
            events.append(json.loads(payload))
        except ValueError:
            events.append({'unparsed': payload})
    return events


def ask(base, token, q):
    status = json.load(request(base, token, 'GET', '/api/semantic-compilation/status', timeout=60))
    if not status.get('calculated') or status.get('running'):
        raise RuntimeError(f'semantic layer not ready: {status}')
    coverage = json.load(request(base, token, 'POST', '/api/question-entity-coverage', {'question': q['question']}))
    with request(base, token, 'POST', '/api/chat/completions', {'question': q['question'], 'target_db': TARGET_DB}) as response:
        events = read_events(response)
    return {'compilation_status': status, 'coverage': coverage, 'events': events}


def grade(receipt):
    """Compare a receipt's executed rows with expected_rows. Returns {'verdict', 'detail'}; the SQL still needs reading (see docs)."""
    result = next((e for e in receipt['events'] if e.get('type') == 'result'), None)
    answer = result.get('answer') if result else None
    if isinstance(answer, str):
        try:
            answer = ast.literal_eval(answer)
        except (ValueError, SyntaxError):
            answer = {'response': answer}
    answer = answer if isinstance(answer, dict) else {}
    if receipt['kind'] == 'not_answerable':
        sql = answer.get('sql_code')
        return {'verdict': 'declined' if not sql else 'answered_unanswerable', 'detail': {'sql_code': sql, 'response': str(answer.get('response'))[:300]}}
    raw = answer.get('sql_response_from_db') or []
    try:
        rows = [list(r.values()) for r in json.loads(raw[0])] if raw else []
    except (ValueError, AttributeError, TypeError):
        return {'verdict': 'unparsed', 'detail': {'sql_response_from_db': raw}}
    want = receipt['expected_rows']

    def same(a, b):
        return len(a) == len(b) and all(abs(x - y) < 0.005 if isinstance(x, (int, float)) and isinstance(y, (int, float)) else x == y
                                        for x, y in zip(a, b))
    ok = len(rows) == len(want) and all(same(r, w) for r, w in zip(rows, want))
    return {'verdict': 'match' if ok else 'mismatch', 'detail': {'rows': rows, 'expected_rows': want, 'sql_code': answer.get('sql_code')}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grade', type=Path, help='grade an existing receipt (rows against expected_rows) and exit; no network')
    ap.add_argument('--question-id', choices=[q['id'] for q in MODEL['questions']])
    ap.add_argument('--question', help='any question, asked without gold SQL or expected rows (for agent runs and arms)')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--dry-run', action='store_true', help='print the requests and exit; no network')
    args = ap.parse_args()
    if args.grade:
        print(json.dumps(grade(json.loads(args.grade.read_text())), indent=2))
        return 0
    if bool(args.question_id) == bool(args.question):
        ap.error('give exactly one of --question-id or --question (unless --grade)')
    q = ({'id': 'adhoc', 'question': args.question, 'kind': 'adhoc', 'gold_sql': None, 'expected_rows': None}
         if args.question else next(x for x in MODEL['questions'] if x['id'] == args.question_id))
    if args.dry_run:
        print(json.dumps({'coverage': {'question': q['question']}, 'chat': {'question': q['question'], 'target_db': TARGET_DB}}, indent=2))
        return 0
    if not args.output or args.output.exists():
        ap.error('Use a fresh --output path')
    token = os.environ.get('AUTO_ONTOLOGY_API_TOKEN')
    if not token:
        ap.exit(1, 'Set AUTO_ONTOLOGY_API_TOKEN; no fallback. Report the ontology question as blocked.\n')
    base = os.environ.get('AUTO_ONTOLOGY_API_URL', 'http://localhost:3000')
    try:
        result = ask(base, token, q)
    except (RuntimeError, urllib.error.URLError, OSError, ValueError) as exc:
        ap.exit(1, f'Ontology answer not recorded: {type(exc).__name__}: {exc}; no fallback. Report the ontology question as blocked.\n')
    receipt = {'tool': 'auto_ontology', 'api_url': base, 'target_db': TARGET_DB, 'question_id': q['id'], 'question': q['question'],
               'kind': q['kind'], 'gold_sql': q['gold_sql'], 'expected_rows': q['expected_rows'], 'trap': q.get('trap'),
               'reason': q.get('reason'), **result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
