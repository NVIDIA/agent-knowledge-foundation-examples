#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ask an Auto Ontology deployment a question over the estate database and record a receipt; grade a receipt offline.

  python3 utilities/ontology_qa.py --question "..." --output receipts/ontology-<name>.json
  python3 utilities/ontology_qa.py --question-id ontology-overdue-hva --as-of 2026-11-16 --output receipts/ontology-overdue-hva.json
  python3 utilities/ontology_qa.py --question-id ontology-overdue-hva --as-of 2026-11-16 --dry-run     # print the requests, no network
  python3 utilities/ontology_qa.py --grade receipts/ontology-overdue-hva.json --out OUT                  # offline

Asking: checks the semantic layer is compiled (GET /api/semantic-compilation/status), asks how well the layer covers the
question (POST /api/question-entity-coverage), then asks it (POST /api/chat/completions, a Server-Sent Events stream)
against the `estate` database and stores every event. The receipt (contract C-05) carries tool, endpoint (host without
the token), database, question, the generated SQL, the rows, started_utc, seconds, and definitions_loaded, which the
operator states with --definitions-loaded yes|no|unknown after loading ontology/semantic-model.json into the deployment
(default unknown). --question-id takes a question from the semantic model; its text names the as-of date through the
:as_of placeholder, filled from --as-of or from --out OUT/manifest.json.

Grading: --grade RECEIPT --out OUT runs the question's gold SQL from the semantic model over OUT/data/db/estate.sqlite
with the as-of date from OUT/manifest.json and compares the receipt's rows with it (expected rows are per seed, so they
are never stored). Verdict match exits 0, mismatch exits 1; for the not_answerable question, declined exits 0 and
answered_unanswerable exits 1. Still read the generated SQL: matching rows do not prove the definitions were applied.

Environment:
  AUTO_ONTOLOGY_HOST             the deployment's web origin (host:port or http(s)://host:port); no default
  AUTO_ONTOLOGY_API_TOKEN        an API token, sent as x-api-key; never commit or print it
  AUTO_ONTOLOGY_TIMEOUT_SECONDS  per-request timeout for the chat stream, default 900 (a reasoning model can take minutes)
A missing host or token, or a failed call, exits 1 with no fallback: report the ontology question as blocked. The
request shapes follow the provider-billing client (examples/provider-billing-integrity/utilities/ontology_qa.py), which
was run against a live deployment; this client has not been, because no deployment holds the estate database yet.
Standard library only.
"""
import argparse
import ast
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE.parent / 'ontology' / 'semantic-model.json'
MODEL = json.loads(MODEL_PATH.read_text())
TARGET_DB = MODEL['source']['database']
BLOCKED = 'Report the ontology question as blocked.'


def endpoint():
    """The deployment origin from AUTO_ONTOLOGY_HOST, or None. Never carries the token."""
    host = os.environ.get('AUTO_ONTOLOGY_HOST', '').strip()
    if not host:
        return None
    if not host.startswith(('http://', 'https://')):
        host = 'http://' + host
    return host.rstrip('/')


def request(base, token, method, path, body=None, timeout=None):
    timeout = timeout or int(os.environ.get('AUTO_ONTOLOGY_TIMEOUT_SECONDS', '900'))
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={'x-api-key': token, 'Content-Type': 'application/json',
                                          'Accept': 'application/json, text/event-stream'})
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


def ask(base, token, question):
    status = json.load(request(base, token, 'GET', '/api/semantic-compilation/status', timeout=60))
    if not status.get('calculated') or status.get('running'):
        raise RuntimeError(f'semantic layer not ready: {status}')
    coverage = json.load(request(base, token, 'POST', '/api/question-entity-coverage', {'question': question}))
    with request(base, token, 'POST', '/api/chat/completions', {'question': question, 'target_db': TARGET_DB}) as response:
        events = read_events(response)
    return {'compilation_status': status, 'coverage': coverage, 'events': events}


def extract_answer(events):
    """The generated SQL, the executed rows and the prose answer from the stream's result event (shape per the provider-billing client)."""
    result = next((e for e in events if isinstance(e, dict) and e.get('type') == 'result'), None)
    answer = result.get('answer') if result else None
    if isinstance(answer, str):
        try:
            answer = ast.literal_eval(answer)
        except (ValueError, SyntaxError):
            answer = {'response': answer}
    answer = answer if isinstance(answer, dict) else {}
    raw = answer.get('sql_response_from_db') or []
    rows = None
    try:
        rows = [list(r.values()) for r in json.loads(raw[0])] if raw else []
    except (ValueError, AttributeError, TypeError):
        rows = None
    return {'sql': answer.get('sql_code'), 'rows': rows, 'response': answer.get('response'),
            'rows_unparsed': raw if rows is None else None}


def model_question(question_id):
    return next(q for q in MODEL['questions'] if q['id'] == question_id)


def fill_as_of(text, as_of):
    if ':as_of' not in text:
        return text
    if not as_of:
        raise SystemExit('This question names the as-of date through :as_of; give --as-of YYYY-MM-DD or --out OUT.')
    return text.replace(':as_of', as_of)


def as_of_from_out(out):
    return json.loads((Path(out) / 'manifest.json').read_text())['as_of'][:10] if out else None


def normalise_rows(rows):
    """Rows as a sorted multiset of per-row value multisets, so neither the deployment's row order nor its column order decides the verdict."""
    key = lambda v: json.dumps(v, sort_keys=True, default=str)
    out = []
    for r in rows or []:
        values = list(r.values()) if isinstance(r, dict) else list(r)
        out.append(sorted([round(v, 6) if isinstance(v, float) else v for v in values], key=key))
    return sorted(out, key=key)


def grade(receipt, out, question_id=None):
    """Compare a receipt's rows with the gold SQL run over OUT's database. Returns {'verdict', 'detail'}."""
    qid = question_id or receipt.get('question_id')
    q = next((x for x in MODEL['questions'] if x['id'] == qid), None)
    if q is None:
        q = next((x for x in MODEL['questions'] if x['text'].split(' as of ')[0] in str(receipt.get('question', ''))), None)
    if q is None:
        return {'verdict': 'ungraded', 'detail': {'reason': 'no semantic-model question matches this receipt; pass --question-id'}}
    if q['kind'] == 'not_answerable':
        sql = receipt.get('sql')
        return {'verdict': 'declined' if not sql else 'answered_unanswerable',
                'detail': {'question_id': q['id'], 'sql': sql, 'response': str(receipt.get('response'))[:300], 'reason': q['reason']}}
    con = sqlite3.connect(Path(out) / 'data' / 'db' / 'estate.sqlite')
    gold = [list(r) for r in con.execute(q['gold_sql'], {'as_of': as_of_from_out(out)})]
    con.close()
    got = receipt.get('rows')
    if got is None:
        return {'verdict': 'unparsed', 'detail': {'question_id': q['id'], 'rows_unparsed': receipt.get('rows_unparsed')}}
    ok = normalise_rows(got) == normalise_rows(gold)
    return {'verdict': 'match' if ok else 'mismatch',
            'detail': {'question_id': q['id'], 'rows': got, 'gold_rows': gold, 'sql': receipt.get('sql'), 'gold_sql': q['gold_sql'], 'trap': q.get('trap')}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--grade', type=Path, help='grade an existing receipt against the gold SQL run over --out OUT; no network')
    ap.add_argument('--out', type=Path, help='generator output directory: the as-of date (manifest.json) and, for --grade, data/db/estate.sqlite')
    ap.add_argument('--question-id', choices=[q['id'] for q in MODEL['questions']], help='a question from ontology/semantic-model.json')
    ap.add_argument('--question', help='any question text, asked without gold SQL (agent runs)')
    ap.add_argument('--as-of', help='as-of date YYYY-MM-DD for the :as_of placeholder in a model question (default: from --out)')
    ap.add_argument('--definitions-loaded', choices=['yes', 'no', 'unknown'], default='unknown',
                    help='whether ontology/semantic-model.json was loaded into the deployment before asking; recorded in the receipt')
    ap.add_argument('--output', type=Path, help='fresh path for the receipt')
    ap.add_argument('--dry-run', action='store_true', help='print the requests and exit; no network')
    args = ap.parse_args()
    if args.grade:
        if not args.out:
            ap.error('--grade needs --out OUT (the database and as-of date the receipt was asked about)')
        verdict = grade(json.loads(args.grade.read_text()), args.out, args.question_id)
        print(json.dumps(verdict, indent=2))
        return 0 if verdict['verdict'] in ('match', 'declined') else 1
    if bool(args.question_id) == bool(args.question):
        ap.error('give exactly one of --question-id or --question (unless --grade)')
    if args.question:
        q = {'id': 'adhoc', 'text': args.question, 'kind': 'adhoc', 'gold_sql': None, 'trap': None}
        question = args.question
    else:
        q = model_question(args.question_id)
        question = fill_as_of(q['text'], args.as_of or as_of_from_out(args.out))
    if args.dry_run:
        print(json.dumps({'status': {'method': 'GET', 'path': '/api/semantic-compilation/status'},
                          'coverage': {'method': 'POST', 'path': '/api/question-entity-coverage', 'body': {'question': question}},
                          'chat': {'method': 'POST', 'path': '/api/chat/completions', 'body': {'question': question, 'target_db': TARGET_DB}}}, indent=2))
        return 0
    if not args.output or args.output.exists():
        ap.error('Use a fresh --output path')
    base = endpoint()
    token = os.environ.get('AUTO_ONTOLOGY_API_TOKEN')
    if not base or not token:
        ap.exit(1, f'Set AUTO_ONTOLOGY_HOST and AUTO_ONTOLOGY_API_TOKEN; no fallback. {BLOCKED}\n')
    started_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    started = time.monotonic()
    try:
        result = ask(base, token, question)
    except (RuntimeError, urllib.error.URLError, OSError, ValueError) as exc:
        ap.exit(1, f'Ontology answer not recorded: {type(exc).__name__}: {exc}; no fallback. {BLOCKED}\n')
    answer = extract_answer(result['events'])
    receipt = {'tool': 'auto_ontology', 'endpoint': base, 'database': TARGET_DB, 'question_id': q['id'], 'question': question,
               'kind': q['kind'], 'definitions_loaded': args.definitions_loaded, 'semantic_model': str(MODEL_PATH.relative_to(HERE.parent)),
               'sql': answer['sql'], 'rows': answer['rows'], 'rows_unparsed': answer['rows_unparsed'], 'response': answer['response'],
               'started_utc': started_utc, 'seconds': round(time.monotonic() - started, 3),
               'gold_sql': q.get('gold_sql'), 'trap': q.get('trap'), 'reason': q.get('reason'), **result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
