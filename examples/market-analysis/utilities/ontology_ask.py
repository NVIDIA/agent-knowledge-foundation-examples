#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ask Auto Ontology a question in business terms (text-to-SQL) over its REST gateway: Question 1's default route.

  python3 utilities/ontology_ask.py "How many issuers are in each sector?" --output receipts/q1-ontology.json

Calls POST $AUTO_ONTOLOGY_API_URL/api/chat/completions (default http://localhost:3000) with an API token from
AUTO_ONTOLOGY_API_TOKEN, or from the file named by AUTO_ONTOLOGY_TOKEN_FILE, sent as `x-api-key` (never printed). The
receipt is the receipt q1.json carries: {"tool": "auto_ontology", "route": "rest", "question", "sql", "rows", "row_count",
"truncated", "seconds"}. Without a token, or when the service cannot be reached, it writes {"blocked": true, "reason"} and
exits 2: report Question 1's ontology part as blocked. An MCP client signed in to Auto Ontology (`ask_question`) is an
equivalent route when the harness supports it. One question can take several minutes. Standard library only.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROW_CAP = 100  # Auto Ontology returns at most this many rows


def token():
    if os.environ.get('AUTO_ONTOLOGY_API_TOKEN'):
        return os.environ['AUTO_ONTOLOGY_API_TOKEN']
    path = os.environ.get('AUTO_ONTOLOGY_TOKEN_FILE')
    return Path(path).expanduser().read_text().strip() if path and Path(path).expanduser().exists() else None


def ask(question, database, timeout=1200):
    secret = token()
    if not secret:
        return {'blocked': True, 'reason': 'no Auto Ontology API token (set AUTO_ONTOLOGY_API_TOKEN or AUTO_ONTOLOGY_TOKEN_FILE)'}
    url = os.environ.get('AUTO_ONTOLOGY_API_URL', 'http://localhost:3000').rstrip('/') + '/api/chat/completions'
    body = {'question': question} | ({'target_db': database} if database else {})
    req = urllib.request.Request(url, json.dumps(body).encode(), {'x-api-key': secret, 'Content-Type': 'application/json',
                                                                  'Accept': 'text/event-stream'})
    started, result = time.monotonic(), None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            for raw in response:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:') or line[5:].strip() == '[DONE]':
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get('type') == 'result':
                    result = event.get('answer') or {}
    except (urllib.error.URLError, OSError) as error:
        return {'blocked': True, 'reason': f'Auto Ontology not reachable at {url}: {type(error).__name__}: {error}'[:300]}
    if not result or not result.get('sql_code'):
        return {'tool': 'auto_ontology', 'route': 'rest', 'question': question, 'sql': None, 'rows': [], 'row_count': 0,
                'truncated': False, 'answer': (result or {}).get('response'), 'seconds': round(time.monotonic() - started, 1)}
    rows = json.loads(result['sql_response_from_db'][0]) if result.get('sql_response_from_db') else []
    return {'tool': 'auto_ontology', 'route': 'rest', 'question': question, 'sql': result['sql_code'], 'rows': rows,
            'row_count': len(rows), 'truncated': len(rows) >= ROW_CAP, 'answer': result.get('response'),
            'seconds': round(time.monotonic() - started, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('question')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--database', default='market', help="Auto Ontology's name for the example database")
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Use a fresh output path')
    receipt = ask(args.question, args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, default=str) + '\n')
    print(args.output)
    return 2 if receipt.get('blocked') else 0


if __name__ == '__main__':
    sys.exit(main())
