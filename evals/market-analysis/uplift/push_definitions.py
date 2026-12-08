#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add (or remove) the governed definitions as Auto Ontology term and column descriptions, for the definitions arm.

  python3 evals/market-analysis/uplift/push_definitions.py TOKEN_FILE apply  BACKUP.json
  python3 evals/market-analysis/uplift/push_definitions.py TOKEN_FILE revert BACKUP.json

`apply` saves every description it changes to BACKUP.json (which must not exist), then appends the definition to it.
`revert` writes the saved descriptions back. Uses the REST gateway with an API token read from TOKEN_FILE (never printed).
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = os.environ.get('AUTO_ONTOLOGY_API_URL', 'http://localhost:3000').rstrip('/')
token_file, action, backup = Path(sys.argv[1]).expanduser(), sys.argv[2], Path(sys.argv[3])
HEADERS = {'x-api-key': token_file.read_text().strip(), 'Accept': 'application/json', 'Content-Type': 'application/json'}


def call(method, path, body=None):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode() if body is not None else None, HEADERS, method=method)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b'null')


if action == 'revert':
    for item in json.loads(backup.read_text()):
        call('PATCH', item['path'], {'description': item['description']})
    print('reverted', len(json.loads(backup.read_text())), 'descriptions')
    sys.exit(0)

if backup.exists():
    sys.exit('BACKUP.json exists: revert first or choose a new path')
definitions = json.loads((HERE / 'ontology_definitions.json').read_text())
terms = {t['name']: t for t in call('GET', '/api/terms')['terms']}
saved, changed = [], []
for table in definitions['tables']:
    term = terms[table['term']]
    path = f"/api/terms/{term['id']}"
    current = call('GET', path).get('description') or ''
    saved.append({'path': path, 'description': current})
    changed.append((path, (current + '\n\n' if current else '') + 'Definition: ' + table['description']))
    attrs = call('GET', f"{path}/column-attributes")['data']
    for attr in attrs:
        if attr.get('source_column') in table['columns']:
            apath = f"{path}/column-attributes/{attr['id']}"
            saved.append({'path': apath, 'description': attr.get('description') or ''})
            changed.append((apath, ((attr.get('description') or '') + ' ').strip() + ' Definition: ' + table['columns'][attr['source_column']]))
backup.write_text(json.dumps(saved, indent=1) + '\n')
for path, description in changed:
    call('PATCH', path, {'description': description})
print(f'applied {len(changed)} descriptions; originals saved to {backup}')
