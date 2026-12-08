#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the generator's governed definitions into a running Auto Ontology as certified table and column descriptions.

  python3 evals/supply-chain-analytics-stack/ontology/load_definitions.py OUT [--database warehouse]

OUT is a generate_data.py output; its ontology/metadata.json holds the definitions (what each table means, which status
codes count as usable stock or firm demand, case conversion, which plan is current). Uses AUTO_ONTOLOGY_API_URL and
AUTO_ONTOLOGY_API_TOKEN: exports the model to find node ids, PATCHes /api/nodes/{id}, then exports again to check the
descriptions persisted (the nvidia-ontology-management skill's write and readback). Standard library only.
"""
import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path


def call(method, path, body=None):
    req = urllib.request.Request(os.environ['AUTO_ONTOLOGY_API_URL'].rstrip('/') + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={'x-api-key': os.environ['AUTO_ONTOLOGY_API_TOKEN'], 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode()


def nodes(database):
    """{table: (id, {column: id})} from the YAML export (ids sit on their own lines next to the names)."""
    out, table, last_id, db = {}, None, None, None
    for line in call('POST', '/api/model/export', {'databases': [], 'format': 'auto_ontology'}).splitlines():
        if m := re.match(r'\s*- id: (\S+)', line):
            last_id = m.group(1)
        elif m := re.match(r'\s*database_name: (\S+)', line):
            db, table = m.group(1), None
        elif db == database and (m := re.match(r'(\s*)name: (\S+)', line)):
            depth = len(m.group(1))
            if depth == 8:
                table = m.group(2)
                out[table] = (last_id, {})
            elif depth == 10 and table:
                out[table][1][m.group(2)] = last_id
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--database', default='warehouse')
    a = ap.parse_args()
    meta = json.loads((a.out / 'ontology' / 'metadata.json').read_text())
    found, written = nodes(a.database), []
    for table, spec in meta.items():
        if table not in found:
            sys.exit(f'{table}: not in the Auto Ontology catalog for database {a.database}')
        table_id, columns = found[table]
        call('PATCH', f'/api/nodes/{table_id}', {'description': spec['description'], 'description_certified': True})
        written.append(table)
        for col in spec.get('columns', []):
            call('PATCH', f'/api/nodes/{columns[col["name"]]}', {'description': col['description'], 'description_certified': True})
            written.append(f'{table}.{col["name"]}')
    exported = call('POST', '/api/model/export', {'databases': [], 'format': 'auto_ontology'})
    missing = [w for w, spec in ((t, meta[t]) for t in meta) if spec['description'][:40] not in exported.replace('\n', ' ').replace('  ', ' ')]
    print(json.dumps({'written': len(written), 'not_found_on_readback': missing}))


if __name__ == '__main__':
    main()
