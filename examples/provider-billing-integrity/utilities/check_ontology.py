#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check ontology/semantic-model.json against the data, offline. Standard library only.

  python3 utilities/check_ontology.py

Builds the SQLite database in a temporary directory, runs every measure's SQL and checks its expected value, runs each
question's gold SQL and checks its expected rows, and confirms every table and column the model names exists. No network
and no Auto Ontology: this proves the intended meaning is right, not that a deployment produced it.
Exit code 0 when everything passes.
"""
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_database  # noqa: E402

MODEL = json.loads((HERE.parent / 'ontology' / 'semantic-model.json').read_text())


def run_checks():
    failures, checked = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / 'provider_billing.sqlite'
        build_database.build(db)
        con = sqlite3.connect(db)
        tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
        for term in MODEL['terms']:
            checked += 1
            if term['table'] not in tables:
                failures.append(f"term {term['name']}: no table {term['table']}")
                continue
            cols = {r[1] for r in con.execute(f"pragma table_info({term['table']})")}
            for attr in term['attributes']:
                if attr not in cols:
                    failures.append(f"term {term['name']}: no column {attr}")
        for m in MODEL['measures']:
            checked += 1
            cur = con.execute(m['sql'])
            names = [d[0] for d in cur.description]
            rows = [dict(zip(names, r)) for r in cur.fetchall()]
            want = m['check']
            hit = [r for r in rows if all(r.get(k) == v for k, v in want['where'].items())]
            if len(hit) != 1 or abs(hit[0][want['column']] - want['expected']) > 1e-9:
                failures.append(f"measure {m['name']}: expected {want['expected']}, got {hit}")
        for q in MODEL['questions']:
            checked += 1
            if q['kind'] != 'answerable':
                if q['gold_sql'] is not None or q['expected_rows'] is not None:
                    failures.append(f"question {q['id']}: a not_answerable question must have no gold SQL")
                continue
            rows = [list(r) for r in con.execute(q['gold_sql'])]
            if rows != q['expected_rows']:
                failures.append(f"question {q['id']}: expected {q['expected_rows']}, got {rows}")
        con.close()
    return checked, failures


def main():
    checked, failures = run_checks()
    for f in failures:
        print('FAIL', f)
    print(f'{checked} checks, {len(failures)} failed')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
