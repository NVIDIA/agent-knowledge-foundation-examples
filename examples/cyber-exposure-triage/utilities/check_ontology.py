#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check ontology/semantic-model.json against a generated OUT directory, offline. Standard library only.

  python3.12 utilities/check_ontology.py OUT [--truth OUT-truth/truth.json] [--model ontology/semantic-model.json]

Opens OUT/data/db/estate.sqlite, reads the as-of date from OUT/manifest.json and binds it to the model's :as_of
parameter. Confirms every table and column the model names exists, runs every measure and checks it returns one
number, runs each graded question's gold SQL and trap SQL and checks they return different results (the trap must
bite on this seed), and with --truth compares the gold results with the generator's answers in truth.json
(derived, keyed by task id). No network and no Auto Ontology: this proves the intended meaning is right on this
database, not that a deployment produced it. Prints "<n> checks, <k> failed"; exit code 0 when everything passes.
"""
import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE.parent / 'ontology' / 'semantic-model.json'
COLUMN_REF = re.compile(r'\b([a-z][a-z_]*)\.([a-z][a-z_]*)\b')


def load_model(path=None):
    return json.loads(Path(path or DEFAULT_MODEL).read_text())


def as_of_day(out_dir):
    """The as-of date (YYYY-MM-DD) from OUT/manifest.json, the value the model's :as_of parameter takes."""
    return json.loads((Path(out_dir) / 'manifest.json').read_text())['as_of'][:10]


def schema(con):
    """{table: {column, ...}} for the open database."""
    tables = {}
    for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
        tables[name] = {r[1] for r in con.execute(f'PRAGMA table_info("{name}")')}
    return tables


def run(con, sql, as_of):
    """Rows as lists, with the column names."""
    cur = con.execute(sql, {'as_of': as_of})
    return [d[0] for d in cur.description], [list(r) for r in cur.fetchall()]


def truth_value(truth, spec):
    value = truth
    for key in spec['path']:
        value = value[key]
    if spec.get('reduce') == 'sum_values':
        value = sum(value.values())
    return value


def compare_truth(rows, spec, truth):
    """None when the gold rows agree with the truth entry, else a message."""
    want = truth_value(truth, spec)
    if spec['compare'] == 'single_object':
        got = dict(zip(spec['columns'], rows[0])) if len(rows) == 1 else None
        return None if got == want else f'expected {want}, got {got}'
    if spec['compare'] == 'key_value_rows':
        got = {r[0]: r[1] for r in rows} if all(len(r) == 2 for r in rows) else None
        return None if got == want else f'expected {want}, got {got}'
    return f'unknown compare {spec["compare"]}'


def run_checks(out_dir, truth=None, model=None):
    """Returns (checks, failures). truth is the parsed truth.json or None; model is a parsed model or None for the default."""
    out_dir = Path(out_dir)
    model = model or load_model()
    as_of = as_of_day(out_dir)
    failures, checked = [], 0
    con = sqlite3.connect(out_dir / 'data' / 'db' / 'estate.sqlite')
    tables = schema(con)
    for term in model['terms']:
        checked += 1
        if term['table'] not in tables:
            failures.append(f"term {term['name']}: no table {term['table']}")
            continue
        for attr in term['attributes']:
            if attr not in tables[term['table']]:
                failures.append(f"term {term['name']}: no column {term['table']}.{attr}")
        if term.get('definition_sql'):
            try:
                run(con, term['definition_sql'], as_of)
            except sqlite3.Error as exc:
                failures.append(f"term {term['name']}: definition_sql failed: {exc}")
    for rel in model['relationships']:
        checked += 1
        for table, column in COLUMN_REF.findall(rel['via']):
            if table not in tables:
                failures.append(f"relationship {rel['from']} -> {rel['to']}: no table {table}")
            elif column not in tables[table]:
                failures.append(f"relationship {rel['from']} -> {rel['to']}: no column {table}.{column}")
        if rel.get('sql'):
            try:
                run(con, rel['sql'], as_of)
            except sqlite3.Error as exc:
                failures.append(f"relationship {rel['from']} -> {rel['to']}: sql failed: {exc}")
    for m in model['measures']:
        checked += 1
        try:
            names, rows = run(con, m['sql'], as_of)
        except sqlite3.Error as exc:
            failures.append(f"measure {m['name']}: sql failed: {exc}")
            continue
        want = m['check']
        if len(rows) != 1 or want['column'] not in names:
            failures.append(f"measure {m['name']}: expected one row with column {want['column']}, got {rows}")
            continue
        value = rows[0][names.index(want['column'])]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            failures.append(f"measure {m['name']}: {want['column']} is not a number: {value!r}")
        if truth is not None and want.get('truth'):
            checked += 1
            expected = truth_value(truth, want['truth'])
            if value != expected:
                failures.append(f"measure {m['name']}: truth says {expected}, got {value}")
    for q in model['questions']:
        checked += 1
        if q['kind'] != 'answerable':
            if q.get('gold_sql') is not None or q.get('trap_sql') is not None or q.get('expected_rows') is not None:
                failures.append(f"question {q['id']}: a not_answerable question must have no gold SQL, trap SQL or expected rows")
            continue
        try:
            _, gold = run(con, q['gold_sql'], as_of)
        except sqlite3.Error as exc:
            failures.append(f"question {q['id']}: gold_sql failed: {exc}")
            continue
        if q.get('expected_rows') is not None and gold != q['expected_rows']:
            failures.append(f"question {q['id']}: expected {q['expected_rows']}, got {gold}")
        if q.get('trap_sql'):
            try:
                _, trap = run(con, q['trap_sql'], as_of)
            except sqlite3.Error as exc:
                failures.append(f"question {q['id']}: trap_sql failed: {exc}")
                trap = None
            if trap is not None and trap == gold:
                failures.append(f"question {q['id']}: trap SQL returns the gold result on this seed ({gold}); the trap does not bite")
        if truth is not None and q.get('truth'):
            checked += 1
            problem = compare_truth(gold, q['truth'], truth)
            if problem:
                failures.append(f"question {q['id']}: {problem}")
    con.close()
    return checked, failures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, help='generator output directory (holds manifest.json and data/db/estate.sqlite)')
    ap.add_argument('--truth', type=Path, help="the generator's OUT-truth/truth.json; compares the gold results with its derived answers")
    ap.add_argument('--model', type=Path, help='semantic model to check, default ontology/semantic-model.json beside utilities/')
    args = ap.parse_args()
    truth = json.loads(args.truth.read_text()) if args.truth else None
    checked, failures = run_checks(args.out, truth=truth, model=load_model(args.model) if args.model else None)
    for f in failures:
        print('FAIL', f)
    print(f'{checked} checks, {len(failures)} failed')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
