#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a SQLite database from data/*.csv, the structured source Auto Ontology ingests.

  python3 utilities/build_database.py --out /path/to/provider_billing.sqlite

Standard library only. Tables, keys and column types are declared here, so Auto Ontology sees real primary and foreign
keys instead of inferring them. The database holds exactly the CSV rows, including claims and findings dated after the
2026-06-30 anchor: every measure in ontology/semantic-model.json therefore states its as-of date explicitly. The file is
not committed (point Auto Ontology's connection string at it, e.g. sqlite:////data/provider_billing.sqlite).
"""
import argparse
import csv
import sqlite3
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / 'data'
TABLES = {
    'addresses': {'pk': 'address_id', 'fk': {}, 'integer': set(), 'real': set()},
    'bank_accounts': {'pk': 'bank_account_id', 'fk': {}, 'integer': set(), 'real': set()},
    'beneficiaries': {'pk': 'beneficiary_id', 'fk': {}, 'integer': set(), 'real': set()},
    'providers': {'pk': 'provider_id', 'fk': {'address_id': 'addresses(address_id)', 'bank_account_id': 'bank_accounts(bank_account_id)'},
                  'integer': set(), 'real': set()},
    'claims': {'pk': 'claim_id', 'fk': {'provider_id': 'providers(provider_id)', 'beneficiary_id': 'beneficiaries(beneficiary_id)'},
               'integer': set(), 'real': {'paid_usd'}},
    'audit_findings': {'pk': 'finding_id', 'fk': {'provider_id': 'providers(provider_id)'}, 'integer': set(), 'real': {'recovered_usd'}},
}


def build(out):
    con = sqlite3.connect(out)
    counts = {}
    for name, spec in TABLES.items():
        with open(DATA / f'{name}.csv', newline='') as f:
            reader = csv.DictReader(f)
            header, rows = reader.fieldnames, list(reader)

        def kind(col):
            return 'INTEGER' if col in spec['integer'] else 'REAL' if col in spec['real'] else 'TEXT'

        cols = [f'"{c}" {kind(c)}' + (' PRIMARY KEY' if c == spec['pk'] else '') for c in header]
        cols += [f'FOREIGN KEY ("{c}") REFERENCES {ref}' for c, ref in spec['fk'].items()]
        con.execute(f'CREATE TABLE "{name}" ({", ".join(cols)})')
        con.executemany(f'INSERT INTO "{name}" VALUES ({", ".join("?" for _ in header)})',
                        [[(None if r[c] == '' else (int(r[c]) if kind(c) == 'INTEGER' else float(r[c]) if kind(c) == 'REAL' else r[c]))
                          for c in header] for r in rows])
        counts[name] = len(rows)
    con.commit()
    con.close()
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True, help='SQLite file to create (must not exist)')
    out = ap.parse_args().out
    if out.exists():
        ap.error('Use a fresh output path')
    for name, n in build(out).items():
        print(f'{name}: {n} rows')


if __name__ == '__main__':
    main()
