#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build OUT/data/db/estate.sqlite from OUT/data/csv/*.csv with the keys and types declared in schema.py.

  python3.12 utilities/build_database.py --csv OUT/data/csv --out OUT/data/db/estate.sqlite

The generator calls build() itself; run this to rebuild the database from the CSV files, or to give Auto Ontology a
database with real primary and foreign keys instead of inferred ones. The database holds exactly the CSV rows: every
as-of judgement (leases, rule validity, exception expiry) is left to the reader. Standard library only.
"""
import argparse
import csv
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import TABLES  # noqa: E402


def _convert(value, kind):
    if value == '':
        return None
    if kind == 'INTEGER':
        return int(value)
    if kind == 'REAL':
        return float(value)
    return value


def build(csv_dir, out):
    """Create the SQLite file (which must not exist) and return row counts per table."""
    csv_dir, out = Path(csv_dir), Path(out)
    if out.exists():
        raise FileExistsError(f'{out} exists; use a fresh path')
    out.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(out)
    counts = {}
    for name, spec in TABLES.items():
        cols = spec['columns']
        kinds = {c: spec['types'].get(c, 'TEXT') for c in cols}
        decl = [f'"{c}" {kinds[c]}' + (' PRIMARY KEY' if c == spec['pk'] else '') for c in cols]
        decl += [f'FOREIGN KEY ("{c}") REFERENCES {ref}' for c, ref in spec['fk'].items()]
        con.execute(f'CREATE TABLE "{name}" ({", ".join(decl)})')
        with open(csv_dir / f'{name}.csv', newline='') as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != cols:
                raise ValueError(f'{name}.csv columns {reader.fieldnames} differ from schema {cols}')
            rows = [[_convert(r[c], kinds[c]) for c in cols] for r in reader]
        con.executemany(f'INSERT INTO "{name}" VALUES ({", ".join("?" for _ in cols)})', rows)
        counts[name] = len(rows)
    con.commit()
    con.close()
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    for name, n in build(a.csv, a.out).items():
        print(f'{name}: {n} rows')


if __name__ == '__main__':
    main()
