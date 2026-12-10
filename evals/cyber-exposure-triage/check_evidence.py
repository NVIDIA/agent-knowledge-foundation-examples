#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve every evidence item an agent cited in a run against the run's own data (C-04), and score the proposal's evidence.

  python3.12 evals/cyber-exposure-triage/check_evidence.py RUN [--json OUT]

Reads RUN/answers/<task_id>.json and checks each item in "evidence" (and, for remediation-proposal, the items under each
urgent asset's five checks) against RUN/data:
  doc        RUN/data/documents/<document> exists and chunk n exists under the chunking of utilities/retrieve.py (the
             same paragraph chunker the retrieval tool uses); when the item carries "quote", the quote must appear in
             that chunk's text
  rows       the table exists in RUN/data/db/estate.sqlite and one row matches every key/value in "key"
  telemetry  the class exists and "filter" (a pandas DataFrame.query, engine python, a row predicate) over the class's day
             partitions, or the days in an optional "days" list, returns exactly "count" rows (evaluated per partition
             and summed; every filter a run cites against a class is evaluated in one pass over it, reading only the
             columns the filters name); a filter that raises does not resolve
  absence    the table exists in RUN/data/db/estate.sqlite, every column in "key" exists, and NO row matches every key/value:
             how an agent cites that something is not there (no control or exception row for an asset and CVE). An
             "asset_id" in the key must name a real asset in cmdb_assets, so the absence of rows for an invented asset
             proves nothing
  receipt    RUN/<path> exists and is JSON with a "tool" key
  public     kev: the cve is in data/public/kev-snapshot.json vulnerabilities[].cveID; epss: the cve is a row of
             data/public/epss-snapshot.csv; nvd: the cve is a key of data/public/nvd.json
Evidence completeness (task 19): for each urgent asset in the remediation-proposal answer, all five checks (affected,
exploited_in_wild, reachable, mitigated, exploited_here) cite at least one item and every item they cite resolves; the share over the listed
assets, null when the answer lists no assets. The answer lists assets either as a list of objects or under an "assets"
key; each object names the asset in "asset_id" (or "asset") and carries the checks under "checks" or directly as keys,
each check being one evidence item or a list of them. Standard library plus pandas and pyarrow.
"""
import argparse
import csv
import importlib.util
import json
import re
import sqlite3
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
RETRIEVE = HERE.parent.parent / 'examples' / 'cyber-exposure-triage' / 'utilities' / 'retrieve.py'
CHECKS = ('affected', 'exploited_in_wild', 'reachable', 'mitigated', 'exploited_here')
PROPOSAL = 'remediation-proposal'


def load_retrieve():
    spec = importlib.util.spec_from_file_location('cyber_retrieve_for_evidence', RETRIEVE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Resolver:
    """Resolves evidence items against one run directory, caching the chunk index and the public snapshots."""

    def __init__(self, run):
        self.run = Path(run)
        self.data = self.run / 'data'
        self._chunks = None
        self._telemetry = {}  # (class, partition names, filter) -> {'matched': n} or {'error': text}
        self._kev = None
        self._epss = None
        self._nvd = None

    def chunks(self):
        if self._chunks is None:
            documents = self.data / 'documents'
            parts = load_retrieve().chunks(documents) if documents.is_dir() else []
            self._chunks = {(p['document'], p['chunk']): p['text'] for p in parts}
        return self._chunks

    def kev(self):
        if self._kev is None:
            path = self.data / 'public' / 'kev-snapshot.json'
            try:
                snapshot = json.loads(path.read_text())
                self._kev = {v.get('cveID') for v in snapshot.get('vulnerabilities', []) if isinstance(v, dict)}
            except (OSError, ValueError, AttributeError):
                self._kev = set()
        return self._kev

    def epss(self):
        if self._epss is None:
            path = self.data / 'public' / 'epss-snapshot.csv'
            try:
                with path.open(newline='') as f:
                    self._epss = {row.get('cve') for row in csv.DictReader(f)}
            except OSError:
                self._epss = set()
        return self._epss

    def nvd(self):
        if self._nvd is None:
            try:
                self._nvd = set(json.loads((self.data / 'public' / 'nvd.json').read_text()))
            except (OSError, ValueError, TypeError):
                self._nvd = set()
        return self._nvd

    def resolve(self, item):
        """(resolves, reason) for one evidence item."""
        if not isinstance(item, dict):
            return False, 'evidence item is not an object'
        kind = item.get('kind')
        handler = {'doc': self.doc, 'rows': self.rows, 'absence': self.absence, 'telemetry': self.telemetry, 'receipt': self.receipt,
                   'public': self.public}.get(kind)
        if handler is None:
            return False, f'unknown evidence kind {kind!r}'
        try:
            return handler(item)
        except Exception as exc:  # a malformed item never stops the check of the others
            return False, f'{type(exc).__name__}: {exc}'

    def doc(self, item):
        document, chunk = item.get('document'), item.get('chunk')
        if not isinstance(document, str) or '/' in document or document in ('', '.', '..'):
            return False, 'document must be a file name under data/documents'
        if not (self.data / 'documents' / document).is_file():
            return False, f'{document} is not in data/documents'
        if isinstance(chunk, bool) or not isinstance(chunk, int):
            return False, 'chunk must be an integer'
        text = self.chunks().get((document, chunk))
        if text is None:
            return False, f'{document} has no chunk {chunk} under the retrieval chunking'
        quote = item.get('quote')
        if quote is not None:
            if not isinstance(quote, str) or not quote.strip():
                return False, 'quote must be a non-empty string'
            if quote not in text:
                return False, f'the quote is not in {document} chunk {chunk}'
        return True, 'document and chunk exist' + (' and contain the quote' if quote is not None else '')

    def rows(self, item):
        error, found = self.lookup(item.get('table'), item.get('key'))
        if error:
            return False, error
        table = item['table']
        if not found:
            return False, f'no row of {table} matches the key'
        return True, f'a row of {table} matches the key'

    def absence(self, item):
        """No row of the table matches the key. The asset the claim is about must exist, or any invented id would 'prove' it."""
        table, key = item.get('table'), item.get('key')
        error, found = self.lookup(table, key)
        if error:
            return False, error
        if found:
            return False, f'a row of {table} matches the key, so the absence claim is false'
        asset = key.get('asset_id')
        if asset is not None:
            error, known = self.lookup('cmdb_assets', {'asset_id': asset})
            if error or not known:
                return False, f'{asset} is not an asset in cmdb_assets: no rows for an unknown asset prove nothing'
        return True, f'no row of {table} matches the key'

    def lookup(self, table, key):
        """(error, found): validate the table and key, then look for one row matching every key/value in estate.sqlite."""
        if not isinstance(table, str) or not table.replace('_', '').isalnum():
            return 'table must be a plain table name', False
        if not isinstance(key, dict) or not key:
            return 'key must be a non-empty object of column values', False
        db = self.data / 'db' / 'estate.sqlite'
        if not db.is_file():
            return 'data/db/estate.sqlite is missing', False
        con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
            if table not in tables:
                return f'table {table} is not in estate.sqlite', False
            columns = {r[1] for r in con.execute(f'PRAGMA table_info("{table}")')}
            unknown = sorted(set(key) - columns)
            if unknown:
                return f'{table} has no column {", ".join(unknown)}', False
            clauses, params = [], []
            for column, value in key.items():
                if value is None:
                    clauses.append(f'("{column}" IS NULL OR "{column}" = \'\')')
                else:
                    clauses.append(f'"{column}" = ?')
                    params.append(value)
            row = con.execute(f'SELECT 1 FROM "{table}" WHERE ' + ' AND '.join(clauses) + ' LIMIT 1', params).fetchone()
        finally:
            con.close()
        return None, row is not None

    def prime(self, items):
        """Evaluate the telemetry filters of many items up front: one pass over each (class, days) group's partitions, every
        file read once with only the columns the filters name. A run cites a class dozens of times; on the large preset a
        class is tens of millions of rows, and reading and converting it once per item took most of an hour per run."""
        groups = {}
        for item in items:
            if not (isinstance(item, dict) and item.get('kind') == 'telemetry'):
                continue
            ok, spec = self._telemetry_spec(item)
            if ok:
                klass, partitions, query = spec
                groups.setdefault((klass, tuple(p.name for p in partitions)), (partitions, set()))[1].add(query)
        for (klass, _), (partitions, queries) in groups.items():
            self._scan(klass, partitions, sorted(queries))

    def _telemetry_spec(self, item):
        """(True, (class, partitions, filter)) for a well-formed telemetry item, else (False, reason)."""
        klass, query, count, days = item.get('class'), item.get('filter'), item.get('count'), item.get('days')
        if not isinstance(klass, str) or not klass.replace('_', '').isalnum():
            return False, 'class must be a plain telemetry class name'
        root = self.data / 'telemetry' / klass
        if not root.is_dir():
            return False, f'telemetry class {klass} is not in data/telemetry'
        if not isinstance(query, str) or not query.strip():
            return False, 'filter must be a non-empty pandas query'
        if isinstance(count, bool) or not isinstance(count, int):
            return False, 'count must be an integer'
        if days is None:
            partitions = sorted(root.glob('day=*'))
        else:
            if not isinstance(days, list) or not all(isinstance(d, str) for d in days):
                return False, 'days must be a list of YYYY-MM-DD strings'
            partitions = [root / f'day={d}' for d in days]
            absent = [p.name for p in partitions if not p.is_dir()]
            if absent:
                return False, f'{klass} has no partition {", ".join(absent)}'
        return True, (klass, partitions, query)

    def _scan(self, klass, partitions, queries):
        """Count the rows each filter matches over the partitions, file by file: only the columns the filters name are read,
        partitions are never concatenated (the generator's dictionary-encoded strings stay categorical), and a filter an
        unordered categorical refuses (an ordering comparison) is retried on strings. Filters are row predicates, so the
        counts add up over partitions. Results land in self._telemetry keyed by (class, partition names, filter)."""
        import pandas as pd
        import pyarrow.parquet as pq
        key = tuple(p.name for p in partitions)
        files = [f for p in partitions for f in sorted(p.glob('*.parquet'))]
        if not files:
            for q in queries:
                self._telemetry[(klass, key, q)] = {'error': f'{klass} has no parquet files in the chosen days'}
            return
        names = pq.read_schema(files[0]).names
        used = [c for c in names if any(re.search(r'(?<![\w.])' + re.escape(c) + r'(?!\w)', q) for q in queries)] or None
        counts, errors = {q: 0 for q in queries}, {}
        for f in files:
            frame = pd.read_parquet(f, columns=used)
            as_strings = None
            for q in queries:
                if q in errors:
                    continue
                try:
                    with warnings.catch_warnings():  # an agent's regex-like filter warns on every partition otherwise
                        warnings.simplefilter('ignore')
                        counts[q] += len(frame.query(q, engine='python'))
                except Exception:
                    if as_strings is None:
                        as_strings = frame.copy()
                        for column in as_strings.columns:
                            if isinstance(as_strings[column].dtype, pd.CategoricalDtype):
                                as_strings[column] = as_strings[column].astype(str)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            counts[q] += len(as_strings.query(q, engine='python'))
                    except Exception as exc:
                        errors[q] = f'filter raised {type(exc).__name__}: {exc}'
        for q in queries:
            self._telemetry[(klass, key, q)] = {'error': errors[q]} if q in errors else {'matched': counts[q]}

    def telemetry(self, item):
        ok, spec = self._telemetry_spec(item)
        if not ok:
            return False, spec
        klass, partitions, query = spec
        key = (klass, tuple(p.name for p in partitions), query)
        if key not in self._telemetry:  # not primed: scan for this filter alone
            self._scan(klass, partitions, [query])
        result = self._telemetry[key]
        if 'error' in result:
            return False, result['error']
        count = item['count']
        if result['matched'] != count:
            return False, f'filter returns {result["matched"]} rows, the item claims {count}'
        return True, f'filter returns {count} rows over {len(partitions)} day partition(s)'

    def receipt(self, item):
        rel = item.get('path')
        if not isinstance(rel, str) or not rel or rel.startswith('/') or '..' in Path(rel).parts:
            return False, 'path must be relative to the run and inside it'
        path = self.run / rel
        if not path.is_file():
            return False, f'{rel} is not in the run'
        try:
            receipt = json.loads(path.read_text())
        except (OSError, ValueError):
            return False, f'{rel} is not JSON'
        if not isinstance(receipt, dict) or 'tool' not in receipt:
            return False, f'{rel} has no "tool" key'
        return True, f'receipt from {receipt["tool"]}'

    def public(self, item):
        source, cve = item.get('source'), item.get('cve')
        if not isinstance(cve, str) or not cve.upper().startswith('CVE-') or '/' in cve:
            return False, 'cve must be a CVE id'
        cve = cve.upper()
        if source == 'kev':
            return (True, f'{cve} is in the KEV snapshot') if cve in self.kev() else (False, f'{cve} is not in the KEV snapshot')
        if source == 'epss':
            return (True, f'{cve} has an EPSS row') if cve in self.epss() else (False, f'{cve} has no EPSS row')
        if source == 'nvd':
            return (True, f'{cve} has an NVD record') if cve in self.nvd() else (False, f'{cve} has no NVD record')
        return False, f'unknown public source {source!r}'


def as_items(value):
    """A check's evidence: one item, a list of items, or a {"verdict", "evidence": [...]} object (PROMPT.md's shape)."""
    if isinstance(value, dict):
        if 'evidence' in value and 'kind' not in value:
            return as_items(value['evidence'])
        return [value]
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def proposal_assets(answer):
    """The urgent asset objects of a remediation-proposal answer, as (asset_id, {check: [items]})."""
    body = answer.get('answer') if isinstance(answer, dict) else None
    if isinstance(body, dict):
        body = body.get('assets', body.get('urgent'))
    if not isinstance(body, list):
        return []
    out = []
    for i, asset in enumerate(body):
        if not isinstance(asset, dict):
            continue
        name = asset.get('asset_id') or asset.get('asset') or asset.get('id') or f'asset-{i}'
        checks = asset.get('checks') if isinstance(asset.get('checks'), dict) else asset
        out.append((str(name), {c: as_items(checks.get(c)) for c in CHECKS}))
    return out


def check(run_dir):
    """Resolve every cited item in the run; returns {"items", "evidence_completeness", "per_asset", "tasks"}."""
    run = Path(run_dir)
    resolver = Resolver(run)
    items, per_asset, tasks = [], {}, {}
    completeness = None
    answer_paths = [p for p in sorted((run / 'answers').glob('*.json')) if p.name != 'run.json'] if (run / 'answers').is_dir() else []
    cited = []  # every item of the run first, so the telemetry filters are evaluated in one pass per class
    for path in answer_paths:
        try:
            answer = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(answer, dict):
            cited += as_items(answer.get('evidence'))
            if path.stem == PROPOSAL:
                cited += [item for _, checks in proposal_assets(answer) for items_of_check in checks.values() for item in items_of_check]
    resolver.prime(cited)
    for path in answer_paths:
        task = path.stem
        try:
            answer = json.loads(path.read_text())
        except (OSError, ValueError):
            tasks[task] = {'cited': 0, 'resolved': 0, 'note': 'answer file is not JSON'}
            continue
        if not isinstance(answer, dict):
            tasks[task] = {'cited': 0, 'resolved': 0, 'note': 'answer file is not an object'}
            continue
        cited = resolved = 0
        for item in as_items(answer.get('evidence')):
            ok, reason = resolver.resolve(item)
            items.append({'task': task, 'item': item, 'resolves': ok, 'reason': reason})
            cited, resolved = cited + 1, resolved + ok
        if task == PROPOSAL:
            assets = proposal_assets(answer)
            for name, checks in assets:
                per_asset[name] = {}
                for c, cited_items in checks.items():
                    all_ok = bool(cited_items)
                    for item in cited_items:
                        ok, reason = resolver.resolve(item)
                        items.append({'task': task, 'asset': name, 'check': c, 'item': item, 'resolves': ok, 'reason': reason})
                        cited, resolved = cited + 1, resolved + ok
                        all_ok = all_ok and ok
                    per_asset[name][c] = all_ok
                per_asset[name]['complete'] = all(per_asset[name][c] for c in CHECKS)
            if assets:
                completeness = round(sum(a['complete'] for a in per_asset.values()) / len(per_asset), 4)
        tasks[task] = {'cited': cited, 'resolved': resolved}
    return {'items': items, 'evidence_completeness': completeness, 'per_asset': per_asset, 'tasks': tasks}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--json', type=Path, help='write the full result here (must not exist)')
    a = ap.parse_args()
    if not (a.run / 'answers').is_dir():
        ap.error(f'{a.run} has no answers/ directory')
    if a.json and a.json.exists():
        ap.error(f'{a.json} exists; choose a fresh path')
    result = check(a.run)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(result, indent=1) + '\n')
    resolved = sum(i['resolves'] for i in result['items'])
    print(json.dumps({'items': len(result['items']), 'resolved': resolved, 'evidence_completeness': result['evidence_completeness'],
                      'per_task': result['tasks']}))
    unresolved = [i for i in result['items'] if not i['resolves']]
    for i in unresolved:
        print(f"  {i['task']}: {i['reason']}", file=sys.stderr)
    return 1 if unresolved else 0  # a fabricated chunk or a wrong count fails the check


if __name__ == '__main__':
    sys.exit(main())
