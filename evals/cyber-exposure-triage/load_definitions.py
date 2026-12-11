#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the example's semantic model into a running Auto Ontology deployment, additively, with a receipt (evaluator tool).

  set -a; . examples/cyber-exposure-triage/.env; set +a       # AUTO_ONTOLOGY_HOST (web origin), AUTO_ONTOLOGY_API_TOKEN
  python3.12 evals/cyber-exposure-triage/load_definitions.py --receipt evals/cyber-exposure-triage/evidence/ontology-definitions-load.json \\
      [--model examples/cyber-exposure-triage/ontology/semantic-model.json] [--export-dir DIR] [--apply]

Auto Ontology compiles its own glossary from the data; the SOP meanings in ontology/semantic-model.json (what counts as a
high-value asset, an open finding, a KEV finding, how a finding resolves to an asset, the three measures) are loaded on
top of it the way the first live check did (RUNBOOK, Auto Ontology section): never `replace=true` on a model import,
never a compilation reset. Steps:
  1. POST /api/model/export (all databases, auto_ontology format) and keep the YAML as the rollback artifact
     (<export-dir>/ontology-export-before.yaml, sha256 in the receipt); the export maps tables to the deployment's terms
     and columns to column attributes, and lists the SQL attributes and custom analyses already present;
  2. compose, per deployment term, a description from the model's terms for that table (name, description, source) and the
     relationships that pass through the table, and per column attribute the model's attribute text;
  3. plan the writes: PATCH /api/terms/{id} and PATCH /api/terms/{id}/column-attributes/{id} with the composed
     descriptions (skipped when the deployment already says exactly that), POST /api/sql-attributes for the model's
     definitions without an as-of parameter plus the two SOP filters (open finding, KEV finding), POST /api/custom-analyses
     for the three measures (skipped by name when the export already lists them: the load is idempotent);
  4. without --apply, print the plan and write the receipt with status "dry-run"; with --apply, validate each SQL attribute
     and analysis first (POST .../validate), perform the writes, export again, and record every request path, status,
     created id, previous description and the rollback for each write.
The token is sent as x-api-key and never printed or stored. Standard library plus pyyaml.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

KIT = Path(__file__).resolve().parent
EXAMPLE = KIT.parents[1] / 'examples' / 'cyber-exposure-triage'
DEFAULT_MODEL = EXAMPLE / 'ontology' / 'semantic-model.json'
# model terms whose attribute texts stand on their own (no "Label: " prefix), as the first live check loaded them
UNPREFIXED_TERMS = ('Asset', 'Business service', 'Open finding', 'KEV catalog entry', 'In-force firewall rule', 'Segment')
SOP_FILTERS = [
    ('scanner_findings', 'Open finding (filter)',
     "SOP-SEC-011: a finding whose state_code is 'O' (open) or 'F' (fixed, not yet verified by a rescan). V and X are closed.",
     "SELECT * FROM scanner_findings WHERE state_code IN ('O', 'F')"),
    ('scanner_findings', 'KEV finding (filter)',
     'A finding whose cve_id is in kev_catalog; membership is decided by the join, not by a flag on the finding.',
     'SELECT f.* FROM scanner_findings f JOIN kev_catalog k ON k.cve_id = f.cve_id'),
]


# ------------------------------------------------------------------ deployment client (token never printed)
class Deployment:
    def __init__(self, origin, token, timeout=300):
        self.origin, self.token, self.timeout = origin.rstrip('/'), token, timeout

    def call(self, method, path, body=None, accept='application/json'):
        data = None if body is None else json.dumps(body).encode()
        headers = {'x-api-key': self.token, 'Accept': accept}
        if data is not None:
            headers['Content-Type'] = 'application/json'
        req = urllib.request.Request(self.origin + path, data=data, method=method, headers=headers)
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return r.status, r.read().decode()
            except urllib.error.HTTPError as e:
                return e.code, e.read().decode()
            except (TimeoutError, urllib.error.URLError, OSError) as e:
                # a description update makes the backend delete the row's embedding and re-embed it through the catalog, with its
                # own retry chain of many minutes when the embedding endpoint degrades (2026-11-19/20: 503/504 on nearly every call).
                # A timeout is recorded, not retried: the server is still working on the request. One retry on connection errors.
                timed_out = isinstance(e, TimeoutError) or 'timed out' in str(e)
                if attempt == 1 or timed_out:
                    return None, f'{type(e).__name__}: {str(e)[:200]}'

    def export(self):
        status, text = self.call('POST', '/api/model/export', {'databases': [], 'format': 'auto_ontology'}, accept='application/x-yaml, text/yaml, */*')
        if status != 200:
            raise SystemExit(f'model export failed: {status} {text[:300]}')
        return text


def origin_from_env():
    host = os.environ.get('AUTO_ONTOLOGY_HOST', '').strip()
    if not host:
        return None
    return (host if host.startswith(('http://', 'https://')) else 'http://' + host).rstrip('/')


# ------------------------------------------------------------------ planning (pure: export dict + model dict -> writes)
def index_export(export):
    """table name -> term, column id -> (table, column), existing SQL attribute and custom analysis names."""
    table_by_id, col_by_id = {}, {}
    for db in (export.get('data_layer') or {}).get('databases') or []:
        for sch in db.get('schemas') or []:
            for tbl in sch.get('tables') or []:
                table_by_id[tbl['id']] = tbl['name']
                for col in tbl.get('columns') or []:
                    col_by_id[col['id']] = (tbl['name'], col['name'])
    semantic = export.get('semantic_layer') or {}
    term_by_table = {}
    for term in semantic.get('terms') or []:
        for tid in term.get('represents') or []:
            if tid in table_by_id:
                term_by_table[table_by_id[tid]] = term
    attrs = semantic.get('sql_attributes') or {}
    attr_items = [a for group in attrs.values() for a in group] if isinstance(attrs, dict) else list(attrs)
    existing = {'sql_attributes': {a.get('name'): a.get('id') for a in attr_items if isinstance(a, dict)},
                'custom_analyses': {c.get('name'): c.get('id') for c in (semantic.get('custom_analyses') or []) if isinstance(c, dict)}}
    return term_by_table, col_by_id, existing


def compose(model):
    """Per-table term sentences, per-column attribute sentences, SQL attributes and analyses from the semantic model."""
    term_text, col_text, sql_attrs = {}, {}, []
    for t in model['terms']:
        table, label = t['table'], t['name']
        body = t.get('description') or t.get('definition') or ''
        src = f" Source: {t['source']}." if t.get('source') else ''
        term_text.setdefault(table, []).append(f'{label}: {body}{src}')
        for col, desc in (t.get('attributes') or {}).items():
            col_text.setdefault((table, col), []).append(desc if label in UNPREFIXED_TERMS else f'{label}: {desc}')
        if t.get('definition_sql') and ':as_of' not in t['definition_sql']:
            sql_attrs.append((table, label, f'{body}{src}', t['definition_sql']))
    sql_attrs.extend(SOP_FILTERS)
    for r in model.get('relationships') or []:
        for table in {tb for tb in term_text if tb in (r.get('via') or '')}:
            term_text[table].append(f"Relationship: {r['from']} -> {r['to']} ({r['cardinality']}): {r['meaning']}; via {r['via']}.")
    analyses = [(m['name'], f"{m['definition']} Unit: {m['unit']}; grain: {m['grain']}. The :as_of parameter is the as-of date (YYYY-MM-DD).", m['sql'])
                for m in model.get('measures') or []]
    return term_text, col_text, sql_attrs, analyses


def plan(export, model, force=frozenset(), refresh=frozenset()):
    """The ordered writes, each {kind, method, path, body, name, previous, new | skip}. Pure.
    `force` holds PATCH paths to write even when the description already matches: a failed update may have left the
    description saved but its embedding row deleted, and only a new PATCH makes the server re-embed it. `refresh` holds names of
    SQL attributes and custom analyses whose creation failed after the object was saved: they are PUT with the same content,
    which re-parses the SQL and refreshes the embedding."""
    term_by_table, col_by_id, existing = index_export(export)
    term_text, col_text, sql_attrs, analyses = compose(model)
    writes = []
    for table, sentences in term_text.items():
        term = term_by_table.get(table)
        if not term:
            writes.append({'kind': 'term-description', 'skip': f'no deployment term represents {table}', 'name': table})
            continue
        new = ' '.join(sentences)
        previous = term.get('description') or ''
        path = f"/api/terms/{term['id']}"
        if previous == new and path not in force:
            writes.append({'kind': 'term-description', 'skip': 'already loaded', 'name': term['name']})
            continue
        writes.append({'kind': 'term-description', 'method': 'PATCH', 'path': path, 'body': {'description': new},
                       'name': term['name'], 'previous': previous, 'new': new, **({'forced': True} if path in force else {})})
    for (table, col), sentences in col_text.items():
        term = term_by_table.get(table)
        if not term:
            continue
        attr = next((a for a in term.get('columns_attributes') or [] if col_by_id.get(a.get('column_id')) == (table, col)), None)
        if not attr:
            writes.append({'kind': 'column-description', 'skip': 'no column attribute on the deployment term', 'name': f'{table}.{col}'})
            continue
        new = ' '.join(sentences)
        previous = attr.get('description') or ''
        path = f"/api/terms/{term['id']}/column-attributes/{attr['id']}"
        if previous == new and path not in force:
            writes.append({'kind': 'column-description', 'skip': 'already loaded', 'name': f"{term['name']}.{attr['name']} ({table}.{col})"})
            continue
        writes.append({'kind': 'column-description', 'method': 'PATCH', 'path': path, **({'forced': True} if path in force else {}),
                       'body': {'description': new}, 'name': f"{term['name']}.{attr['name']} ({table}.{col})", 'previous': previous, 'new': new})
    for table, name, desc, expr in sql_attrs:
        term = term_by_table.get(table)
        if not term:
            writes.append({'kind': 'sql-attribute', 'skip': f'no deployment term represents {table}', 'name': name})
            continue
        if name in existing['sql_attributes']:
            if name in refresh and existing['sql_attributes'][name]:
                writes.append({'kind': 'sql-attribute-refresh', 'method': 'PUT', 'path': f"/api/sql-attributes/{existing['sql_attributes'][name]}", 'forced': True,
                               'body': {'name': name, 'description': desc, 'expression': expr, 'term_id': term['id'], 'source': 'manual'}, 'name': name})
            else:
                writes.append({'kind': 'sql-attribute', 'skip': 'already present', 'name': name})
            continue
        writes.append({'kind': 'sql-attribute', 'method': 'POST', 'path': '/api/sql-attributes',
                       'validate': ('/api/sql-attributes/validate', {'expression': expr, 'term_id': term['id']}),
                       'body': {'name': name, 'description': desc, 'expression': expr, 'term_id': term['id'], 'source': 'manual'}, 'name': name,
                       'rollback': 'DELETE /api/sql-attributes/{id}'})
    for name, desc, sql in analyses:
        if name in existing['custom_analyses']:
            if name in refresh and existing['custom_analyses'][name]:
                writes.append({'kind': 'custom-analysis-refresh', 'method': 'PUT', 'path': f"/api/custom-analyses/{existing['custom_analyses'][name]}", 'forced': True,
                               'body': {'name': name, 'description': desc, 'sql': sql}, 'name': name})
            else:
                writes.append({'kind': 'custom-analysis', 'skip': 'already present', 'name': name})
            continue
        writes.append({'kind': 'custom-analysis', 'method': 'POST', 'path': '/api/custom-analyses',
                       'validate': ('/api/custom-analyses/validate', {'sql': sql}),
                       'body': {'name': name, 'description': desc, 'sql': sql}, 'name': name, 'rollback': 'DELETE /api/custom-analyses/{id}'})
    return writes


def summarize(writes):
    out = {}
    for w in writes:
        out.setdefault(w['kind'], {'planned': 0, 'skipped': 0})
        out[w['kind']]['skipped' if 'skip' in w else 'planned'] += 1
    return out


# ------------------------------------------------------------------ applying
def apply(dep, writes, log=print, flush=None):
    """Perform the planned writes in order (validate first where a validator exists); returns receipt entries and created ids.
    `flush(entries, created)` is called after every write so a partial apply is on record even if the process dies."""
    entries, created = [], {'sql_attributes': [], 'custom_analyses': []}
    tick = (lambda: flush(entries, created)) if flush else (lambda: None)
    for w in writes:
        if 'skip' in w:
            entries.append({'kind': w['kind'], 'name': w['name'], 'status': 'skipped', 'reason': w['skip']})
            continue
        if w.get('validate'):
            vpath, vbody = w['validate']
            status, text = dep.call('POST', vpath, vbody)
            entries.append({'kind': w['kind'] + '-validate', 'method': 'POST', 'path': vpath, 'status': status, 'name': w['name'], 'result': text[:300]})
            log(f"validate {w['kind']} {w['name']!r}: {status}")
            tick()
            if status is None or status >= 400:
                continue
        log(f"-> {w['method']} {w['path']} {w['name']}")  # printed before sending, so an interrupted run shows the write in flight
        status, text = dep.call(w['method'], w['path'], w['body'])
        try:
            data = json.loads(text)
        except ValueError:
            data = {}
        payload = data.get('data', data) if isinstance(data, dict) else {}
        new_id = payload.get('id') if isinstance(payload, dict) else None
        entry = {'kind': w['kind'], 'method': w['method'], 'path': w['path'], 'status': status, 'name': w['name']}
        if 'previous' in w:
            entry.update(previous=w['previous'], new=w['new'])
        if status is None:
            entry['status'] = 'error'
            entry['error'] = text
        elif status >= 400:
            entry['response'] = text[:400]
        elif new_id and w.get('rollback'):  # a creation; PATCH responses carry the existing id
            entry['id'] = new_id
            bucket = 'sql_attributes' if w['kind'] == 'sql-attribute' else 'custom_analyses'
            created[bucket].append({'id': new_id, 'name': w['name'], 'rollback': w['rollback'].format(id=new_id)})
        entries.append(entry)
        tick()
        log(f"{w['method']} {w['path']} -> {entry['status']} {w['name']}")
    return entries, created


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    ap.add_argument('--receipt', type=Path, required=True, help='where the receipt is written (dry run or applied)')
    ap.add_argument('--export-dir', type=Path, help='where the before/after exports are kept (default: beside the receipt)')
    ap.add_argument('--apply', action='store_true', help='perform the writes; without it the plan is printed and recorded as a dry run')
    ap.add_argument('--timeout', type=int, default=1500, help='seconds per request; a description update re-embeds through the catalog and the '
                    'backend retries for up to ~25 minutes when the embedding endpoint degrades')
    ap.add_argument('--force-path', action='append', default=[], metavar='PATH', help='re-patch this description path even if it already matches '
                    '(for a write that was in flight when a run was interrupted; repeatable)')
    ap.add_argument('--retry-from', type=Path, metavar='RECEIPT', help='with --retry-failed: read the failures from this receipt instead of the one at '
                    '--receipt (an earlier pass kept beside it); it is left in place')
    ap.add_argument('--retry-failed', action='store_true', help='re-patch every description the existing receipt recorded as failed, even if it '
                    'already matches (the server re-embeds it); the previous receipt is kept beside the new one')
    a = ap.parse_args()
    import yaml  # noqa: PLC0415  the kit's requirement; the agent never runs this file
    origin, token = origin_from_env(), os.environ.get('AUTO_ONTOLOGY_API_TOKEN', '')
    if not origin or not token:
        sys.exit('AUTO_ONTOLOGY_HOST and AUTO_ONTOLOGY_API_TOKEN must be set in the environment (set -a; . examples/cyber-exposure-triage/.env; set +a)')
    dep = Deployment(origin, token, a.timeout)
    export_dir = a.export_dir or a.receipt.parent
    export_dir.mkdir(parents=True, exist_ok=True)
    before_text = dep.export()
    (export_dir / 'ontology-export-before.yaml').write_text(before_text)
    export = yaml.safe_load(before_text)
    model = json.loads(a.model.read_text())
    force, refresh, previous_receipt = frozenset(a.force_path), frozenset(), None
    source = a.retry_from or a.receipt
    if a.retry_failed and source.exists():
        old = json.loads(source.read_text())
        force = force | frozenset(e['path'] for e in old.get('writes', []) if e.get('method') == 'PATCH'
                                  and (e.get('status') == 'error' or (isinstance(e.get('status'), int) and e['status'] >= 400)))
        refresh = frozenset(e['name'] for e in old.get('writes', []) if e.get('method') in ('POST', 'PUT') and not e['kind'].endswith('-validate')
                            and (e.get('status') == 'error' or (isinstance(e.get('status'), int) and e['status'] >= 400)))
        if a.retry_from:
            previous_receipt = a.retry_from
            if a.receipt.exists():
                a.receipt.rename(a.receipt.with_name(f"{a.receipt.stem}.{json.loads(a.receipt.read_text()).get('started_utc', 'previous').replace(':', '')}.json"))
        else:
            previous_receipt = a.receipt.with_name(f"{a.receipt.stem}.{old.get('started_utc', 'previous').replace(':', '')}.json")
            a.receipt.rename(previous_receipt)
        print(f'retrying {len(force)} failed description(s) and refreshing {len(refresh)} object(s) whose creation failed, from {previous_receipt}')
    writes = plan(export, model, force, refresh)
    summary = summarize(writes)
    for kind, counts in summary.items():
        print(f"{kind:20s} planned {counts['planned']:3d}  skipped {counts['skipped']:3d}")
    receipt = {'tool': 'load_definitions.py', 'deployment': origin, 'model': str(a.model), 'started_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
               'export_before_sha256': hashlib.sha256(before_text.encode()).hexdigest(), 'export_before': str(export_dir / 'ontology-export-before.yaml'),
               'applied': a.apply, 'summary': summary, 'retry_failed_from': str(previous_receipt) if previous_receipt else None, 'forced': len(force), 'refreshed': sorted(refresh),
               'rollback': 'delete the created ids; PATCH each term and column-attribute description back to its "previous" value; the before export is the full state'}
    if a.apply:
        a.receipt.parent.mkdir(parents=True, exist_ok=True)

        def flush(entries, created):
            a.receipt.write_text(json.dumps({**receipt, 'writes': entries, 'created': created, 'in_progress': True}, indent=1) + '\n')

        entries, created = apply(dep, writes, flush=flush)
        after_text = dep.export()
        (export_dir / 'ontology-export-after.yaml').write_text(after_text)
        receipt.update(writes=entries, created=created, export_after_sha256=hashlib.sha256(after_text.encode()).hexdigest(),
                       export_after=str(export_dir / 'ontology-export-after.yaml'),
                       failures=[e for e in entries if e.get('status') == 'error' or (isinstance(e.get('status'), int) and e['status'] >= 400)])
        receipt['in_progress'] = False
    else:
        receipt['writes'] = [{k: v for k, v in w.items() if k not in ('body', 'validate')} | {'status': 'dry-run'} for w in writes]
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(receipt, indent=1) + '\n')
    print(f"wrote {a.receipt}  applied={a.apply}" + (f"  failures={len(receipt['failures'])}" if a.apply else ''))
    return 1 if a.apply and receipt['failures'] else 0


if __name__ == '__main__':
    sys.exit(main())
