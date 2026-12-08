# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage: the additive definitions loader for Auto Ontology (planning and applying, no network)."""
import importlib.util
import json
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KIT = ROOT / 'evals/cyber-exposure-triage'
MODEL = json.loads((ROOT / 'examples/cyber-exposure-triage/ontology/semantic-model.json').read_text())


@pytest.fixture(scope='module')
def loader():
    spec = importlib.util.spec_from_file_location('load_definitions', KIT / 'load_definitions.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_export(loaded=False):
    """A deployment export shaped like Auto Ontology's: one table per model table, a term representing each, a column
    attribute per model attribute (plus an extra column with no attribute). With loaded=True the descriptions already
    hold the composed text and the SQL attributes and analyses exist by name."""
    tables, terms = [], []
    model_cols = {}
    for t in MODEL['terms']:
        model_cols.setdefault(t['table'], set()).update((t.get('attributes') or {}).keys())
    for table, cols in model_cols.items():
        tid = str(uuid.uuid4())
        columns = [{'id': str(uuid.uuid4()), 'name': c, 'description': f'generated text for {c}', 'type': 'TEXT'} for c in sorted(cols)]
        columns.append({'id': str(uuid.uuid4()), 'name': 'zz_extra', 'description': '', 'type': 'TEXT'})
        tables.append({'id': tid, 'name': table, 'description': '', 'pk': [], 'type': 'table', 'columns': columns})
        terms.append({'id': str(uuid.uuid4()), 'name': table.replace('_', ' ').title(), 'description': '', 'represents': [tid],
                      'columns_attributes': [{'id': str(uuid.uuid4()), 'name': c['name'].title(), 'description': c['description'], 'column_id': c['id']}
                                             for c in columns if c['name'] != 'zz_extra']})
    export = {'data_layer': {'databases': [{'id': 'db', 'dialect': 'sqlite', 'schemas': [{'id': 's', 'name': 'main', 'tables': tables}]}],
                             'foreign_keys': [], 'joins': []},
              'semantic_layer': {'terms': terms, 'semantic_fks': [], 'sql_attributes': {'manual': []}, 'custom_analyses': []}, 'zones': []}
    return export


def test_plan_covers_terms_columns_sql_attributes_and_measures(loader):
    writes = loader.plan(synthetic_export(), MODEL)
    s = loader.summarize(writes)
    tables = {t['table'] for t in MODEL['terms']}
    attributes = len({(t['table'], c) for t in MODEL['terms'] for c in (t.get('attributes') or {})})  # terms sharing a table share columns
    assert s['term-description']['planned'] == len(tables) and s['term-description']['skipped'] == 0
    assert s['column-description']['planned'] == attributes
    assert s['sql-attribute']['planned'] == 4, 'two definitions without an as-of parameter plus the two SOP filters, as the live check loaded'
    assert s['custom-analysis']['planned'] == len(MODEL['measures']) == 3
    names = {w['name'] for w in writes if w['kind'] == 'sql-attribute'}
    assert {'Open finding (filter)', 'KEV finding (filter)'} <= names
    term_write = next(w for w in writes if w['kind'] == 'term-description' and 'cmdb_assets' in w['path'] or w['name'] == 'Cmdb Assets')
    assert 'Relationship:' in term_write['new'] and 'Source: SOP-SEC-003' in term_write['new']
    for w in writes:
        if 'validate' in w:
            assert w['validate'][0].endswith('/validate') and ('expression' in w['validate'][1] or 'sql' in w['validate'][1])


def test_plan_is_idempotent_on_a_loaded_deployment(loader):
    export = synthetic_export()
    first = loader.plan(export, MODEL)
    # replay the planned descriptions and creations into the export, as the deployment would hold them afterwards
    by_path = {w['path']: w for w in first if 'body' in w}
    for term in export['semantic_layer']['terms']:
        w = by_path.get(f"/api/terms/{term['id']}")
        if w:
            term['description'] = w['new']
        for attr in term['columns_attributes']:
            w = by_path.get(f"/api/terms/{term['id']}/column-attributes/{attr['id']}")
            if w:
                attr['description'] = w['new']
    export['semantic_layer']['sql_attributes']['manual'] = [{'id': 'x', 'name': w['name']} for w in first if w['kind'] == 'sql-attribute' and 'body' in w]
    export['semantic_layer']['custom_analyses'] = [{'id': 'y', 'name': w['name']} for w in first if w['kind'] == 'custom-analysis' and 'body' in w]
    second = loader.plan(export, MODEL)
    assert all('skip' in w for w in second), [w for w in second if 'skip' not in w][:3]


class FakeDeployment:
    def __init__(self):
        self.calls = []

    def call(self, method, path, body=None, accept=None):
        self.calls.append((method, path, body))
        if path.endswith('/validate'):
            return 200, json.dumps({'data': {'valid': True}})
        if method == 'POST':
            return 201, json.dumps({'data': {'id': f'id-{len(self.calls)}'}})
        return 200, json.dumps({'data': {'id': path.rsplit('/', 1)[-1]}})


def test_apply_validates_first_and_records_ids_without_the_token(loader):
    dep = FakeDeployment()
    writes = loader.plan(synthetic_export(), MODEL)
    entries, created = loader.apply(dep, writes, log=lambda *a, **k: None)
    posts = [c for c in dep.calls if c[0] == 'POST' and not c[1].endswith('/validate')]
    validates = [c for c in dep.calls if c[1].endswith('/validate')]
    assert len(validates) == len(posts) == 7
    assert dep.calls.index(validates[0]) < dep.calls.index(posts[0]), 'validation precedes creation'
    assert len(created['sql_attributes']) == 4 and len(created['custom_analyses']) == 3
    assert all(c['rollback'].startswith('DELETE /api/') and c['id'] in c['rollback'] for c in created['sql_attributes'] + created['custom_analyses'])
    patched = [e for e in entries if e.get('method') == 'PATCH']
    assert patched and all('previous' in e and 'new' in e for e in patched)
    assert 'x-api-key' not in json.dumps(entries) and 'token' not in json.dumps(entries).lower()


def test_plan_forces_failed_paths_so_the_server_re_embeds_them(loader):
    """A failed description update can leave the text saved and the embedding row deleted; --retry-failed re-patches it."""
    export = synthetic_export()
    first = loader.plan(export, MODEL)
    failed = next(w for w in first if w['kind'] == 'column-description' and 'body' in w)
    for term in export['semantic_layer']['terms']:
        for attr in term['columns_attributes']:
            if f"/api/terms/{term['id']}/column-attributes/{attr['id']}" == failed['path']:
                attr['description'] = failed['new']  # saved on the server despite the 500
    plain = loader.plan(export, MODEL)
    assert next(w for w in plain if w['name'] == failed['name']).get('skip') == 'already loaded'
    forced = loader.plan(export, MODEL, frozenset([failed['path']]))
    w = next(w for w in forced if w['name'] == failed['name'])
    assert w.get('forced') and w['method'] == 'PATCH' and w['previous'] == w['new']
    assert sum(1 for w in forced if w.get('forced')) == 1


def test_retry_refreshes_objects_whose_creation_failed_after_saving(loader):
    """A 500 on POST can come after the object is saved (the embedding step); the retry PUTs it so the server re-embeds it."""
    export = synthetic_export()
    export['semantic_layer']['sql_attributes']['manual'] = [{'id': 'sa-1', 'name': 'Open finding (filter)'}]
    export['semantic_layer']['custom_analyses'] = [{'id': 'ca-1', 'name': 'Overdue KEV findings'}]
    plain = loader.plan(export, MODEL)
    assert {w['name']: w.get('skip') for w in plain if w['kind'] in ('sql-attribute', 'custom-analysis') and 'skip' in w} == {
        'Open finding (filter)': 'already present', 'Overdue KEV findings': 'already present'}
    writes = loader.plan(export, MODEL, refresh=frozenset(['Open finding (filter)', 'Overdue KEV findings']))
    puts = [w for w in writes if w.get('method') == 'PUT']
    assert [(w['kind'], w['path']) for w in puts] == [('sql-attribute-refresh', '/api/sql-attributes/sa-1'), ('custom-analysis-refresh', '/api/custom-analyses/ca-1')]
    assert puts[0]['body']['expression'] and puts[0]['body']['term_id'] and puts[1]['body']['sql']
    assert all(w.get('forced') and 'rollback' not in w for w in puts)
    dep = FakeDeployment()
    entries, created = loader.apply(dep, writes, log=lambda *a, **k: None)
    made = {c['name'] for c in created['sql_attributes'] + created['custom_analyses']}
    assert not made & {'Open finding (filter)', 'Overdue KEV findings'}, 'a refresh creates nothing'
    assert len(made) == 5, 'the objects still absent are created as before'
    assert sum(1 for c in dep.calls if c[0] == 'PUT') == 2
