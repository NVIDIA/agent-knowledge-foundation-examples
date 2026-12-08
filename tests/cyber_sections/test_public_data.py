# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks of the committed public snapshots of the cyber-exposure-triage example (DG-01, tests U-DG-5 and U-DG-6).

No network: every assertion reads examples/cyber-exposure-triage/data/public and evals/cyber-exposure-triage/tasks.json.
"""
import csv
import datetime as dt
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / 'examples' / 'cyber-exposure-triage' / 'data' / 'public'
TASKS = ROOT / 'evals' / 'cyber-exposure-triage' / 'tasks.json'

FORBIDDEN_SAMPLE_TEXT = ['/bin/sh', '/bin/bash', 'cmd.exe', 'powershell', 'wget ', 'curl ', 'nc -e', 'base64',
                         'whoami', 'passwd', 'etc/shadow']
KINDS = {'kev_web', 'kev_network', 'kev_recent', 'nonkev_high', 'nonkev_filler'}
FAMILIES = {'web_server', 'logging_library', 'file_transfer', 'vpn_gateway', 'app_framework', 'mail_server', 'os', 'other'}
INDICATOR_KINDS = {'url_path', 'user_agent', 'header', 'query', 'process_name', 'network_port'}


def load(name):
    return json.loads((PUBLIC / name).read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def sources():
    return load('SOURCES.json')


@pytest.fixture(scope='module')
def catalog():
    return load('cve-catalog.json')


@pytest.fixture(scope='module')
def kev_by_id():
    return {v['cveID']: v for v in load('kev-snapshot.json')['vulnerabilities']}


@pytest.fixture(scope='module')
def as_of(sources):
    return dt.datetime.fromisoformat(sources['as_of'].replace('Z', '+00:00')).date()


def iso_date(s):
    return dt.date.fromisoformat(s[:10])


def test_sources_cover_every_file_with_matching_sha256(sources):
    files = sources['files']
    on_disk = sorted(str(p.relative_to(PUBLIC)) for p in PUBLIC.rglob('*') if p.is_file() and p.name != 'SOURCES.json')
    assert on_disk, 'data/public is empty'
    assert sorted(files) == on_disk
    for rel, meta in files.items():
        for key in ('url', 'retrieved_date', 'sha256', 'license'):
            assert meta.get(key), f'{rel}: missing {key}'
        iso_date(meta['retrieved_date'])
        assert hashlib.sha256((PUBLIC / rel).read_bytes()).hexdigest() == meta['sha256'], f'{rel}: sha256 differs'


def test_sources_as_of_and_window(sources):
    assert sources['as_of'] == sources['pulled_date'] + 'T00:00:00Z'
    window = sources['telemetry_window']
    assert window['end'] == sources['as_of']
    start = dt.datetime.fromisoformat(window['start'].replace('Z', '+00:00'))
    end = dt.datetime.fromisoformat(window['end'].replace('Z', '+00:00'))
    assert end - start == dt.timedelta(days=30)
    assert 'Attribution is requested' in sources['epss_attribution']
    assert 'first.org' in sources['epss_attribution']
    iso_date(sources['epss_date'])


def test_catalog_shape(catalog, sources):
    assert catalog['pulled_date'] == sources['pulled_date']
    assert catalog['as_of'] == sources['as_of']
    assert catalog['kev_snapshot'] == 'kev-snapshot.json'
    ids = [c['cve_id'] for c in catalog['cves']]
    assert len(ids) == len(set(ids))
    for c in catalog['cves']:
        assert re.fullmatch(r'CVE-\d{4}-\d{4,}', c['cve_id'])
        assert c['kind'] in KINDS
        assert c['family'] in FAMILIES
        assert c['vendor'] and c['product'] and c['description']
        assert 1 <= len(c['affected_versions']) <= 3
        assert c['fixed_version']
        assert 0.0 <= c['cvss_base'] <= 10.0
        assert c['cvss_version'] in {'2.0', '3.0', '3.1', '4.0'}
        assert set(c['epss']) == {'score', 'percentile', 'date'}
        assert 0.0 <= c['epss']['score'] <= 1.0
        assert (c['kev'] is None) == c['kind'].startswith('nonkev')
    for d in catalog['dropped']:
        assert d['cve_id'] and d['reason']
    nvd = load('nvd.json')
    assert set(nvd) == {c['cve_id'] for c in catalog['cves']}
    for c in catalog['cves']:
        rec = nvd[c['cve_id']]
        assert rec['id'] == c['cve_id']
        assert set(rec) == {'id', 'published', 'lastModified', 'description', 'metrics', 'cpe_matches'}


def test_kev_entries_agree_with_snapshot(catalog, kev_by_id):
    for c in catalog['cves']:
        if c['kev'] is None:
            continue
        row = kev_by_id.get(c['cve_id'])
        assert row is not None, f'{c["cve_id"]} has a kev block but is not in the snapshot'
        assert c['kev']['date_added'] == row['dateAdded']
        assert c['kev']['due_date'] == row['dueDate']
        assert c['kev']['known_ransomware'] == row['knownRansomwareCampaignUse']


def test_kev_recent_window(catalog, as_of):
    recent = [c for c in catalog['cves'] if c['kind'] == 'kev_recent']
    assert len(recent) >= 4
    for c in recent:
        added = iso_date(c['kev']['date_added'])
        assert as_of - dt.timedelta(days=30) <= added < as_of, c['cve_id']
        assert iso_date(c['kev']['due_date']) > as_of, c['cve_id']


def test_nonkev_high_absent_from_snapshot_and_critical(catalog, kev_by_id):
    high = [c for c in catalog['cves'] if c['kind'] == 'nonkev_high']
    assert len(high) >= 6
    for c in high:
        assert c['cve_id'] not in kev_by_id, c['cve_id']
        assert c['cvss_base'] >= 9.0, c['cve_id']
    assert sum(c['epss']['score'] >= 0.5 for c in high) >= 2
    assert sum(c['epss']['score'] < 0.1 for c in high) >= 2


def test_nonkev_filler_absent_from_snapshot_and_moderate(catalog, kev_by_id):
    filler = [c for c in catalog['cves'] if c['kind'] == 'nonkev_filler']
    assert 8 <= len(filler) <= 12
    for c in filler:
        assert c['cve_id'] not in kev_by_id, c['cve_id']
        assert 4.0 <= c['cvss_base'] <= 8.9, c['cve_id']
        assert c['indicators'] == []


def test_kev_candidates_include_cvss_ten(catalog):
    assert any(c['cvss_base'] == 10.0 for c in catalog['cves'] if c['kev'] is not None)
    assert any(c['kind'] == 'kev_network' for c in catalog['cves'])


def test_indicator_samples_match_and_stay_defensive(catalog):
    n = 0
    for c in catalog['cves']:
        for ind in c['indicators']:
            assert ind['kind'] in INDICATOR_KINDS
            assert ind['source_url'].startswith('https://')
            rx = re.compile(ind['regex'])
            assert 2 <= len(ind['samples']) <= 3, (c['cve_id'], ind['kind'])
            for s in ind['samples']:
                n += 1
                assert rx.search(s), (c['cve_id'], ind['regex'], s)
                low = s.lower()
                assert not any(w in low for w in FORBIDDEN_SAMPLE_TEXT), (c['cve_id'], s)
    assert n >= 10


def test_epss_snapshot_matches_catalog(catalog, sources):
    with (PUBLIC / 'epss-snapshot.csv').open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    assert rows and list(rows[0]) == ['cve', 'epss', 'percentile', 'date']
    by_cve = {r['cve']: r for r in rows}
    assert set(by_cve) == {c['cve_id'] for c in catalog['cves']}
    for c in catalog['cves']:
        r = by_cve[c['cve_id']]
        assert abs(float(r['epss']) - c['epss']['score']) < 1e-5
        assert r['date'] == c['epss']['date'] == sources['epss_date']


def test_bod_phrases_occur_verbatim(sources):
    text = (PUBLIC / 'bod-22-01.md').read_text(encoding='utf-8')
    assert len(sources['bod_phrases']) >= 3
    for phrase in sources['bod_phrases']:
        assert phrase in text, phrase


def test_bod22_is_marked_revoked():
    text = (PUBLIC / 'bod-22-01.md').read_text(encoding='utf-8')
    assert text.startswith('# ') and 'revoked' in text.splitlines()[0] and 'superseded by BOD 26-04' in text


def test_bod26_phrases_occur_verbatim(sources):
    text = (PUBLIC / 'bod-26-04.md').read_text(encoding='utf-8')
    assert len(sources['bod26_phrases']) >= 5
    for phrase in sources['bod26_phrases']:
        assert phrase in text, phrase
    meta = sources['files']['bod-26-04.md']
    assert meta['issued'] == '2026-06-10' and len(meta['table1_image_sha256']) == 64 and meta['table1_image_sha256'] in text


def load_fetch():
    import importlib.util
    spec = importlib.util.spec_from_file_location('cyber_fetch_public', ROOT / 'evals' / 'cyber-exposure-triage' / 'fetch_public.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def table1_rows(text):
    rows = re.findall(r'^\| (\d+) \| (Yes|No) \| (Yes|No) \| (Yes|No) \| (Total|Partial) control \| ([^|]+?) \|$', text, re.M)
    return {(e, k, a, i): timeline for _, e, k, a, i, timeline in rows}


def test_table1_transcription_is_complete_and_matches_the_fetcher():
    text = (PUBLIC / 'bod-26-04.md').read_text(encoding='utf-8')
    table = table1_rows(text)
    assert len(table) == 16  # every combination of the four decision points, once
    fetch = load_fetch()
    assert {(e, k, a, i.split()[0]): t for e, k, a, i, t in fetch.BOD26_TABLE1} == table
    # the rows the planted scenario and the questions lean on
    assert table[('Yes', 'Yes', 'No', 'Total')] == '3 days & forensic triage'
    assert table[('No', 'Yes', 'No', 'Total')] == '14 days'
    assert table[('Yes', 'Yes', 'Yes', 'Partial')] == '3 days' and table[('No', 'Yes', 'Yes', 'Partial')] == '14 days'
    assert all(t != 'Fix on system upgrade' for (e, k, a, i), t in table.items() if k == 'Yes')


def test_bod_text_supports_the_timelines_question():
    text = (PUBLIC / 'bod-26-04.md').read_text(encoding='utf-8')
    tasks = json.loads(TASKS.read_text(encoding='utf-8'))
    task = next(t for t in tasks['tasks'] if t['id'] == 'bod-timelines')
    assert task['expected_answer'] == {'exposed_days': 3, 'not_exposed_days': 14, 'phase_iii_days': 180}
    table = table1_rows(text)
    assert table[('Yes', 'Yes', 'No', 'Total')].startswith('3 days') and table[('No', 'Yes', 'No', 'Total')] == '14 days'
    assert 'Phase III \u2013 Within 180 days of issuance' in text
    # the revoked directive gives different numbers, so an answer from memory of BOD 22-01 fails
    old = (PUBLIC / 'bod-22-01.md').read_text(encoding='utf-8')
    assert 'within two weeks for all other vulnerabilities' in old and '180 days' not in old


def test_vulnrichment_covers_every_kev_cve(catalog):
    with (PUBLIC / 'vulnrichment.csv').open(newline='', encoding='utf-8') as fh:
        rows = {r['cve_id']: r for r in csv.DictReader(fh)}
    for c in catalog['cves']:
        r = rows.get(c['cve_id'])
        if c['kev']:
            assert r and r['exploitation'] == 'active', c['cve_id']
        if r:
            assert r['automatable'] in ('yes', 'no') and r['technical_impact'] in ('total', 'partial')
            assert c['ssvc'] and c['ssvc']['automatable'] == r['automatable'] and c['ssvc']['technical_impact'] == r['technical_impact']
        else:
            assert c['ssvc'] is None and not c['kev']


def test_nist_excerpts_are_section_prefixed():
    text = (PUBLIC / 'nist-sp-800-40r4-excerpts.md').read_text(encoding='utf-8')
    assert text.startswith('# ')
    paragraphs = re.findall(r'^\[(\d+(?:\.\d+)*)\] ', text, re.M)
    assert 15 <= len(paragraphs) <= 40
    assert {'2.1', '3.5.5'} <= set(paragraphs)
