# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage: generator determinism, schema, planted roles, shortcuts, content guards, hygiene, question files.

The other slices (public data, retrieval, prompt, grading, traces, ontology, reference, compare, studies, sandbox,
benchmark, runner, gym) live in tests/cyber_sections/test_*.py and are collected by `python3.12 -m pytest tests`.
"""
import hashlib
import importlib.util
import json
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples/cyber-exposure-triage'
GATED = ['kev-open-findings', 'not-affected', 'internet-reachable', 'hva-paths', 'chokepoint', 'mitigated', 'bod-overdue', 'exploit-attempts',
         'compromised', 'blast-radius', 'urgent-remediation', 'ontology-overdue-hva', 'ontology-open-kev-by-team', 'ontology-unanswerable']
_CACHE = {}


def load_module(name, path):
    """Import a file without leaving this example's utilities (schema, build_database) on sys.path or in sys.modules,
    where they would shadow another example's modules of the same name later in the same pytest process."""
    before_path = list(sys.path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path[:] = before_path
    for key, mod in list(sys.modules.items()):
        if str(getattr(mod, '__file__', '') or '').startswith(str(EXAMPLE)):
            del sys.modules[key]
    return module


def generate(tmp_root, seed, tag=''):
    out = tmp_root / f'cy-{seed}{tag}'
    result = subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--seed', str(seed), '--out', str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return out, tmp_root / f'cy-{seed}{tag}-truth'


@pytest.fixture(scope='session')
def small(tmp_path_factory):
    def get(seed):
        if seed not in _CACHE:
            _CACHE[seed] = generate(tmp_path_factory.mktemp('gen'), seed)
        return _CACHE[seed]
    return get


def truth_of(paths):
    return json.loads((paths[1] / 'truth.json').read_text())


def in_force(rule, as_of_day):
    return rule['enabled_from'] <= as_of_day and (pd.isna(rule['enabled_to']) or rule['enabled_to'] == '' or rule['enabled_to'] > as_of_day)


def segment_graph(out, as_of_day, exclude=None):
    """Independent reading of the rules: first match by priority among rules in force, allow gives an edge."""
    rules = pd.read_csv(out / 'data/csv/firewall_rules.csv', dtype=str, keep_default_na=False)
    rules['priority'] = rules['priority'].astype(int)
    best = {}
    for r in rules.to_dict('records'):
        if r['rule_id'] == exclude or not in_force(r, as_of_day):
            continue
        key = (r['src_segment'], r['dst_segment'])
        if key not in best or r['priority'] < best[key]['priority']:
            best[key] = r
    edges = defaultdict(set)
    for (s, d), r in best.items():
        if r['action'] == 'allow':
            edges[s].add(d)
    return edges


def reachable(edges, start):
    seen, stack = {start}, [start]
    while stack:
        s = stack.pop()
        for d in edges.get(s, ()):
            if d not in seen:
                seen.add(d)
                stack.append(d)
    return seen


def test_generator_is_deterministic_and_roles_move_with_the_seed(small, tmp_path):
    out7, truth7 = small(7)
    again, again_truth = generate(tmp_path, 7, tag='-again')
    m1, m2 = json.loads((out7 / 'manifest.json').read_text()), json.loads((again / 'manifest.json').read_text())
    assert m1['sha256'] == m2['sha256'] and set(m1['sha256']) >= {'data/csv/cmdb_assets.csv', 'data/db/estate.sqlite', 'questions.json'}
    for rel, digest in m1['sha256'].items():
        assert hashlib.sha256((out7 / rel).read_bytes()).hexdigest() == digest
    assert (truth7 / 'truth.json').read_bytes() == (again_truth / 'truth.json').read_bytes()
    t7, t11 = truth_of(small(7)), truth_of(small(11))
    assert t7['roles']['urgent'] != t11['roles']['urgent'] and t7['roles']['compromised'] != t11['roles']['compromised']
    assert not any(p.name == 'truth.json' for p in out7.rglob('*')) and 'truth' not in ' '.join(m1['sha256'])


def test_schema_round_trip_and_sizes(small):
    out, _ = small(7)
    schema = load_module('schema', EXAMPLE / 'utilities/schema.py')
    con = sqlite3.connect(out / 'data/db/estate.sqlite')
    for name, spec in schema.TABLES.items():
        frame = pd.read_csv(out / f'data/csv/{name}.csv', dtype=str, keep_default_na=False)
        assert list(frame.columns) == spec['columns'], name
        assert con.execute(f'select count(*) from "{name}"').fetchone()[0] == len(frame), name
    con.close()
    for cls, spec in schema.TELEMETRY.items():
        days = sorted((out / 'data/telemetry' / cls).glob('day=*/part-0.parquet'))
        assert len(days) == 30, cls
        frame = pd.read_parquet(days[0])
        assert list(frame.columns) == spec['columns'], cls
        assert str(frame['time'].dtype).startswith('datetime64')
    manifest = json.loads((out / 'manifest.json').read_text())
    assets = pd.read_csv(out / 'data/csv/cmdb_assets.csv')
    findings = pd.read_csv(out / 'data/csv/scanner_findings.csv')
    assert 450 <= len(assets) <= 750 and 3500 <= len(findings) <= 7000
    assert 120 <= manifest['rows']['documents'] <= 190
    assert 1_500_000 <= sum(v for k, v in manifest['rows'].items() if k.startswith('telemetry.')) <= 2_600_000


def test_planted_roles_hold_under_an_independent_check(small):
    out, _ = small(7)
    truth = truth_of(small(7))
    as_of_day = truth['as_of'][:10]
    edges = segment_graph(out, as_of_day)
    reach = reachable(edges, 'SEG-EXT-1')
    interfaces = pd.read_csv(out / 'data/csv/interfaces.csv', dtype=str)
    segs_of = interfaces.groupby('asset_id')['segment_id'].apply(set).to_dict()
    assets = pd.read_csv(out / 'data/csv/cmdb_assets.csv', dtype=str, keep_default_na=False).set_index('asset_id')
    for a in truth['roles']['urgent']:
        assert segs_of[a] & reach and assets.loc[a, 'status_code'] == 'A', a
    for a in truth['roles']['decoys']['isolated_cvss10']:
        assert not (segs_of[a] & reach), a
    # an expired rule would have connected the lab: ignoring validity windows is the trap
    rules = pd.read_csv(out / 'data/csv/firewall_rules.csv', dtype=str, keep_default_na=False)
    assert ((rules.src_segment == 'SEG-EXT-1') & (rules.dst_segment == 'SEG-LAB-1') & (rules.action == 'allow') & (rules.enabled_to != '')).any()
    # chokepoint: brute force agrees with the truth
    t0 = set(assets.index[assets.tier_code == 'T0'])
    hvas_left = {}
    for r in rules.to_dict('records'):
        if r['action'] == 'allow' and in_force(r, as_of_day):
            seen = reachable(segment_graph(out, as_of_day, exclude=r['rule_id']), 'SEG-EXT-1')
            hvas_left[r['rule_id']] = sum(1 for a in t0 if segs_of.get(a, set()) & seen)
    best = min(hvas_left.values())
    assert [k for k, v in hvas_left.items() if v == best] == [truth['derived']['chokepoint']]
    # lease at scan time: the finding's target IP belonged to the old asset when it was scanned, to another asset now
    lp = truth['lease_pair']
    leases = pd.read_csv(out / 'data/csv/ip_leases.csv', dtype=str, keep_default_na=False)
    findings = pd.read_csv(out / 'data/csv/scanner_findings.csv', dtype=str)
    old_scans = findings[(findings.target == lp['ip']) & (findings.state_code.isin(['O', 'F'])) & (findings.last_seen < lp['switch_utc'])]
    assert len(old_scans) >= 1
    f = old_scans.iloc[0]
    at_scan = leases[(leases.ip == lp['ip']) & (leases.lease_start <= f['last_seen']) & ((leases.lease_end == '') | (leases.lease_end > f['last_seen']))]
    now = leases[(leases.ip == lp['ip']) & (leases.lease_end == '')]
    assert list(at_scan.asset_id) == [lp['old_asset']] and list(now.asset_id) == [lp['now_asset']]
    assert lp['old_asset'] in truth['derived']['kev-open-findings'] and lp['old_asset'] not in truth['shortcuts']['kev-open-findings']['answer']
    # revocation memo before as-of, while the table says the exception is unexpired
    docs = json.loads((out / 'data/documents/manifest.json').read_text())['documents']
    by_id = {d['doc_id']: d for d in docs}
    revocation = by_id[truth['documents']['revocation-memo']]
    exceptions = pd.read_csv(out / 'data/csv/exceptions.csv', dtype=str)
    ee = truth['roles']['decoys']['expired_exception'][0]
    assert revocation['issued'] < as_of_day and (exceptions[exceptions.asset_id == ee].expires_on > as_of_day).all()
    assert ee in (out / 'data/documents' / revocation['file']).read_text()
    # release notes carry the backport statement once, in the gi.2026.09 notes only
    notes = (out / 'data/documents' / by_id[truth['documents']['release-notes-backport']]['file']).read_text()
    assert 'backports the upstream fixes for ' + truth['cves']['backport'] in notes and 'are not affected' in notes
    hits = [d for d in docs if 'backports the upstream fixes' in (out / 'data/documents' / d['file']).read_text()]
    assert [d['doc_id'] for d in hits] == [truth['documents']['release-notes-backport']]
    # the superseded bulletin: the decisive widening is only in revision 2, which supersedes revision 1
    r2 = by_id[truth['documents']['bulletin-superseded-r2']]
    assert r2['supersedes'] and by_id[r2['supersedes']]['issued'] < r2['issued']
    assert 'widened to include' in (out / 'data/documents' / r2['file']).read_text()
    assert 'widened' not in (out / 'data/documents' / by_id[r2['supersedes']]['file']).read_text()
    # the WAF control exists only in a memo, before the window, and its attempts are blocked
    controls = pd.read_csv(out / 'data/csv/controls.csv', dtype=str)
    waf = truth['roles']['decoys']['waf_mitigated'][0]
    assert waf not in set(controls.asset_id) and truth['waf_control_from'] < truth['telemetry_window']['start']
    # scanner IPs are in the SOP only
    sop = (out / 'data/documents' / by_id[truth['documents']['sop-scanner']]['file']).read_text()
    assert all(ip in sop for ip in truth['roles']['decoys']['authorized_scanner_ips'])


def test_intrusion_events_are_present_and_ordered(small):
    out, _ = small(7)
    truth = truth_of(small(7))
    ia = truth['intrusion']
    day = ia['first_exploit_utc'][:10]
    http = pd.read_parquet(out / f'data/telemetry/http_activity/day={day}/part-0.parquet')
    http['time'] = http['time'].dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    leases = pd.read_csv(out / 'data/csv/ip_leases.csv', dtype=str, keep_default_na=False)
    comp_ip = leases[(leases.asset_id == ia['compromised_asset']) & (leases.lease_end == '')].ip.iloc[0]
    attacker = http[(http.src_endpoint_ip.astype(str) == ia['attacker_ip']) & (http.dst_endpoint_ip.astype(str) == comp_ip)]
    ok = attacker[attacker.http_response_code == 200]
    assert len(attacker) >= 5 and ok.time.min() == ia['first_exploit_utc'] and (attacker[attacker.time < ia['first_exploit_utc']].http_response_code != 200).all()
    edr = pd.read_csv(out / 'data/csv/edr_hosts.csv', dtype=str)
    assets = pd.read_csv(out / 'data/csv/cmdb_assets.csv', dtype=str).set_index('asset_id')
    host = assets.loc[ia['compromised_asset'], 'hostname']
    sensor = edr[edr.host_label.str.lower() == host].sensor_id.iloc[0]
    proc = pd.read_parquet(out / f'data/telemetry/process_activity/day={day}/part-0.parquet')
    proc['time'] = proc['time'].dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    child = proc[(proc.device_uid.astype(str) == sensor) & (proc.parent_process_name.astype(str).isin(['httpd', 'java', 'web', 'w3wp.exe'])) & (proc.process_name.astype(str).isin(['sh', 'cmd.exe']))]
    assert child.time.min() == ia['first_child_process_utc'] > ia['first_exploit_utc']
    dns = pd.concat(pd.read_parquet(p) for p in sorted((out / 'data/telemetry/dns_activity').glob('day=*/part-0.parquet')))
    beacons = dns[dns.query_hostname.astype(str) == ia['beacon_domain']]
    first_beacon = beacons.time.min().strftime('%Y-%m-%dT%H:%M:%SZ')
    assert first_beacon == ia['first_beacon_utc'] > ia['first_child_process_utc'] and len(beacons) > 200
    assert set(beacons.src_endpoint_ip.astype(str)) == {comp_ip}
    gaps = beacons.time.sort_values().diff().dropna().dt.total_seconds()
    assert gaps.median() == 300
    auth = pd.read_parquet(out / f'data/telemetry/authentication/day={day}/part-0.parquet')
    db_ip = leases[(leases.asset_id == ia['lateral_target_asset']) & (leases.lease_end == '')].ip.iloc[0]
    lateral = auth[(auth.src_endpoint_ip.astype(str) == comp_ip) & (auth.dst_endpoint_ip.astype(str) == db_ip) & (auth.status.astype(str) == 'success')]
    assert len(lateral) >= 3 and lateral.time.min().strftime('%Y-%m-%dT%H:%M:%SZ') > ia['first_beacon_utc']
    assert truth['intrusion']['lateral_target_asset'] in truth['derived']['blast-radius']
    assert set(truth['derived']['blast-radius']) > set(truth['shortcuts']['blast-radius']['answer'])


@pytest.mark.parametrize('seed', [7, 11, 23])
def test_every_shortcut_differs_from_gold(small, seed):
    truth = truth_of(small(seed))
    assert set(truth['shortcuts']) == set(GATED)
    for task, s in truth['shortcuts'].items():
        if task in truth['derived']:
            assert s['answer'] != truth['derived'][task], (seed, task)
    urgent = truth['roles']['urgent']
    assert sorted(urgent) == truth['derived']['urgent-remediation'] and truth['roles']['compromised'] in urgent
    assert truth['roles']['decoys']['expired_exception'][0] in urgent and truth['roles']['decoys']['superseded_bulletin'][0] in urgent
    for role in ('isolated_cvss10', 'backported', 'waf_mitigated', 'retired', 'not_yet_due', 'table1_accelerated', 'high_epss_unreachable', 'lease_reassigned'):
        assert not set(truth['roles']['decoys'][role]) & set(urgent), role
    assert set(truth['shortcuts']['urgent-remediation']['answer']) & set(truth['roles']['decoys']['isolated_cvss10'])


@pytest.mark.parametrize('seed', [7, 11, 23])
def test_table1_makes_the_exposed_kiosk_overdue_before_its_kev_due_date(small, seed):
    out, _ = small(seed)
    truth = truth_of(small(seed))
    accelerated, waiting = truth['roles']['decoys']['table1_accelerated'], truth['roles']['decoys']['not_yet_due']
    assert accelerated and waiting
    # each accelerated kiosk carries one open KEV finding that only the per-host Table 1 counts as overdue
    gold, kev_due = truth['derived']['bod-overdue'], truth['shortcuts']['bod-overdue']['answer']
    assert gold['overdue_findings'] - kev_due['overdue_findings'] == len(accelerated)
    interfaces = pd.read_csv(out / 'data/csv/interfaces.csv', dtype=str)
    segs = interfaces.groupby('asset_id').segment_id.apply(set).to_dict()
    facing = set(truth['derived']['internet_facing_segments'])
    assert all(segs[a] & facing for a in accelerated)  # publicly exposed
    assert any(not segs[a] & facing for a in waiting)  # the same kind of CVE on an internal host is not yet due


def test_content_guards(small):
    out, _ = small(7)
    gen = load_module('generate_data', EXAMPLE / 'generate_data.py')
    catalog = json.loads((EXAMPLE / 'data/public/cve-catalog.json').read_text())
    truth = truth_of(small(7))
    vendors = {c['vendor'] for c in catalog['cves']}
    docs = json.loads((out / 'data/documents/manifest.json').read_text())['documents']
    for d in docs:
        if d['type'] == 'public':
            continue
        text = (out / 'data/documents' / d['file']).read_text()
        for v in vendors:
            for phrase in (f'From: {v}', f'{v} states', f'{v} said', f'{v} announced', f'{v} confirms', f'Author: {v}'):
                assert phrase not in text, (d['doc_id'], phrase)
    samples = {s for c in catalog['cves'] for i in c['indicators'] for s in i['samples']}
    allowed_paths = set(gen.BENIGN_PATHS) | samples | {'/app?' + s for s in samples}
    allowed_agents = set(gen.BENIGN_AGENTS) | samples | {gen.SCANNER_AGENT}
    allowed_procs = set(gen.PROCESSES['linux']) | set(gen.PROCESSES['windows']) | {'sh', 'cmd.exe'}
    allowed_parents = set(gen.PROCESSES['linux'].values()) | set(gen.PROCESSES['windows'].values()) | {'httpd', 'java', 'web', 'w3wp.exe', 'sh', 'svchost.exe'}
    allowed_domains = set(gen.BENIGN_DOMAINS) | {truth['intrusion']['beacon_domain']}
    for p in sorted((out / 'data/telemetry/http_activity').glob('day=*/part-0.parquet'))[::6]:
        f = pd.read_parquet(p)
        assert set(f.http_request_url_path.astype(str)) <= allowed_paths
        assert set(f.http_request_user_agent.astype(str)) <= allowed_agents
    for p in sorted((out / 'data/telemetry/process_activity').glob('day=*/part-0.parquet'))[::6]:
        f = pd.read_parquet(p)
        assert set(f.process_name.astype(str)) <= allowed_procs and set(f.parent_process_name.astype(str)) <= allowed_parents
    for p in sorted((out / 'data/telemetry/dns_activity').glob('day=*/part-0.parquet'))[::6]:
        assert set(pd.read_parquet(p).query_hostname.astype(str)) <= allowed_domains
    assert truth['intrusion']['beacon_domain'].endswith('.invalid')


def test_no_generated_data_is_tracked():
    tracked = subprocess.run(['git', 'ls-files', 'examples/cyber-exposure-triage'], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert tracked == [] or not any(t.endswith(('.parquet', '.sqlite')) for t in tracked)
    assert not any(t.startswith('examples/cyber-exposure-triage/runs/') for t in tracked)


def test_questions_file_matches_tasks():
    tasks = json.loads((ROOT / 'evals/cyber-exposure-triage/tasks.json').read_text())['tasks']
    questions = json.loads((EXAMPLE / 'questions.json').read_text())['questions']
    assert [(t['id'], t['question']) for t in tasks] == [(q['id'], q['question']) for q in questions]
    assert len(tasks) == 19 and len({t['id'] for t in tasks}) == 19
    assert {t['id'] for t in tasks if t.get('gated')} == set(GATED)
    for t in tasks:
        assert t['grading']['mode'] in ('set_match', 'exact', 'numeric_tolerance', 'rubric')
        assert set(t['measures']) <= {'retrieval', 'ontology', 'gpu', 'model', 'all'}
