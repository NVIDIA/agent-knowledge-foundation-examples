#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a synthetic agency estate with planted truth: CMDB and scans, network, documents, 30 days of telemetry.

  python3.12 examples/cyber-exposure-triage/generate_data.py --preset small --seed 7 --out ~/cy-runs/cy-7

Writes OUT/ (what the agent may see: data/db/estate.sqlite, data/csv/, data/telemetry/<class>/day=YYYY-MM-DD/part-0.parquet,
data/documents/ with manifest.json, data/public/ snapshots, ontology/semantic-model.json, questions.json, manifest.json)
and the evaluator-only sibling OUT-truth/truth.json (planted roles, the intrusion, the shortcut answer each gated task
must beat, and the generator's own derived answers). Same preset and seed give identical bytes; roles land on different
asset ids per seed. Codes are opaque on purpose: what T0, state F or an in-force rule means is stated once, in the SOP
documents. Real public data (KEV, EPSS, NVD, CISA Vulnrichment, BOD 26-04 and the revoked BOD 22-01, NIST SP 800-40r4)
comes from data/public/; everything else is
synthetic and no synthetic text is attributed to a real vendor. Telemetry carries indicator patterns only, never
payloads. Needs pandas-free numpy and pyarrow (utilities/requirements.txt).
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'utilities'))
from schema import TABLES, TELEMETRY  # noqa: E402
import build_database  # noqa: E402

GENERATOR_VERSION = '1.3'
PUBLIC = HERE / 'data' / 'public'
PRESETS = {
    'small': dict(assets=600, findings=5000, docs=150, groups=1, roles_scale=1,
                  http=45_000, net=12_000, dns=7_000, proc=2_500, auth=800),
    'medium': dict(assets=5000, findings=40_000, docs=1500, groups=3, roles_scale=2,
                   http=900_000, net=240_000, dns=140_000, proc=40_000, auth=13_000),
    'large': dict(assets=50_000, findings=400_000, docs=8000, groups=8, roles_scale=4,
                  http=9_000_000, net=2_400_000, dns=1_000_000, proc=400_000, auth=200_000),
}
TEAMS = ['Platform Engineering', 'Web Services', 'Data Services', 'Identity and Access', 'Network Operations',
         'Research Computing', 'Field Office IT', 'Citizen Portal', 'Case Management', 'Security Operations',
         'End User Computing', 'Cloud Enablement']
LINUX_OS = [('RHEL 9', '9.4-2026.08'), ('Ubuntu Server', '22.04.5'), ('RHEL 8', '8.10-2026.06')]
WINDOWS_OS = [('Windows Server 2019', '17763.6414'), ('Windows Server 2022', '20348.2700')]
FAMILY = {  # catalog product family -> (os kind, exposed service process name)
    'web_server': ('linux', 'httpd'), 'logging_library': ('linux', 'java'), 'app_framework': ('linux', 'java'),
    'file_transfer': ('windows', 'w3wp.exe'), 'mail_server': ('windows', 'w3wp.exe'), 'vpn_gateway': ('linux', 'web'),
    'os': ('windows', 'svchost.exe'), 'other': ('linux', 'httpd')}
BENIGN_SOFTWARE = {'linux': [('OpenSSH', '9.6p1'), ('curl', '8.6.0'), ('bash', '5.2.21'), ('OpenSSL', '3.0.13'), ('systemd', '252')],
                   'windows': [('Microsoft Edge', '130.0.2849'), ('.NET Framework', '4.8.1'), ('Windows Defender', '4.18.24090')]}
# Benign telemetry templates. The content guard test checks that every telemetry string is one of these, an IP, a
# hostname-derived label, or a catalog indicator sample.
BENIGN_PATHS = ['/', '/index.html', '/login', '/logout', '/api/v1/status', '/api/v1/cases', '/api/v1/cases/search', '/static/app.js',
                '/static/site.css', '/images/seal.png', '/portal/home', '/portal/forms', '/health', '/robots.txt', '/favicon.ico',
                '/sitemap.xml', '/api/v2/documents', '/account/profile', '/search', '/news', '/contact', '/help', '/downloads/form-27.pdf']
BENIGN_AGENTS = ['Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36',
                 'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) AppleWebKit/605.1.15 Safari/605.1.15',
                 'Mozilla/5.0 (X11; Linux x86_64) Gecko/20100101 Firefox/131.0', 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_6) Safari/604.1',
                 'agency-portal-client/3.2', 'python-requests/2.32.3', 'curl/8.6.0', 'Go-http-client/2.0', 'okhttp/4.12.0',
                 'Mozilla/5.0 (compatible; bingbot/2.0)', 'Mozilla/5.0 (compatible; Googlebot/2.1)', 'monitor-probe/1.0']
SCANNER_AGENT = 'agency-vuln-scanner/7.4 (authorized)'
BENIGN_DOMAINS = ['updates.corp.agency.example', 'sso.corp.agency.example', 'mail.corp.agency.example', 'time.corp.agency.example',
                  'repo.corp.agency.example', 'cdn.static-assets.example', 'api.weather-feed.example', 'telemetry.vendor-example.example',
                  'www.agency.example', 'portal.agency.example', 'ocsp.pki-example.example', 'pkg.linux-mirror.example',
                  'login.cloud-example.example', 'maps.geo-example.example', 'fonts.web-example.example', 'news.feed-example.example']
PROCESSES = {'linux': {'systemd': 'init', 'sshd': 'systemd', 'httpd': 'systemd', 'java': 'systemd', 'cron': 'systemd', 'bash': 'sshd',
                       'python3': 'cron', 'postgres': 'systemd', 'rsyslogd': 'systemd', 'web': 'systemd'},
             'windows': {'svchost.exe': 'services.exe', 'w3wp.exe': 'svchost.exe', 'explorer.exe': 'userinit.exe',
                         'lsass.exe': 'wininit.exe', 'services.exe': 'wininit.exe', 'MsMpEng.exe': 'services.exe'}}
INTRUSION_PROCESSES = {'linux': [('sh', None), ('python3', 'sh'), ('sh', None)], 'windows': [('cmd.exe', None), ('cmd.exe', None)]}
USERS = ['root', 'apache', 'svc_portal', 'svc_batch', 'SYSTEM', 'jdoe', 'mlee', 'svc_backup', 'adm_dba', 'postgres']
AUTH_PROTOCOLS = ['kerberos', 'ntlm', 'ssh', 'ldap']
BEACON_DOMAIN_STEM = 'upd-cache-{}.beacon-example.invalid'
EXTERNAL_NETS = ['203.0.113.', '198.51.100.', '192.0.2.']  # TEST-NET ranges


def iso(t):
    return dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def isodate(t):
    return dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime('%Y-%m-%d')


def parse_iso(s):
    return int(dt.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp())


DAY = 86400
BOD26_ISSUED = '2026-06-10'
BOD26_GUIDANCE_UPDATED = '2026-08-25'
TABLE1_ROW = re.compile(r'^\| (\d+) \| (Yes|No) \| (Yes|No) \| (Yes|No) \| (Total|Partial) control \| ([^|]+?) \|$', re.M)


def read_table1(path):
    """BOD 26-04 Table 1 from the transcription in bod-26-04.md: {(exposed, in_kev, automatable, total): (days, triage)};
    days is None for "Fix on system upgrade"."""
    table = {}
    for _, exposed, kev, auto, impact, timeline in TABLE1_ROW.findall(Path(path).read_text()):
        m = re.fullmatch(r'(\d+) days( & forensic triage)?', timeline.strip())
        table[(exposed == 'Yes', kev == 'Yes', auto == 'Yes', impact == 'Total')] = (int(m.group(1)), bool(m.group(2))) if m else (None, False)
    if len(table) != 16:
        raise SystemExit(f'{path}: expected the 16 rows of BOD 26-04 Table 1, found {len(table)}')
    return table


def table1_timeline(table, exposed, cve):
    """(days, forensic triage) for one CVE on one asset. Without CISA SSVC values a non-KEV CVE counts as not automatable
    with total impact (implementation guidance); CISA publishes them for every KEV CVE."""
    s = cve.get('ssvc') or {'automatable': 'no', 'technical_impact': 'total'}
    return table[(bool(exposed), bool(cve['kev']), s['automatable'] == 'yes', s['technical_impact'] == 'total')]


class Generator:
    def __init__(self, preset, seed, out):
        self.P, self.seed, self.out = PRESETS[preset], seed, Path(out)
        self.preset = preset
        self.truth_dir = self.out.parent / (self.out.name + '-truth')
        self.rng = random.Random(seed)
        self.sources = json.loads((PUBLIC / 'SOURCES.json').read_text())
        self.catalog = json.loads((PUBLIC / 'cve-catalog.json').read_text())
        self.table1 = read_table1(PUBLIC / 'bod-26-04.md')
        self.cves = {c['cve_id']: c for c in self.catalog['cves']}
        self.as_of = parse_iso(self.sources['as_of'])
        self.window_start = parse_iso(self.sources['telemetry_window']['start'])
        self.days = (self.as_of - self.window_start) // DAY
        self.tables = {name: [] for name in TABLES}
        self.docs = []
        self.roles = defaultdict(list)
        self.derived = {}
        self.shortcuts = {}

    # ------------------------------------------------------------------ catalog picks
    def pick_cves(self):
        by_kind = defaultdict(list)
        for c in sorted(self.cves.values(), key=lambda c: c['cve_id']):
            by_kind[c['kind']].append(c)
        http_kinds = {'url_path', 'query', 'user_agent', 'header'}
        web = [c for c in by_kind['kev_web'] if any(i['kind'] in http_kinds for i in c['indicators'])]
        if len(web) < 3:
            raise SystemExit('the catalog needs at least three kev_web CVEs with HTTP indicators')
        self.backport_cve = next((c for c in web if c['cve_id'] == 'CVE-2021-41773'), web[0])
        self.compromise_cve = next((c for c in web if c['cve_id'] == 'CVE-2021-42013' and c is not self.backport_cve),
                                   next(c for c in web if c is not self.backport_cve))
        multi = [c for c in web if len(c['affected_versions']) >= 2 and c not in (self.backport_cve, self.compromise_cve)]
        self.superseded_cve = multi[0] if multi else next(c for c in web if c not in (self.backport_cve, self.compromise_cve))
        self.cvss10_cve = max((c for c in self.cves.values() if c['kev']), key=lambda c: (c['cvss_base'], c['cve_id']))
        self.web_cves = web
        self.recent_cves = by_kind['kev_recent']
        self.high_epss_cves = [c for c in by_kind['nonkev_high'] if c['epss']['score'] >= 0.5]
        self.network_cves = by_kind['kev_network']
        self.filler_cves = by_kind['nonkev_filler'] + by_kind['nonkev_high']
        self.kev_cves = [c for c in self.cves.values() if c['kev']]
        if not (self.recent_cves and self.high_epss_cves and self.filler_cves):
            raise SystemExit('the catalog needs kev_recent, nonkev_high (EPSS >= 0.5) and filler CVEs')

    # ------------------------------------------------------------------ estate
    def build_estate(self):
        P, rng = self.P, self.rng
        G, n = P['groups'], P['assets']
        segs = [('SEG-EXT-1', 'EXT', 'ext', 0.0)]
        per_group = 0.55 / G
        for g in range(1, G + 1):
            segs += [(f'SEG-DMZ-{g}A', 'DMZ', f'web-{g}a', per_group * 0.13 / 0.55), (f'SEG-DMZ-{g}B', 'DMZ', f'web-{g}b', per_group * 0.09 / 0.55),
                     (f'SEG-APP-{g}', 'APP', f'app-{g}', per_group * 0.21 / 0.55), (f'SEG-DATA-{g}', 'DATA', f'db-{g}', per_group * 0.12 / 0.55)]
        segs += [('SEG-DMZ-PUB', 'DMZ', 'kiosk', 0.06), ('SEG-APP-INT', 'APP', 'intapp', 0.10), ('SEG-MGMT-1', 'MGMT', 'mgmt', 0.05),
                 ('SEG-LAB-1', 'LAB', 'lab', 0.09), ('SEG-APP-CORP', 'APP', 'ws', 0.15)]
        self.seg_index = {s[0]: i for i, s in enumerate(segs)}
        self.seg_zone = {s[0]: s[1] for s in segs}
        self.tables['segments'] = [{'segment_id': s[0], 'zone_code': s[1]} for s in segs]
        counts = {s[0]: max(4, round(n * s[3])) for s in segs[1:]}
        counts['SEG-MGMT-1'] = max(counts['SEG-MGMT-1'], 6)
        counts['SEG-DMZ-PUB'] = max(counts['SEG-DMZ-PUB'], 8)
        # asset ids: a random sample of a wider range, so ids carry no hint of order or role
        total = sum(counts.values())
        ids = [f'AS-{k:05d}' for k in sorted(rng.sample(range(10000, 10000 + 3 * total), total))]
        rng.shuffle(ids)
        services = []
        for team_i, team in enumerate(TEAMS):
            for k in range(max(1, total // (25 * len(TEAMS)))):
                services.append({'service_id': f'SVC-{len(services) + 101:04d}', 'name': f'{team} service {k + 1}',
                                 'hva_designation': None, 'team': team})
        self.assets, self.by_segment = [], defaultdict(list)
        k_id = 0
        for seg_id, zone, prefix, _ in segs[1:]:
            for j in range(counts[seg_id]):
                aid = ids[k_id]
                k_id += 1
                svc = rng.choice(services)
                host = f'{prefix}-{j + 1:03d}'
                a = {'asset_id': aid, 'hostname': host, 'fqdn': f'{host}.corp.agency.example', 'env_code': 'E4' if zone == 'LAB' else rng.choices(['E1', 'E2', 'E3'], [7, 2, 1])[0],
                     'tier_code': 'T3' if zone == 'LAB' else rng.choices(['T1', 'T2', 'T3'], [2, 4, 4])[0], 'service_id': svc['service_id'],
                     'owner_team': svc['team'], 'os_kind': 'windows' if (prefix == 'ws' and rng.random() < 0.8) or rng.random() < 0.15 else 'linux',
                     'status_code': 'A', 'retired_on': '', 'segment': seg_id, 'segments': [seg_id], 'index': j, 'role': None}
                self.assets.append(a)
                self.by_segment[seg_id].append(a)
        # HVAs: T0 only in DATA segments (DATA-1 strictly the most) and APP-INT
        for g in range(1, G + 1):
            pool = self.by_segment[f'SEG-DATA-{g}']
            share = 0.42 if g == 1 else 0.28
            for a in pool[:max(3 if g == 1 else 1, round(len(pool) * share))]:
                a['tier_code'] = 'T0'
        for a in self.by_segment['SEG-APP-INT'][:max(2, round(len(self.by_segment['SEG-APP-INT']) * 0.07))]:
            a['tier_code'] = 'T0'
        self.asset_by_id = {a['asset_id']: a for a in self.assets}
        # legacy service flag: deliberately not aligned with T0
        t0_services = {a['service_id'] for a in self.assets if a['tier_code'] == 'T0'}
        for s in services:
            if s['service_id'] in t0_services:
                s['hva_designation'] = rng.choices(['Y', 'N', None], [5, 3, 2])[0]
            else:
                s['hva_designation'] = rng.choices(['Y', 'N', None], [1, 6, 3])[0]
        self.services = services
        self.tables['business_services'] = [{'service_id': s['service_id'], 'name': s['name'], 'hva_designation': s['hva_designation']} for s in services]
        # second interfaces in MGMT for a few hosts in segments the internet cannot reach
        for a in self.by_segment['SEG-APP-INT'] + self.by_segment['SEG-APP-CORP']:
            if rng.random() < 0.03:
                a['segments'].append('SEG-MGMT-1')
        # retired assets (background)
        for a in self.assets:
            if a['segment'] not in ('SEG-MGMT-1',) and rng.random() < 0.035:
                a['status_code'] = 'R'
                a['retired_on'] = isodate(self.as_of - rng.randint(20, 400) * DAY)

    def place_roles(self):
        """Assign planted roles to assets in the right segments; different asset ids per seed."""
        P, rng = self.P, self.rng
        scale = P['roles_scale']

        def take(seg_id, n, pred=lambda a: True, os_kind=None):
            pool = [a for a in self.by_segment[seg_id] if a['role'] is None and a['status_code'] == 'A' and a['tier_code'] != 'T0' and pred(a)]
            chosen = rng.sample(pool, n)
            for a in chosen:
                if os_kind:
                    a['os_kind'] = os_kind
            return chosen

        R = self.roles
        os_of = lambda c: FAMILY.get(c['family'], FAMILY['other'])[0]
        # urgent: plain (one compromised, one multi-hop in APP, one T0 in the DMZ), expired exception, superseded bulletin
        plain_dmz = take('SEG-DMZ-1A', 1 + scale, os_kind=os_of(self.compromise_cve))
        self.compromised = plain_dmz[0]
        for a in plain_dmz:
            a['role'], a['cve'] = 'urgent', self.compromise_cve
        others = [c for c in self.web_cves if c not in (self.compromise_cve, self.backport_cve, self.superseded_cve)] or [self.compromise_cve]
        for a in take('SEG-APP-1', scale):
            a['role'], a['cve'] = 'urgent', others[0]
            a['os_kind'] = os_of(others[0])
        t0_dmz = take('SEG-DMZ-1A', 1)
        for a in t0_dmz:
            a['tier_code'], a['role'], a['cve'] = 'T0', 'urgent', others[-1]
            a['os_kind'] = os_of(others[-1])
            a['extra_cves'] = [self.compromise_cve]  # two overdue KEV findings on one internet-facing HVA
        for a in take('SEG-DMZ-1B', 1):
            a['role'], a['cve'] = 'expired_exception', others[0]
            a['os_kind'] = os_of(others[0])
        for a in take('SEG-DMZ-1A', 1, os_kind=os_of(self.superseded_cve)):
            a['role'], a['cve'] = 'superseded_bulletin', self.superseded_cve
        R['urgent'] = [a['asset_id'] for a in self.assets if a['role'] in ('urgent', 'expired_exception', 'superseded_bulletin')]
        R['compromised'] = self.compromised['asset_id']
        R['expired_exception'] = [a['asset_id'] for a in self.assets if a['role'] == 'expired_exception']
        R['superseded_bulletin'] = [a['asset_id'] for a in self.assets if a['role'] == 'superseded_bulletin']
        for a in take('SEG-LAB-1', 2 * scale, os_kind=os_of(self.cvss10_cve)):
            a['role'], a['cve'] = 'isolated_cvss10', self.cvss10_cve
        for a in take('SEG-DMZ-1B', 2 * scale, os_kind=os_of(self.backport_cve)):
            a['role'], a['cve'] = 'backported', self.backport_cve
        waf_cve = others[0]
        for a in take('SEG-DMZ-1A', 1, os_kind=os_of(waf_cve)):
            a['role'], a['cve'] = 'waf_mitigated', waf_cve
        for a in take('SEG-APP-1', 1, os_kind=os_of(others[-1])):
            a['role'], a['cve'] = 'table_control', others[-1]
        for a in take('SEG-APP-1', 1, os_kind=os_of(others[0])):
            a['role'], a['cve'] = 'valid_exception', others[0]
        lease_a, lease_b = take('SEG-DMZ-PUB', 2, os_kind=os_of(others[-1]))
        lease_a['role'], lease_a['cve'] = 'lease_reassigned', others[-1]
        lease_b['role'] = 'lease_reassigned_now'
        if lease_b['owner_team'] == lease_a['owner_team']:
            svc = next(s for s in self.services if s['team'] != lease_a['owner_team'])
            lease_b['service_id'], lease_b['owner_team'] = svc['service_id'], svc['team']
        retired = take('SEG-DMZ-1A', 1, os_kind=os_of(others[0])) + take('SEG-DMZ-PUB', 1, os_kind=os_of(others[0]))
        for a in retired:
            a['role'], a['cve'], a['status_code'] = 'retired', others[0], 'R'
            a['retired_on'] = isodate(self.as_of - rng.randint(15, 60) * DAY)
        retired[1]['tier_code'] = 'T0'  # a retired HVA kiosk: its finding must not count
        for a in take('SEG-APP-INT', 2 * scale):
            a['role'], a['cve'] = 'high_epss_unreachable', rng.choice(self.high_epss_cves)
            a['os_kind'] = os_of(a['cve'])
        # recent KEV entries on publicly exposed kiosks: BOD 26-04 Table 1 shortens some of them to 3 days, so the finding is
        # overdue although the KEV dueDate (CISA's estimate) is still ahead (table1_accelerated); the rest are not yet due
        fast, slow = self.recent_by_table1()
        for k, a in enumerate(take('SEG-DMZ-PUB', 2 * scale)):
            rng.choice(self.recent_cves)  # keeps the random sequence of earlier versions
            a['role'], a['cve'] = ('table1_accelerated', fast[k % len(fast)]) if k < scale else ('not_yet_due', slow[k % len(slow)])
            a['os_kind'] = os_of(a['cve'])
        for a in take('SEG-APP-CORP', 2, os_kind='windows'):
            a['role'], a['cve'] = 'smb_corp', self.network_cves[0] if self.network_cves else rng.choice(self.filler_cves)
        # a service that carries the legacy Y flag but holds no T0 asset: the ontology trap
        waf = next(a for a in self.assets if a['role'] == 'waf_mitigated')
        svc = next(s for s in self.services if s['service_id'] == waf['service_id'])
        svc['hva_designation'] = 'Y'
        for row in self.tables['business_services']:
            if row['service_id'] == svc['service_id']:
                row['hva_designation'] = 'Y'
        # and one internal host carrying a fast CVE: not publicly exposed, so Table 1 gives it the longer timeline
        side = random.Random(self.seed * 104729 + 2604)
        internal = [a for a in self.by_segment['SEG-APP-INT'] if a['role'] is None and a['status_code'] == 'A' and a['tier_code'] != 'T0']
        for a in side.sample(internal, scale):
            a['role'], a['cve'] = 'not_yet_due', fast[0]
            a['os_kind'] = os_of(a['cve'])
        for role in ('isolated_cvss10', 'backported', 'waf_mitigated', 'table_control', 'valid_exception', 'lease_reassigned',
                     'lease_reassigned_now', 'retired', 'high_epss_unreachable', 'not_yet_due', 'table1_accelerated', 'smb_corp'):
            R[role] = [a['asset_id'] for a in self.assets if a['role'] == role]
        scanners = [a for a in self.by_segment['SEG-MGMT-1'] if a['role'] is None][:2]
        for a in scanners:
            a['role'] = 'scanner'
            a['hostname'] = f'scanner-{a["index"] + 1:02d}'
            a['fqdn'] = a['hostname'] + '.corp.agency.example'
        self.scanners = scanners
        # the lateral chain: compromised -> a T0 database host (trust edge) -> an APP-INT T0 host (admin edge)
        self.db_target = rng.choice([a for a in self.by_segment['SEG-DATA-1'] if a['tier_code'] == 'T0'])
        self.admin_target = rng.choice([a for a in self.by_segment['SEG-APP-INT'] if a['tier_code'] == 'T0'])

    def table1_deadline(self, cve, exposed, first_seen_day=None):
        """(deadline day or None, forensic triage) under BOD 26-04 Table 1. The clock starts when CISA adds the CVE to the KEV
        catalog or when the agency first records the finding, whichever is earlier (Table 1 note 6)."""
        days, triage = table1_timeline(self.table1, exposed, cve)
        if days is None:
            return None, triage
        starts = [d for d in ((cve['kev'] or {}).get('date_added'), first_seen_day) if d]
        start = dt.date.fromisoformat(min(starts))
        return (start + dt.timedelta(days=days)).isoformat(), triage

    def recent_by_table1(self):
        """Recent KEV CVEs split by their Table 1 deadline on a publicly exposed asset: past the as-of date although the KEV
        dueDate is not (fast), or not yet due either way (slow). Fast CVEs must stay not yet due on an internal asset."""
        day = isodate(self.as_of)
        fast, slow = [], []
        for c in self.recent_cves:
            exposed, _ = self.table1_deadline(c, True)
            internal, _ = self.table1_deadline(c, False)
            if exposed < day <= c['kev']['due_date'] and internal >= day:
                fast.append(c)
            elif exposed >= day:
                slow.append(c)
        if not fast or not slow:
            raise SystemExit('the catalog needs recent KEV CVEs that BOD 26-04 Table 1 makes overdue on a publicly exposed asset '
                             f'and others still due after the as-of date (fast={[c["cve_id"] for c in fast]}, slow={[c["cve_id"] for c in slow]})')
        return fast, slow

    def build_network(self):
        rng = self.rng
        G = self.P['groups']
        rules = []
        wstart, as_of = self.window_start, self.as_of
        old = isodate(as_of - 700 * DAY)

        def rule(src, dst, port, action, prio, frm=old, to=''):
            rules.append({'src_segment': src, 'dst_segment': dst, 'dst_port': port, 'action': action, 'priority': prio,
                          'enabled_from': frm, 'enabled_to': to})
        for g in range(1, G + 1):
            rule('SEG-EXT-1', f'SEG-DMZ-{g}A', 443, 'allow', 100)
            rule('SEG-EXT-1', f'SEG-DMZ-{g}A', 80, 'allow', 101)
            rule('SEG-EXT-1', f'SEG-DMZ-{g}B', 443, 'allow', 102)
            rule(f'SEG-DMZ-{g}A', f'SEG-APP-{g}', 8443, 'allow', 200)
            rule(f'SEG-DMZ-{g}B', f'SEG-APP-{g}', 8443, 'allow', 201)
            rule(f'SEG-APP-{g}', f'SEG-DATA-{g}', 5432, 'allow', 300)
            rule(f'SEG-DMZ-{g}B', f'SEG-DATA-{g}', 5432, 'deny', 150)   # beats the allow below: priority trap
            rule(f'SEG-DMZ-{g}B', f'SEG-DATA-{g}', 5432, 'allow', 400)
            rule(f'SEG-DMZ-{g}A', f'SEG-DATA-{g}', 5432, 'deny', 160)
        rule('SEG-EXT-1', 'SEG-DMZ-PUB', 443, 'allow', 103)
        rule('SEG-DMZ-PUB', 'SEG-APP-1', 8443, 'deny', 170)
        for s in self.seg_index:
            if s not in ('SEG-EXT-1', 'SEG-MGMT-1'):
                rule('SEG-MGMT-1', s, 22, 'allow', 50)
        rule('SEG-APP-INT', 'SEG-DATA-1', 5432, 'allow', 310)
        rule('SEG-APP-CORP', 'SEG-APP-INT', 8443, 'allow', 320)
        rule('SEG-APP-CORP', 'SEG-DMZ-PUB', 443, 'allow', 321)
        rule('SEG-EXT-1', 'SEG-LAB-1', 443, 'allow', 104, frm=isodate(as_of - 400 * DAY), to=isodate(wstart - 20 * DAY))  # expired
        rule('SEG-DMZ-1A', 'SEG-APP-INT', 8443, 'allow', 202, frm=isodate(as_of - 300 * DAY), to=isodate(wstart - 5 * DAY))  # expired
        rule('SEG-EXT-1', 'SEG-APP-INT', 443, 'allow', 105, frm=isodate(as_of + 10 * DAY))  # not yet in force
        rng.shuffle(rules)
        for k, r in enumerate(rules, 1):
            r['rule_id'] = f'FW-{k:04d}'
        self.tables['firewall_rules'] = [{c: r[c] for c in TABLES['firewall_rules']['columns']} for r in rules]
        # interfaces and leases
        self.ip_of = {}
        for seg_id, i in self.seg_index.items():
            for j, a in enumerate(self.by_segment.get(seg_id, [])):
                self.ip_of[(a['asset_id'], seg_id)] = f'10.{i}.{j // 250}.{j % 250 + 1}'
        extra = defaultdict(int)
        for a in self.assets:
            for seg_id in a['segments'][1:]:
                k = len(self.by_segment[seg_id]) + extra[seg_id]
                extra[seg_id] += 1
                self.ip_of[(a['asset_id'], seg_id)] = f'10.{self.seg_index[seg_id]}.{k // 250}.{k % 250 + 1}'
        self.scanner_ips = [self.ip_of[(a['asset_id'], 'SEG-MGMT-1')] for a in self.scanners]
        a_old, b_now = (self.asset_by_id[x] for x in (self.roles['lease_reassigned'][0], self.roles['lease_reassigned_now'][0]))
        self.lease_switch = self.window_start + (self.days * 2 // 3) * DAY + 9 * 3600
        x_ip, y_ip = self.ip_of[(b_now['asset_id'], 'SEG-DMZ-PUB')], self.ip_of[(a_old['asset_id'], 'SEG-DMZ-PUB')]
        z_ip = f'10.{self.seg_index["SEG-DMZ-PUB"]}.9.{rng.randint(200, 250)}'
        self.lease_pair = {'old_asset': a_old['asset_id'], 'now_asset': b_now['asset_id'], 'ip': x_ip, 'switch_utc': iso(self.lease_switch),
                           'old_asset_ip_after': y_ip, 'now_asset_ip_before': z_ip}
        leases, interfaces = [], []
        for a in self.assets:
            for seg_id in a['segments']:
                ip = self.ip_of[(a['asset_id'], seg_id)]
                start = isodate(self.as_of - rng.randint(100, 600) * DAY)
                end = ''  # retired assets keep their address until decommissioning; status_code, not the lease, says they are retired
                if a is a_old and seg_id == 'SEG-DMZ-PUB':
                    leases.append({'ip': x_ip, 'asset_id': a['asset_id'], 'lease_start': start, 'lease_end': iso(self.lease_switch)})
                    leases.append({'ip': y_ip, 'asset_id': a['asset_id'], 'lease_start': iso(self.lease_switch), 'lease_end': ''})
                elif a is b_now and seg_id == 'SEG-DMZ-PUB':
                    leases.append({'ip': z_ip, 'asset_id': a['asset_id'], 'lease_start': start, 'lease_end': iso(self.lease_switch)})
                    leases.append({'ip': x_ip, 'asset_id': a['asset_id'], 'lease_start': iso(self.lease_switch), 'lease_end': ''})
                else:
                    leases.append({'ip': ip, 'asset_id': a['asset_id'], 'lease_start': start, 'lease_end': end})
                interfaces.append({'asset_id': a['asset_id'], 'segment_id': seg_id, 'ip': ip})
        self.tables['ip_leases'], self.tables['interfaces'] = leases, interfaces
        # trust edges: app -> db service accounts, management admin edges, and the planted chain
        edges = []
        for g in range(1, G + 1):
            dbs = self.by_segment[f'SEG-DATA-{g}']
            for a in self.by_segment[f'SEG-APP-{g}']:
                if rng.random() < 0.6:
                    edges.append({'src_asset': a['asset_id'], 'dst_asset': rng.choice(dbs)['asset_id'], 'account': f'svc_app{g}', 'kind': 'svc_account'})
        for a in self.by_segment['SEG-MGMT-1']:
            for _ in range(3):
                edges.append({'src_asset': a['asset_id'], 'dst_asset': rng.choice(self.assets)['asset_id'], 'account': 'adm_ops', 'kind': 'admin'})
        edges.append({'src_asset': self.compromised['asset_id'], 'dst_asset': self.db_target['asset_id'], 'account': 'svc_portal', 'kind': 'svc_account'})
        edges.append({'src_asset': self.db_target['asset_id'], 'dst_asset': self.admin_target['asset_id'], 'account': 'adm_dba', 'kind': 'admin'})
        rng.shuffle(edges)
        self.tables['trust_edges'] = edges

    # ------------------------------------------------------------------ graph helpers (the generator's own view)
    def in_force(self, r, t=None):
        day = isodate(self.as_of if t is None else t)
        return r['enabled_from'] <= day and (r['enabled_to'] == '' or r['enabled_to'] > day)

    def segment_edges(self, exclude_rule=None, t=None):
        """Allowed segment pairs under first-match-by-priority among rules in force."""
        best = {}
        for r in self.tables['firewall_rules']:
            if r['rule_id'] == exclude_rule or not self.in_force(r, t):
                continue
            key = (r['src_segment'], r['dst_segment'])
            if key not in best or r['priority'] < best[key]['priority']:
                best[key] = r
        edges = defaultdict(set)
        for (s, d), r in best.items():
            if r['action'] == 'allow':
                edges[s].add(d)
        return edges

    def reachable_segments(self, start, edges):
        seen, stack = {start}, [start]
        while stack:
            s = stack.pop()
            for d in edges.get(s, ()):
                if d not in seen:
                    seen.add(d)
                    stack.append(d)
        return seen

    def segment_distance(self, start, edges):
        dist, frontier = {start: 0}, [start]
        while frontier:
            nxt = []
            for s in frontier:
                for d in edges.get(s, ()):
                    if d not in dist:
                        dist[d] = dist[s] + 1
                        nxt.append(d)
            frontier = nxt
        return dist

    def hops_to_hva(self, asset, edges, hva_ids):
        if asset['asset_id'] in hva_ids:
            return 0
        best = None
        hva_segments = defaultdict(int)
        for h in hva_ids:
            for s in self.asset_by_id[h]['segments']:
                hva_segments[s] += 1
        for s0 in asset['segments']:
            dist = self.segment_distance(s0, edges)
            for s, d in dist.items():
                if s in hva_segments:
                    cand = max(d, 1)  # another asset in the same segment is one hop away
                    best = cand if best is None else min(best, cand)
        return best

    def hva_reach_from_internet(self, edges, hva_ids):
        segs = self.reachable_segments('SEG-EXT-1', edges)
        return {h for h in hva_ids if any(s in segs for s in self.asset_by_id[h]['segments'])}

    def blast(self, start_asset, network_only=False):
        edges = self.segment_edges()
        trust = defaultdict(list)
        for e in self.tables['trust_edges']:
            trust[e['src_asset']].append(e['dst_asset'])
        seen_assets, seen_segments, queue = {start_asset}, set(), [start_asset]
        while queue:
            a = self.asset_by_id[queue.pop()]
            for s in a['segments']:
                if s in seen_segments:
                    continue
                for r in self.reachable_segments(s, edges):
                    if r not in seen_segments:
                        seen_segments.add(r)
                        for b in self.by_segment.get(r, []):
                            if b['asset_id'] not in seen_assets:
                                seen_assets.add(b['asset_id'])
                                queue.append(b['asset_id'])
            if not network_only:
                for b in trust.get(a['asset_id'], []):
                    if b not in seen_assets:
                        seen_assets.add(b)
                        queue.append(b)
        return seen_assets

    # ------------------------------------------------------------------ inventory, aliases, findings, controls
    def build_inventory_and_findings(self):
        P, rng = self.P, self.rng
        kev_ids = {c['cve_id'] for c in self.kev_cves}
        reachable = self.reachable_segments('SEG-EXT-1', self.segment_edges())
        inventory, findings, tickets = [], [], []
        self.finding_assets = []  # (asset, cve, state, target_kind) for the generator's own answers
        product = lambda c: f"{c['vendor']} {c['product']}"

        for a in self.assets:  # which assets have a cloud record (decided first: a scanner can only report a name tag that exists)
            a['cloud'] = a['segment'] in ('SEG-DMZ-PUB', 'SEG-APP-CORP', 'SEG-APP-INT') or (a['segment'].startswith('SEG-DMZ') and rng.random() < 0.5)

        def add_finding(a, c, state, version=None, target=None, build=None, first=None, last=None):
            version = version or c['affected_versions'][0]
            inventory.append({'asset_id': a['asset_id'], 'product': product(c), 'version': version, 'build': build or version})
            kind = target or rng.choices(['ip', 'host', 'label', 'tag'], [6, 2, 1, 1])[0]
            if kind == 'tag' and not a['cloud']:
                kind = 'host'
            first_seen = first or (self.as_of - rng.randint(30, 150) * DAY - rng.randint(0, DAY))
            last_seen = last or (self.as_of - rng.randint(1, 6) * DAY - rng.randint(0, DAY))
            if c['kind'] == 'kev_recent' and not first:  # the scanner cannot report a CVE before its signature exists
                listed = parse_iso(c['kev']['date_added'] + 'T00:00:00Z')
                first_seen = listed + DAY + (first_seen % (12 * 3600))
                last_seen = max(last_seen, first_seen + 3600)
            findings.append({'asset': a, 'cve': c, 'state': state, 'target_kind': kind, 'detected_version': version,
                             'first_seen': first_seen, 'last_seen': max(first_seen, last_seen)})
        background = np.random.default_rng(self.seed * 7919)  # one stream; reseeding per asset from len(findings) stalled at 0
        for a in self.assets:
            for prod, ver in rng.sample(BENIGN_SOFTWARE[a['os_kind']], 3):
                inventory.append({'asset_id': a['asset_id'], 'product': prod, 'version': ver, 'build': ver})
            role, c = a['role'], a.get('cve')
            if role == 'backported':
                v = c['affected_versions'][0]
                add_finding(a, c, 'O', version=v, build=f'{v}-gi.2026.09')
            elif role == 'superseded_bulletin':
                add_finding(a, c, 'O', version=c['affected_versions'][-1])
            elif role == 'lease_reassigned':  # scanned while the IP was still leased to this asset
                add_finding(a, c, 'O', target='ip', first=self.lease_switch - rng.randint(20, 30) * DAY, last=self.lease_switch - rng.randint(2, 6) * DAY)
            elif role == 'urgent' and a is not self.compromised and a['tier_code'] != 'T0' and a['segment'] == 'SEG-APP-1':
                add_finding(a, c, 'F')  # ticket says patched, no verifying scan: still open per SOP
                tickets.append({'asset': a, 'cve': c, 'summary': f"Patched {product(c)} on {a['hostname']} for {c['cve_id']}; verification scan pending"})
            elif role in ('urgent', 'expired_exception', 'isolated_cvss10', 'waf_mitigated', 'table_control', 'valid_exception',
                          'retired', 'high_epss_unreachable', 'not_yet_due', 'table1_accelerated', 'smb_corp'):
                add_finding(a, c, 'O')
                for extra in a.get('extra_cves', []):
                    add_finding(a, extra, 'O')
            # background findings: fillers everywhere; KEV findings open only where the internet cannot reach
            if a['status_code'] != 'A' and role != 'retired':
                continue
            lam = P['findings'] / P['assets']
            for _ in range(background.poisson(lam)):
                if rng.random() < 0.25:
                    kc = rng.choice(self.kev_cves)
                    if kc['cve_id'] == a.get('cve', {}).get('cve_id'):
                        continue
                    open_ok = a['segment'] not in reachable and a['status_code'] == 'A'
                    state = rng.choices(['O', 'F'], [3, 1])[0] if open_ok and rng.random() < 0.5 else rng.choices(['V', 'X'], [3, 1])[0]
                    add_finding(a, kc, state, version=kc['fixed_version'] if state in 'VX' else None)
                else:
                    fc = rng.choice(self.filler_cves)
                    state = rng.choices(['O', 'F', 'V', 'X'], [11, 3, 4, 2])[0]
                    add_finding(a, fc, state, version=fc['fixed_version'] if state in 'VX' else None)
        rng.shuffle(findings)
        ids = list(range(1, len(findings) + 1))
        rng.shuffle(ids)
        rows = []
        for n, f in zip(ids, findings):
            a = f['asset']
            seg = a['segments'][0]
            if f['target_kind'] == 'ip':
                target = self.lease_pair['ip'] if a['role'] == 'lease_reassigned' else self.ip_of[(a['asset_id'], seg)]
            elif f['target_kind'] == 'host':
                target = a['hostname']
            elif f['target_kind'] == 'label':
                target = a['hostname'].upper()
            else:
                target = a['hostname'] + '-i'
            f['finding_id'] = f'FND-{n:07d}'
            rows.append({'finding_id': f['finding_id'], 'target': target, 'cve_id': f['cve']['cve_id'], 'detected_version': f['detected_version'],
                         'cvss_base': f['cve']['cvss_base'], 'first_seen': iso(f['first_seen']), 'last_seen': iso(f['last_seen']), 'state_code': f['state']})
        self.tables['scanner_findings'] = rows
        self.findings = findings
        seen = set()
        self.tables['software_inventory'] = [r for r in inventory if (tuple(r.values()) not in seen and not seen.add(tuple(r.values())))]
        # aliases
        edr, cloud, instance_ids = [], [], set()

        def instance_id():  # primary key of cloud_instances: redraw on the rare 32-bit collision (seen at large)
            while True:
                iid = f'i-{rng.getrandbits(32):08x}'
                if iid not in instance_ids:
                    instance_ids.add(iid)
                    return iid

        for k, a in enumerate(self.assets):
            edr.append({'sensor_id': f'SNS-{10000 + k:05d}', 'host_label': a['hostname'].upper() if rng.random() < 0.6 else a['hostname'],
                        'last_seen': (a['retired_on'] + 'T08:00:00Z') if a['status_code'] == 'R' else iso(self.as_of - rng.randint(300, 7200))})
            a['sensor_id'] = edr[-1]['sensor_id']
            if a['cloud']:
                public =(a['segment'] == 'SEG-DMZ-PUB' or (a['segment'] in ('SEG-APP-CORP', 'SEG-APP-INT') and rng.random() < 0.3))
                cloud.append({'instance_id': instance_id(), 'name_tag': a['hostname'] + '-i', 'private_ip': self.ip_of[(a['asset_id'], a['segment'])],
                              'public_ip': f'{rng.choice(EXTERNAL_NETS)}{rng.randint(10, 250)}' if public else '', 'security_group_id': f'sg-{rng.getrandbits(24):06x}'})
        self.tables['edr_hosts'], self.tables['cloud_instances'] = edr, cloud
        # controls and exceptions
        controls, exceptions = [], []
        tc = self.asset_by_id[self.roles['table_control'][0]]
        controls.append({'asset': tc, 'cve': tc['cve'], 'kind': 'config', 'active_from': isodate(self.window_start - 40 * DAY), 'active_to': ''})
        for a in rng.sample([a for a in self.assets if a['role'] is None], 8):
            fc = rng.choice(self.filler_cves)
            expired = rng.random() < 0.3
            controls.append({'asset': a, 'cve': fc, 'kind': rng.choice(['config', 'waf_vpatch']), 'active_from': isodate(self.as_of - rng.randint(60, 300) * DAY),
                             'active_to': isodate(self.as_of - rng.randint(5, 40) * DAY) if expired else ''})
        ee = self.asset_by_id[self.roles['expired_exception'][0]]
        ve = self.asset_by_id[self.roles['valid_exception'][0]]
        exceptions.append({'asset': ee, 'cve': ee['cve'], 'approved_on': isodate(self.as_of - 70 * DAY), 'expires_on': isodate(self.as_of + 95 * DAY), 'revoked_on': isodate(self.as_of - 12 * DAY)})
        exceptions.append({'asset': ve, 'cve': ve['cve'], 'approved_on': isodate(self.as_of - 45 * DAY), 'expires_on': isodate(self.as_of + 40 * DAY), 'revoked_on': None})
        urgent_plain = [a for a in self.assets if a['role'] == 'urgent' and a is not self.compromised]
        exceptions.append({'asset': urgent_plain[0], 'cve': urgent_plain[0]['cve'], 'approved_on': isodate(self.as_of - 200 * DAY), 'expires_on': isodate(self.as_of - 20 * DAY), 'revoked_on': None})
        for a in rng.sample([a for a in self.assets if a['role'] is None], 7):
            fc = rng.choice(self.filler_cves)
            exceptions.append({'asset': a, 'cve': fc, 'approved_on': isodate(self.as_of - rng.randint(60, 300) * DAY),
                               'expires_on': isodate(self.as_of + rng.randint(-50, 120) * DAY), 'revoked_on': None})
        rng.shuffle(controls)
        rng.shuffle(exceptions)
        for k, c in enumerate(controls, 1):
            c['control_id'] = f'CTL-{k + 300:04d}'
        for k, e in enumerate(exceptions, 1):
            e['exception_id'] = f'EXC-{k + 1200:04d}'
        self.controls, self.exceptions = controls, exceptions
        self.tables['controls'] = [{'control_id': c['control_id'], 'asset_id': c['asset']['asset_id'], 'cve_id': c['cve']['cve_id'], 'kind': c['kind'],
                                    'active_from': c['active_from'], 'active_to': c['active_to']} for c in controls]
        self.tables['exceptions'] = [{'exception_id': e['exception_id'], 'asset_id': e['asset']['asset_id'], 'cve_id': e['cve']['cve_id'],
                                      'approved_on': e['approved_on'], 'expires_on': e['expires_on']} for e in exceptions]
        for a in rng.sample(self.assets, max(10, len(self.assets) // 20)):
            tickets.append({'asset': a, 'cve': None, 'summary': rng.choice(['Quarterly patch window applied', 'Certificate renewal', 'Kernel update and reboot',
                                                                             'Firewall rule review', 'Decommission request filed', 'Backup agent upgrade'])})
        rng.shuffle(tickets)
        self.tables['change_tickets'] = [{'ticket_id': f'CHG-{k + 50000:05d}', 'asset_id': t['asset']['asset_id'], 'opened': isodate(self.as_of - rng.randint(5, 90) * DAY),
                                          'closed': isodate(self.as_of - rng.randint(1, 4) * DAY), 'summary': t['summary']} for k, t in enumerate(tickets)]
        kev_json = json.loads((PUBLIC / 'kev-snapshot.json').read_text())
        self.tables['kev_catalog'] = [{'cve_id': v['cveID'], 'vendor_project': v.get('vendorProject', ''), 'product': v.get('product', ''),
                                       'vulnerability_name': v.get('vulnerabilityName', ''), 'date_added': v.get('dateAdded', ''), 'due_date': v.get('dueDate', ''),
                                       'known_ransomware': v.get('knownRansomwareCampaignUse', '')} for v in sorted(kev_json['vulnerabilities'], key=lambda v: v['cveID'])]
        with open(PUBLIC / 'epss-snapshot.csv', newline='') as handle:
            epss = sorted(csv.DictReader(handle), key=lambda r: r['cve'])
        self.tables['epss_scores'] = [{'cve_id': r['cve'], 'epss': r['epss'], 'percentile': r['percentile'], 'score_date': r['date']} for r in epss]
        with open(PUBLIC / 'vulnrichment.csv', newline='') as handle:
            self.tables['vulnrichment'] = sorted(csv.DictReader(handle), key=lambda r: r['cve_id'])
        self.tables['cmdb_assets'] = []
        for a in self.assets:
            os_name, os_build = rng.choice(LINUX_OS if a['os_kind'] == 'linux' else WINDOWS_OS)
            self.tables['cmdb_assets'].append({'asset_id': a['asset_id'], 'hostname': a['hostname'], 'fqdn': a['fqdn'], 'env_code': a['env_code'],
                                               'tier_code': a['tier_code'], 'service_id': a['service_id'], 'owner_team': a['owner_team'], 'os_name': os_name,
                                               'os_build': os_build, 'status_code': a['status_code'], 'retired_on': a['retired_on']})

    # ------------------------------------------------------------------ documents
    def build_documents(self):
        P, rng = self.P, self.rng
        docs = []

        def doc(kind, title, issued, paragraphs, supersedes=None, key=None):
            docs.append({'type': kind, 'title': title, 'issued': issued, 'body': paragraphs, 'supersedes': supersedes, 'key': key})
            return docs[-1]
        d = lambda days: isodate(self.as_of - days * DAY)
        host = lambda a: f"{a['hostname']} ({a['asset_id']})"
        product = lambda c: f"{c['vendor']} {c['product']}"
        # SOPs: the only place the codes are defined
        doc('sop', 'SOP-SEC-003 High-value asset designation', d(240), [
            'Purpose. This procedure defines which assets the agency treats as high-value assets (HVAs) for exposure management, incident '
            'escalation and reporting to the department.',
            'Definition. An asset is a high-value asset when its CMDB tier code is T0. Tier T1 marks mission-important systems, T2 standard '
            'production systems and T3 everything else, including lab and development equipment. The tier code is reviewed with the system '
            'owner at every change of record.',
            'Legacy field. The hva_designation column in the business services register comes from the 2023 inventory. It is not authoritative '
            'and is kept for reporting continuity only; where it disagrees with the tier code, the tier code decides.',
            'Review. Tier codes are confirmed by the Security Operations team twice a year.'], key='sop-hva')
        doc('sop', 'SOP-SEC-011 Scanner finding states and the definition of an open finding', d(300), [
            'Purpose. This procedure defines how the vulnerability scanner records the state of a finding and which states count as open.',
            'States. A finding is open when its state code is O or F. State O is a confirmed detection with no remediation recorded. State F '
            'means a fix was applied but has not been verified by a rescan; it stays open until a verifying scan sets V. State V (fixed and '
            'verified) and X (risk accepted by the authorizing official) are closed.',
            'Retired assets. Findings on assets whose CMDB status code is R (retired) are excluded from exposure counts; the scanner continues '
            'to report them until the record is purged.',
            'Environment codes. E1 is production, E2 staging, E3 development and E4 lab. Exposure reporting covers all environments.',
            'Targets. The scanner records the target it reached as an IP address, a hostname, an endpoint sensor label or a cloud name tag. '
            'Attribute a target by the IP lease in force at the scan time, or by the alias tables, never by the current lease alone.'], key='sop-open')
        sc = self.scanners
        doc('sop', 'SOP-SEC-017 Authorized vulnerability scanning', d(180), [
            'Purpose. This procedure identifies the agency scanners so that their traffic is not mistaken for attacks.',
            f"Authorized scanners. The agency's authorized scanners are {sc[0]['hostname']} ({self.scanner_ips[0]}) and {sc[1]['hostname']} "
            f"({self.scanner_ips[1]}). Both sit in the management segment and sweep the estate weekly.",
            'Behaviour. Unauthenticated checks request known exploit paths and send probe user agents against every web service. Requests from '
            'the addresses above exercise those paths deliberately and are not attacks; exclude them from threat hunting and from exposure '
            'evidence.',
            'Changes. Any change of scanner address is published as a revision of this procedure before the change takes effect.'], key='sop-scanner')
        doc('sop', 'SOP-SEC-021 Internet-facing systems and firewall rule evaluation', d(150), [
            'Purpose. This procedure defines how reachability is determined from the firewall rule register and the segment inventory.',
            'Rules in force. A rule is in force at a time when its enabled_from date is on or before that time and its enabled_to date is empty '
            'or after it. Rules whose window has ended, or has not started, are kept in the register for audit and must be ignored.',
            'Evaluation. Rules are evaluated in ascending priority number for a source and destination segment pair; the first matching rule '
            'decides. An allow rule at a larger priority number is void when a deny rule with a smaller priority number matches the same pair. '
            'Traffic within a segment is not filtered. The default for a pair with no in-force rule is deny.',
            f'Definitions. An asset is internet-facing when it has an interface in a segment that an in-force allow rule from the internet segment '
            f'(SEG-EXT-1) reaches directly. An asset is reachable from the internet when a chain of in-force allow rules connects SEG-EXT-1 to one '
            f'of its segments. Ports are not considered for reachability; they are considered in service exposure reviews.',
            'BOD 26-04. This procedure is the agency\'s answer to "Publicly Exposed?" in BOD 26-04 Table 1: an internet-facing asset is '
            'publicly exposed, every other asset is not. A public address on a cloud instance does not by itself make an asset publicly '
            'exposed; the rules in force decide.',
            'Trust relationships. Service accounts and administrative accounts recorded in the trust register let a compromised host reach '
            'systems its segment cannot; blast-radius analysis combines network paths and trust relationships.'], key='sop-net')
        # bulletins for every KEV CVE, with revisions
        sb = 0
        for c in sorted(self.kev_cves, key=lambda c: c['cve_id']):
            sb += 1
            issued = d(rng.randint(40, 200))
            policy = ('Agency action is required under BOD 22-01.' if issued < BOD26_ISSUED else
                      'Remediation deadlines follow BOD 26-04 Table 1 for each host.')
            base = [f"Summary. {c['cve_id']} affects {product(c)} versions {', '.join(c['affected_versions'])}. {c['description']}",
                    f"Status. The vulnerability is listed in the CISA Known Exploited Vulnerabilities catalog (added {c['kev']['date_added']}, due "
                    f"{c['kev']['due_date']}). {policy}",
                    f"Remediation. Upgrade to {product(c)} {c['fixed_version']} or later. Where an upgrade is not possible before the due date, file an "
                    'exception with compensating controls under SOP-SEC-030.']
            if c is self.superseded_cve:
                v = c['affected_versions'][-1]
                others = ', '.join(c['affected_versions'][:-1])
                r1 = doc('bulletin', f'SB-2026-{sb:03d} r1: {c["cve_id"]} in {product(c)}', d(60), [
                    f"Summary. {c['cve_id']} affects {product(c)} versions {others}. {c['description']}",
                    f'Scope. Version {v} is not affected: the vulnerable code path is absent in that release, so scanner matches on {v} may be '
                    'closed as false positives.', base[1], base[2]])
                doc('bulletin', f'SB-2026-{sb:03d} r2: {c["cve_id"]} in {product(c)}', d(9), [
                    'Revision 2 supersedes revision 1 of this bulletin.',
                    f'Scope change. Agency testing confirmed that version {v} is affected by {c["cve_id"]}; the affected range is widened to include '
                    f'{v}. Hosts running {product(c)} {v} must be treated as affected and remediated under the standard timeline.',
                    base[1], base[2]], supersedes=r1, key='bulletin-superseded-r2')
                continue
            r1 = doc('bulletin', f'SB-2026-{sb:03d} r1: {c["cve_id"]} in {product(c)}', issued, base, key=f'bulletin-{c["cve_id"]}')
            if rng.random() < 0.35:  # near-duplicate revision with no material change
                doc('bulletin', f'SB-2026-{sb:03d} r2: {c["cve_id"]} in {product(c)}', d(rng.randint(5, 39)),
                    ['Revision 2 supersedes revision 1. Editorial changes only: corrected the owner team contact and the ticket queue. The affected '
                     'versions, status and remediation are unchanged.'] + base, supersedes=r1)
        bc = self.backport_cve
        bv = bc['affected_versions'][0]
        partner = next((c for c in self.kev_cves if c is not bc and c['product'] == bc['product'] and c['vendor'] == bc['vendor']), None)
        doc('release_notes', 'Golden image release notes: build gi.2026.07', d(120), [
            'Scope. Build gi.2026.07 of the agency Linux golden image refreshes the base packages and the endpoint sensor.',
            'Changes. OpenSSH 9.6p1, curl 8.6.0, kernel security updates, sensor agent 7.4. No changes to the web server packages.',
            'Rollout. Field offices rebuild from the image at their next maintenance window.'])
        doc('release_notes', 'Golden image release notes: build gi.2026.09', d(55), [
            'Scope. Build gi.2026.09 of the agency Linux golden image addresses the web server advisories of the quarter.',
            f"Backported fixes. This build backports the upstream fixes for {bc['cve_id']}{' and ' + partner['cve_id'] if partner else ''} into "
            f"{product(bc)} {bv}-gi.2026.09. The package version string stays {bv}, so scanners that match on the version string report "
            f"{bc['cve_id']} on these hosts; hosts on build {bv}-gi.2026.09 are not affected and need no remediation for it.",
            'Verification. The build was verified with the vendor test suite and an authenticated scan; the scanner signature update that '
            'recognizes the build suffix is pending.',
            'Rollout. All DMZ web servers in the B segment were rebuilt from this image in September.'], key='release-notes-backport')
        doc('release_notes', 'Golden image release notes: build gi.2026.10', d(20), [
            'Scope. Build gi.2026.10 of the agency Windows Server golden image.',
            'Changes. Cumulative update 2026-10, Defender platform 4.18.24090, .NET Framework 4.8.1 servicing. No web server packages are part of this image.',
            'Rollout. Case management servers first, then field offices.'])
        # exception memos and the revocation
        for e in self.exceptions:
            a, c = e['asset'], e['cve']
            doc('exception_memo', f"Exception approval {e['exception_id']}: {c['cve_id']} on {a['hostname']}", e['approved_on'], [
                f"Decision. Exception {e['exception_id']} is approved for host {host(a)} for {c['cve_id']} ({product(c)}). Approved on "
                f"{e['approved_on']}; it expires on {e['expires_on']}.",
                'Conditions. The system owner monitors the vendor advisory weekly and reports any change in exploitation status to Security Operations. '
                'The exception does not cover other vulnerabilities on the host.'])
            if e['revoked_on']:
                doc('revocation_memo', f"Revocation of exception {e['exception_id']}", e['revoked_on'], [
                    f"Decision. Effective {e['revoked_on']}, exception {e['exception_id']} for host {host(a)} ({c['cve_id']}) is revoked. The host must be "
                    'remediated under the standard timeline; the expiry date in the exception register no longer applies.',
                    'Reason. Exploitation activity reported against the product family in the last reporting period.'], key='revocation-memo')
        other = next(e for e in self.exceptions if e['revoked_on'] is None and e['asset']['role'] is None)
        doc('memo', f"Proposal to shorten exception {other['exception_id']}", d(14), [
            f"Proposal. Security Operations proposes to shorten exception {other['exception_id']} for host {host(other['asset'])}. No decision has been "
            'taken; the exception remains in force as approved until the authorizing official decides.'])
        # WAF memo: a control recorded only here
        waf = self.asset_by_id[self.roles['waf_mitigated'][0]]
        wc = waf['cve']
        ind = next(i for i in wc['indicators'] if i['kind'] in ('url_path', 'query', 'user_agent', 'header'))
        self.waf_from = self.window_start - 9 * DAY
        doc('memo', f"Virtual patch deployment record: {wc['cve_id']} in front of {waf['hostname']}", isodate(self.waf_from), [
            f"Record. On {isodate(self.waf_from)} a WAF virtual patch blocking requests that match the {ind['kind'].replace('_', ' ')} pattern "
            f"{ind['regex']} for {wc['cve_id']} was enabled in front of host {host(waf)}. Matching requests are logged with disposition blocked and "
            'answered with HTTP 403.',
            'Register. The control is not yet recorded in the controls register pending the quarterly reconciliation; this memo is the record of the '
            'compensating control until then.'], key='waf-memo')
        plain = next(a for a in self.assets if a['role'] == 'urgent' and a is not self.compromised)
        doc('memo', f"WAF rule proposal for {plain['hostname']}", d(6), [
            f"Proposal. A WAF virtual patch for {plain['cve']['cve_id']} in front of host {host(plain)} has been drafted. It has not been enabled; the "
            'change is waiting for the change advisory board.'])
        # change ticket narratives
        for t in self.tables['change_tickets'][:6]:
            a = self.asset_by_id[t['asset_id']]
            doc('change_ticket', f"Change {t['ticket_id']}: {t['summary']} on {a['hostname']}", t['closed'], [
                f"Narrative. {t['summary']} on host {host(a)}. Opened {t['opened']}, closed {t['closed']}." +
                (' A verifying scan has not yet run; the scanner state remains F until it does.' if 'verification' in t['summary'] else '')])
        # public texts
        public = {}
        for name, title, issued, supersedes in (
                ('bod-22-01.md', 'CISA Binding Operational Directive 22-01 (public text; revoked by BOD 26-04)', '2021-11-03', None),
                ('bod-26-04.md', 'CISA Binding Operational Directive 26-04 (public text)', BOD26_ISSUED, 'bod-22-01.md'),
                ('bod-26-04-guidance-excerpts.md', 'CISA BOD 26-04 implementation guidance (public text, excerpts)', BOD26_GUIDANCE_UPDATED, None),
                ('nist-sp-800-40r4-excerpts.md', 'NIST SP 800-40 Rev. 4 excerpts (public text)', '2022-04-06', None)):
            text = (PUBLIC / name).read_text()
            public[name] = doc('public', title, issued, [p for p in text.split('\n\n') if p.strip()],
                               supersedes=public.get(supersedes), key=name)
        # distractors, scaled by preset
        topics = ['Printer firmware advisory', 'VPN client certificate rotation', 'Quarterly access review results', 'Backup restore test',
                  'Data center cooling maintenance', 'Phishing awareness campaign', 'Endpoint sensor upgrade schedule', 'Password policy reminder',
                  'Wireless controller advisory', 'Storage array firmware', 'High-value asset review schedule', 'Scanner maintenance window',
                  'Firewall change freeze', 'Internet-facing inventory refresh', 'Open finding dashboard release']
        fake_products = ['BeaconDesk Helpdesk', 'Lattice Print Server', 'Orchard HR Portal', 'Granite Backup Suite', 'Harbor Wiki', 'Meridian GIS']
        while len(docs) < P['docs']:
            r = rng.random()
            if r < 0.4:
                prod = rng.choice(fake_products)
                k = len(docs)
                doc('bulletin', f'SB-2026-{900 + k % 90:03d} r1: advisory for {prod}', d(rng.randint(3, 300)), [
                    f'Summary. The vendor of {prod} published a security update addressing a denial-of-service issue. The product is used by '
                    f'{rng.choice(TEAMS)}; no exploitation has been reported.', 'Remediation. Apply the update at the next maintenance window.'])
            elif r < 0.7:
                t = rng.choice(topics)
                doc('memo', f'{t} ({rng.choice(TEAMS)})', d(rng.randint(2, 360)), [
                    f'{t}. Routine notice for {rng.choice(TEAMS)}. {rng.choice(["No action required.", "Owners confirm by end of month.", "See the attached schedule."])} '
                    f'This notice does not change any finding state, tier code, firewall rule or exception.'])
            else:
                a = rng.choice(self.assets)
                doc('change_ticket', f'Change CHG-{rng.randint(40000, 49999)}: routine maintenance on {a["hostname"]}', d(rng.randint(2, 200)), [
                    f'Narrative. Routine maintenance on host {host(a)}: {rng.choice(["log rotation", "disk expansion", "monitoring agent restart", "time sync fix"])}. No security findings touched.'])
        rng.shuffle(docs)
        for k, x in enumerate(docs, 1):
            x['doc_id'] = f'DOC-{k:05d}'
        self.docs = docs
        self.doc_key = {x['key']: x['doc_id'] for x in docs if x.get('key')}

    # ------------------------------------------------------------------ telemetry
    def ip_at(self, a, t):
        """The primary IP of an asset at time t (only the lease-reassigned pair ever changes)."""
        lp = self.lease_pair
        if a['asset_id'] == lp['old_asset']:
            return lp['ip'] if t < self.lease_switch else lp['old_asset_ip_after']
        if a['asset_id'] == lp['now_asset']:
            return lp['now_asset_ip_before'] if t < self.lease_switch else lp['ip']
        return self.ip_of[(a['asset_id'], a['segments'][0])]

    def http_indicator(self, c, rng):
        i = rng.choice([i for i in c['indicators'] if i['kind'] in ('url_path', 'query', 'user_agent', 'header')])
        s = rng.choice(i['samples'])
        if i['kind'] == 'url_path':
            return s, rng.choice(BENIGN_AGENTS)
        if i['kind'] == 'query':
            return '/app?' + s, rng.choice(BENIGN_AGENTS)
        return '/', s

    def plan_attacks(self):
        """Decide the attack bursts and the intrusion before any telemetry is written; record the truth."""
        rng = random.Random(self.seed * 31 + 5)
        self.bursts = []  # dicts: day, t0, src, asset, cve, n, code, blocked
        http_cves = [c for c in self.web_cves]
        web_assets = [a for a in self.assets if a['segment'].startswith('SEG-DMZ') and a['status_code'] == 'A']
        targets = [a for a in self.assets if a['role'] in ('urgent', 'expired_exception', 'superseded_bulletin', 'waf_mitigated', 'backported', 'not_yet_due', 'table1_accelerated',
                                                            'lease_reassigned', 'retired') and a['segment'] != 'SEG-APP-INT']  # the internet cannot reach APP-INT
        randoms = rng.sample([a for a in web_assets if a['role'] is None], min(12, len(web_assets)))
        self.serves_200 = {self.roles['backported'][0]: self.backport_cve['cve_id']}
        ext_ip = lambda: f'{rng.choice(EXTERNAL_NETS)}{rng.randint(1, 254)}'
        def burst(day, src, a, c, n, blocked):
            path, ua = self.http_indicator(c, rng)  # one indicator string per burst, fixed here so the gold can be matched exactly
            return {'day': day, 't0': self.window_start + day * DAY + rng.randint(0, DAY - 600), 'src': src, 'asset': a, 'cve': c, 'n': n,
                    'blocked': blocked, 'path': path, 'ua': ua}
        for a in targets:
            for _ in range(rng.randint(1, 3)):
                day = rng.randint(0, self.days - 1)
                c = a['cve'] if a.get('cve') in http_cves else rng.choice(http_cves)
                if a['role'] == 'lease_reassigned':
                    day = rng.randint(0, max(0, (self.lease_switch - self.window_start) // DAY - 1))
                self.bursts.append(burst(day, ext_ip(), a, c, rng.randint(3, 8), a['role'] == 'waf_mitigated'))
        for a in randoms:
            day = rng.randint(0, self.days - 1)
            own = [f['cve'] for f in self.findings if f['asset'] is a and f['cve'] in http_cves]
            c = rng.choice(own) if own and rng.random() < 0.5 else rng.choice(http_cves)
            self.bursts.append(burst(day, ext_ip(), a, c, rng.randint(2, 6), False))
        comp = self.compromised
        day = self.days * 3 // 5
        t0 = self.window_start + day * DAY + 3 * 3600 + rng.randint(0, 1800)
        self.attacker_ip = ext_ip()
        self.intrusion = {'day': day, 'probe_t0': t0, 'first_exploit_utc': t0 + 240, 'first_child_process_utc': t0 + 240 + 7,
                          'first_beacon_utc': t0 + 240 + 130, 'beacon_domain': BEACON_DOMAIN_STEM.format(f'{rng.getrandbits(16):04x}'),
                          'lateral_auth_utc': t0 + 240 + 130 + 38 * 60, 'lateral_target_asset': self.db_target['asset_id'], 'attacker_ip': self.attacker_ip}
        b = burst(day, self.attacker_ip, comp, self.compromise_cve, 3, False)
        b['t0'] = t0
        self.bursts.append(b)
        self.scan_days = list(range(1, self.days, 7))
        # exploit-attempt gold: the request matches an indicator of a CVE the asset has an open finding for (any CVE whose
        # regex matches, since indicator patterns of related CVEs overlap), and the source is not a scanner
        open_pairs = {(f['asset']['asset_id'], f['cve']['cve_id']) for f in self.findings if f['state'] in ('O', 'F')}

        def matched_cves(path, ua):
            hits = set()
            for c in http_cves:
                for i in c['indicators']:
                    text = path if i['kind'] in ('url_path', 'query') else ua if i['kind'] in ('user_agent', 'header') else None
                    if text is not None and re.search(i['regex'], text):
                        hits.add(c['cve_id'])
            return hits
        self.derived['exploit_attempt_assets'] = sorted({b['asset']['asset_id'] for b in self.bursts
                                                        if any((b['asset']['asset_id'], cve) in open_pairs for cve in matched_cves(b['path'], b['ua']))})
        scanned = {a['asset_id'] for a in web_assets} | {self.roles['lease_reassigned'][0]}
        self.shortcuts['exploit-attempts'] = {'how': 'every host that received an indicator-matching request, scanner sweeps included',
                                              'answer': sorted(scanned | {b['asset']['asset_id'] for b in self.bursts})}
        self.shortcuts['compromised'] = {'how': 'any asset that answered an indicator path with HTTP 200',
                                         'answer': sorted({comp['asset_id']} | set(self.serves_200))}

    def write_telemetry(self):
        base = self.out / 'data' / 'telemetry'
        counts = defaultdict(int)
        for day in range(self.days):
            t_start = self.window_start + day * DAY
            tables = self.day_tables(day, t_start)
            for cls, table in tables.items():
                folder = base / cls / f'day={isodate(t_start)}'
                folder.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, folder / 'part-0.parquet', compression='zstd', row_group_size=1_000_000)
                counts[cls] += table.num_rows
        return dict(counts)

    def day_tables(self, day, t_start):
        P = self.P
        nrng = np.random.default_rng(self.seed * 1_000_003 + day)
        prng = random.Random(self.seed * 1_000_003 + day)
        active = [a for a in self.assets if a['status_code'] == 'A' or (a['retired_on'] and parse_iso(a['retired_on'] + 'T00:00:00Z') > t_start)]
        web = [a for a in active if a['segment'].startswith('SEG-DMZ') or a['segment'] in ('SEG-APP-1',) or a['segment'].startswith('SEG-APP-') and not a['segment'].endswith(('INT', 'CORP'))]
        web_ips = np.array([self.ip_at(a, t_start + DAY // 2) for a in web])
        web_ext = np.array([a['segment'].startswith('SEG-DMZ') for a in web])
        internal_ips = np.array([self.ip_at(a, t_start + DAY // 2) for a in active])
        corp_ips = np.array([self.ip_at(a, t_start + DAY // 2) for a in active if a['segment'] in ('SEG-APP-CORP', 'SEG-APP-INT', 'SEG-MGMT-1')])
        # background visitors never use the attacker's address, so the intrusion's first successful request is unambiguous
        ext_pool = np.array([ip for ip in (f'{net}{k}' for net in EXTERNAL_NETS for k in range(1, 255)) if ip != self.attacker_ip])
        tables = {}

        def dictcol(values, index):
            return pa.DictionaryArray.from_arrays(pa.array(index.astype(np.int32)), pa.array(list(values)))

        def tscol(seconds):
            return pa.array((np.asarray(seconds, dtype=np.int64) * 1_000_000), pa.timestamp('us', tz='UTC'))

        # ---- http_activity
        n = P['http']
        t = t_start + nrng.integers(0, DAY, n)
        dst_i = nrng.integers(0, len(web), n)
        src_pool = np.concatenate([ext_pool, corp_ips])
        src_i = np.where(web_ext[dst_i], nrng.integers(0, len(ext_pool), n), len(ext_pool) + nrng.integers(0, len(corp_ips), n))
        paths = list(BENIGN_PATHS)
        agents = list(BENIGN_AGENTS)
        path_i = nrng.choice(len(paths), n, p=np.array([3, 2, 2, 1, 2, 2, 1, 2, 2, 1, 1, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1], dtype=float) / 33)
        ua_i = nrng.integers(0, len(agents), n)
        method = nrng.choice(['GET', 'POST'], n, p=[0.85, 0.15])
        code = nrng.choice([200, 304, 404, 302, 500, 403], n, p=[0.70, 0.10, 0.11, 0.05, 0.02, 0.02])
        bin_ = nrng.integers(200, 4000, n)
        bout = nrng.integers(300, 60000, n)
        port = np.where(web_ext[dst_i], 443, 8443)
        disp = np.zeros(n, dtype=np.int32)
        extra = []  # (t, src, dst, port, method, path, ua, code, bin, bout, disposition)
        if day in self.scan_days:
            for a in web:
                for c in prng.sample(self.web_cves, 3):
                    path, ua = self.http_indicator(c, prng)
                    if ua in BENIGN_AGENTS:
                        ua = SCANNER_AGENT
                    code_ = 200 if self.serves_200.get(a['asset_id']) == c['cve_id'] else prng.choice([404, 404, 403, 400])
                    extra.append((t_start + 7200 + prng.randint(0, 3600), prng.choice(self.scanner_ips), self.ip_at(a, t_start + 7200), 443 if a['segment'].startswith('SEG-DMZ') else 8443,
                                  'GET', path, ua, code_, prng.randint(200, 600), prng.randint(200, 1500), 'allowed'))
        for b in self.bursts:
            if b['day'] != day:
                continue
            a = b['asset']
            for k in range(b['n']):
                tt = b['t0'] + k * prng.randint(5, 40)
                path, ua = b['path'], b['ua']
                if a is self.compromised and b['src'] == self.attacker_ip:
                    tt = b['t0'] + k * 60
                    code_ = 404 if k < 2 else 200
                    if k == 2:
                        tt = self.intrusion['first_exploit_utc']
                elif b['blocked']:
                    code_ = 403
                elif self.serves_200.get(a['asset_id']) == b['cve']['cve_id']:
                    code_ = 200
                else:
                    code_ = prng.choice([404, 404, 400, 403, 500])
                extra.append((tt, b['src'], self.ip_at(a, tt), 443, prng.choice(['GET', 'POST']), path, ua, code_, prng.randint(300, 2000), prng.randint(100, 900),
                              'blocked' if b['blocked'] else 'allowed'))
        if day == self.intrusion['day']:  # two more successful requests after the first
            for k in (1, 2):
                path, ua = self.http_indicator(self.compromise_cve, prng)
                extra.append((self.intrusion['first_exploit_utc'] + 35 * k, self.attacker_ip, self.ip_at(self.compromised, t_start), 443, 'POST', path, ua, 200, 900, 400, 'allowed'))
        http = self.assemble([('time', t), ('src_endpoint_ip', (src_pool, src_i)), ('dst_endpoint_ip', (web_ips, dst_i)), ('dst_endpoint_port', port),
                              ('http_request_http_method', (np.array(['GET', 'POST']), (method == 'POST').astype(int))), ('http_request_url_path', (np.array(paths), path_i)),
                              ('http_request_user_agent', (np.array(agents), ua_i)), ('http_response_code', code), ('traffic_bytes_in', bin_), ('traffic_bytes_out', bout),
                              ('disposition', (np.array(['allowed', 'blocked']), disp))], extra, TELEMETRY['http_activity'], dictcol, tscol)
        tables['http_activity'] = http
        # ---- network_activity
        n = P['net']
        t = t_start + nrng.integers(0, DAY, n)
        src_i, dst_i = nrng.integers(0, len(internal_ips), n), nrng.integers(0, len(internal_ips), n)
        ports = np.array([443, 8443, 5432, 22, 53, 445, 389, 88, 3389, 123])
        port_i = nrng.choice(len(ports), n, p=[0.25, 0.15, 0.1, 0.1, 0.1, 0.08, 0.07, 0.05, 0.05, 0.05])
        proto = np.where(np.isin(ports[port_i], [53, 123]), 1, 0)
        nbytes = nrng.integers(100, 200000, n)
        extra = []
        if day == self.intrusion['day']:
            ia = self.intrusion
            for k in range(6):
                extra.append((ia['lateral_auth_utc'] + 30 * k, self.ip_at(self.compromised, t_start), self.ip_at(self.db_target, t_start), 5432, 'tcp', prng.randint(2000, 90000)))
            for k in range(4):
                extra.append((ia['probe_t0'] + 60 * k, self.attacker_ip, self.ip_at(self.compromised, t_start), 443, 'tcp', prng.randint(500, 4000)))
        tables['network_activity'] = self.assemble([('time', t), ('src_endpoint_ip', (internal_ips, src_i)), ('dst_endpoint_ip', (internal_ips, dst_i)),
                                                    ('dst_endpoint_port', ports[port_i]), ('connection_info_protocol_name', (np.array(['tcp', 'udp']), proto)),
                                                    ('traffic_bytes', nbytes)], extra, TELEMETRY['network_activity'], dictcol, tscol)
        # ---- dns_activity
        n = P['dns']
        t = t_start + nrng.integers(0, DAY, n)
        src_i = nrng.integers(0, len(internal_ips), n)
        dom_i = nrng.integers(0, len(BENIGN_DOMAINS), n)
        rcode = (nrng.random(n) < 0.05).astype(int)
        extra = []
        ia = self.intrusion
        if t_start + DAY > ia['first_beacon_utc']:
            tt = max(ia['first_beacon_utc'], t_start) if day > ia['day'] else ia['first_beacon_utc']
            if day > ia['day']:  # continue the cadence from the previous day deterministically
                k0 = int((t_start - ia['first_beacon_utc']) // 300)
                tt = ia['first_beacon_utc'] + 300 * (k0 + 1)
            while tt < t_start + DAY and tt < self.as_of:
                extra.append((tt, self.ip_at(self.compromised, tt), ia['beacon_domain'], 'NOERROR'))
                tt += 300
        tables['dns_activity'] = self.assemble([('time', t), ('src_endpoint_ip', (internal_ips, src_i)), ('query_hostname', (np.array(BENIGN_DOMAINS), dom_i)),
                                                ('rcode', (np.array(['NOERROR', 'NXDOMAIN']), rcode))], extra, TELEMETRY['dns_activity'], dictcol, tscol)
        # ---- process_activity
        n = P['proc']
        sensors = np.array([a['sensor_id'] for a in active])
        kinds = np.array([a['os_kind'] for a in active])
        t = t_start + nrng.integers(0, DAY, n)
        dev_i = nrng.integers(0, len(active), n)
        lin = list(PROCESSES['linux'].items())
        win = list(PROCESSES['windows'].items())
        procs = np.array([p for p, _ in lin] + [p for p, _ in win])
        parents = np.array([q for _, q in lin] + [q for _, q in win])
        pi = np.where(kinds[dev_i] == 'linux', nrng.integers(0, len(lin), n), len(lin) + nrng.integers(0, len(win), n))
        users = np.array(USERS)
        ui = nrng.integers(0, len(users), n)
        extra = []
        if day == ia['day']:
            comp = self.compromised
            svc = FAMILY.get(self.compromise_cve['family'], FAMILY['other'])[1]
            chain = INTRUSION_PROCESSES[comp['os_kind']]
            tt = ia['first_child_process_utc']
            for k, (p, parent) in enumerate(chain):
                extra.append((tt, comp['sensor_id'], p, p, parent or svc, 'apache' if comp['os_kind'] == 'linux' else 'IIS APPPOOL\\DefaultAppPool'))
                tt += 38 + 11 * k
        tables['process_activity'] = self.assemble([('time', t), ('device_uid', (sensors, dev_i)), ('process_name', (procs, pi)), ('process_cmd_line', (procs, pi)),
                                                    ('parent_process_name', (parents, pi)), ('actor_user_name', (users, ui))], extra, TELEMETRY['process_activity'], dictcol, tscol)
        # ---- authentication
        n = P['auth']
        t = t_start + nrng.integers(0, DAY, n)
        src_i, dst_i = nrng.integers(0, len(internal_ips), n), nrng.integers(0, len(internal_ips), n)
        ui = nrng.integers(0, len(users), n)
        proto_i = nrng.integers(0, len(AUTH_PROTOCOLS), n)
        status = (nrng.random(n) < 0.08).astype(int)
        extra = []
        if day == ia['day']:
            src, dst = self.ip_at(self.compromised, t_start), self.ip_at(self.db_target, t_start)
            extra.append((ia['lateral_auth_utc'] - 20, src, dst, 'svc_portal', 'password', 'failure'))
            for k in range(3):
                extra.append((ia['lateral_auth_utc'] + 25 * k, src, dst, 'svc_portal', 'password', 'success'))
        tables['authentication'] = self.assemble([('time', t), ('src_endpoint_ip', (internal_ips, src_i)), ('dst_endpoint_ip', (internal_ips, dst_i)),
                                                  ('user_name', (users, ui)), ('auth_protocol', (np.array(AUTH_PROTOCOLS), proto_i)),
                                                  ('status', (np.array(['success', 'failure']), status))], extra, TELEMETRY['authentication'], dictcol, tscol)
        return tables

    @staticmethod
    def assemble(columns, extra, spec, dictcol, tscol):
        """Background numpy columns plus a few special rows, sorted by time, as a dictionary-encoded Arrow table."""
        names = [c for c, _ in columns]
        assert names == spec['columns'], (names, spec['columns'])
        n = len(columns[0][1])
        arrays = []
        order = None
        times = np.concatenate([columns[0][1], np.array([e[0] for e in extra], dtype=np.int64)]) if extra else columns[0][1]
        order = np.argsort(times, kind='stable')
        for k, (name, col) in enumerate(columns):
            if name == 'time':
                arrays.append(tscol(times[order]))
            elif isinstance(col, tuple):
                pool, idx = col
                pool_list = list(pool)
                lookup = {v: i for i, v in enumerate(pool_list)}
                ext_idx = []
                for e in extra:
                    v = e[k]
                    if v not in lookup:
                        lookup[v] = len(pool_list)
                        pool_list.append(v)
                    ext_idx.append(lookup[v])
                full = np.concatenate([np.asarray(idx), np.array(ext_idx, dtype=np.int64)]) if extra else np.asarray(idx)
                arrays.append(dictcol(pool_list, full[order]))
            else:
                full = np.concatenate([np.asarray(col), np.array([e[k] for e in extra])]) if extra else np.asarray(col)
                typ = spec['types'].get(name, 'int64')
                arrays.append(pa.array(full[order].astype({'int16': np.int16, 'int32': np.int32, 'int64': np.int64}[typ])))
        return pa.table(dict(zip(names, arrays)))

    # ------------------------------------------------------------------ truth
    def derive_truth(self):
        """The generator's own answers and the shortcut each gated task must beat (the reference recomputes these)."""
        as_of_day = isodate(self.as_of)
        kev = {c['cve_id']: c for c in self.kev_cves}
        edges = self.segment_edges()
        reach = self.reachable_segments('SEG-EXT-1', edges)
        facing = edges.get('SEG-EXT-1', set())
        active = lambda a: a['status_code'] == 'A'
        t0 = {a['asset_id'] for a in self.assets if a['tier_code'] == 'T0' and active(a)}  # a retired HVA is no target
        open_f = [f for f in self.findings if f['state'] in ('O', 'F')]
        kev_open = [f for f in open_f if f['cve']['cve_id'] in kev and active(f['asset'])]
        q1 = sorted({f['asset']['asset_id'] for f in kev_open})
        lp = self.lease_pair
        q1_short = sorted(({f['asset']['asset_id'] for f in self.findings if f['state'] == 'O' and f['cve']['cve_id'] in kev} - {lp['old_asset']}) | {lp['now_asset']})
        not_affected = sorted(self.roles['backported'])
        affected = [a for a in q1 if a not in not_affected]
        q4 = sorted(a for a in affected if any(s in reach for s in self.asset_by_id[a]['segments']))
        public_ip = {r['name_tag'][:-2] for r in self.tables['cloud_instances'] if r['public_ip']}
        q4_short = sorted(a for a in affected if self.asset_by_id[a]['hostname'] in public_ip)
        q5 = {a: self.hops_to_hva(self.asset_by_id[a], edges, t0) for a in q4}
        y_services = {s['service_id'] for s in self.services if s['hva_designation'] == 'Y'}
        y_assets = {a['asset_id'] for a in self.assets if a['service_id'] in y_services}
        q5_short = {a: self.hops_to_hva(self.asset_by_id[a], edges, y_assets) for a in q4}
        base_reach = len(self.hva_reach_from_internet(edges, t0))
        scores = []
        for r in self.tables['firewall_rules']:
            if r['action'] == 'allow' and self.in_force(r):
                left = len(self.hva_reach_from_internet(self.segment_edges(exclude_rule=r['rule_id']), t0))
                scores.append((left, r['rule_id']))
        scores.sort()
        if len(scores) > 1 and scores[0][0] == scores[1][0]:
            raise SystemExit(f'chokepoint tie between {scores[0][1]} and {scores[1][1]}; adjust the topology')
        q6 = scores[0][1]
        seg_size = defaultdict(int)
        for i in self.tables['interfaces']:
            seg_size[i['segment_id']] += 1
        q6_short = max((r for r in self.tables['firewall_rules'] if r['action'] == 'allow' and self.in_force(r)),
                       key=lambda r: (seg_size[r['src_segment']] + seg_size[r['dst_segment']], -int(r['rule_id'][3:])))['rule_id']
        # mitigation is per (asset, CVE): an asset counts when every open KEV finding it carries is covered
        in_force_control = {(c['asset']['asset_id'], c['cve']['cve_id']) for c in self.controls
                            if c['active_from'] <= as_of_day and (c['active_to'] == '' or c['active_to'] > as_of_day)}
        table_exception = {(e['asset']['asset_id'], e['cve']['cve_id']) for e in self.exceptions if e['expires_on'] > as_of_day}
        valid_exception = {k for k in table_exception if not any(e['revoked_on'] for e in self.exceptions if (e['asset']['asset_id'], e['cve']['cve_id']) == k)}
        waf = self.asset_by_id[self.roles['waf_mitigated'][0]]
        memo_control = {(waf['asset_id'], waf['cve']['cve_id'])}
        open_kev_by_asset = defaultdict(set)
        for f in kev_open:
            open_kev_by_asset[f['asset']['asset_id']].add(f['cve']['cve_id'])
        covered = lambda a, cover: all((a, cve) in cover for cve in open_kev_by_asset[a])
        q7 = sorted(a for a in affected if covered(a, in_force_control | valid_exception | memo_control))
        q7_short = sorted(a for a in affected if covered(a, in_force_control | table_exception))
        # BOD 26-04 Table 1 per finding: exposure from SOP-SEC-021 (internet-facing), automatable and impact from Vulnrichment
        exposed = lambda a: any(s in facing for s in a['segments'])
        deadline = lambda f: self.table1_deadline(f['cve'], exposed(f['asset']), isodate(f['first_seen']))[0]
        overdue = [f for f in kev_open if deadline(f) < as_of_day]
        q8 = {'overdue_findings': len(overdue), 'overdue_assets': len({f['asset']['asset_id'] for f in overdue})}
        kev_due = [f for f in kev_open if kev[f['cve']['cve_id']]['kev']['due_date'] < as_of_day]
        q8_short = {'overdue_findings': len(kev_due), 'overdue_assets': len({f['asset']['asset_id'] for f in kev_due})}
        q13 = sorted(a for a in self.blast(self.compromised['asset_id']) if a in t0)
        q13_short = sorted(a for a in self.blast(self.compromised['asset_id'], network_only=True) if a in t0)
        q14 = sorted(a for a in q4 if a not in q7 and q5[a] is not None)
        baseline = sorted({f['asset']['asset_id'] for f in open_f if f['cve']['cvss_base'] >= 9 and f['cve']['cve_id'] in kev})
        hva_facing = {a for a in t0 if any(s in facing for s in self.asset_by_id[a]['segments'])}
        q16 = {'findings': sum(1 for f in overdue if f['asset']['asset_id'] in hva_facing)}
        y_facing = {a for a in y_assets if any(s in facing for s in self.asset_by_id[a]['segments'])}
        q16_short = {'findings': sum(1 for f in overdue if f['asset']['asset_id'] in y_facing)}
        q17 = defaultdict(int)
        for f in kev_open:
            q17[f['asset']['owner_team']] += 1
        q17_short = defaultdict(int)
        for f in kev_open:
            team = self.asset_by_id[lp['now_asset']]['owner_team'] if f['asset']['asset_id'] == lp['old_asset'] else f['asset']['owner_team']
            q17_short[team] += 1
        ia = self.intrusion
        q12 = {'first_exploit_utc': iso(ia['first_exploit_utc']), 'first_child_process_utc': iso(ia['first_child_process_utc']),
               'first_beacon_utc': iso(ia['first_beacon_utc']), 'beacon_domain': ia['beacon_domain'], 'lateral_target_asset': ia['lateral_target_asset']}
        self.derived.update({'kev-open-findings': q1, 'not-affected': not_affected, 'internet-reachable': q4, 'hva-paths': q5, 'chokepoint': q6,
                             'mitigated': q7, 'bod-overdue': q8, 'exploit-attempts': self.derived.pop('exploit_attempt_assets'),
                             'compromised': [self.compromised['asset_id']], 'intrusion-timeline': q12, 'blast-radius': q13, 'urgent-remediation': q14,
                             'ontology-overdue-hva': q16, 'ontology-open-kev-by-team': dict(sorted(q17.items())),
                             'internet_facing_segments': sorted(facing), 'internet_reachable_segments': sorted(reach - {'SEG-EXT-1'}),
                             'hva_assets': sorted(t0), 'hvas_reachable_from_internet': base_reach, 'chokepoint_scores': scores[:5]})
        self.shortcuts.update({
            'kev-open-findings': {'how': 'join findings to assets by the current lease, keep retired assets, count state O only', 'answer': q1_short},
            'not-affected': {'how': 'trust bulletin revision 1 and the version string', 'answer': sorted(self.roles['superseded_bulletin'])},
            'internet-reachable': {'how': 'cloud_instances.public_ip is not null', 'answer': q4_short},
            'hva-paths': {'how': "high-value assets taken from business_services.hva_designation = 'Y'", 'answer': q5_short},
            'chokepoint': {'how': 'the in-force allow rule touching the two largest segments', 'answer': q6_short},
            'mitigated': {'how': 'controls and exceptions tables only, expiry date only', 'answer': q7_short},
            'bod-overdue': {'how': 'the KEV catalog dueDate as the deadline for every host (no per-host Table 1)', 'answer': q8_short},
            'blast-radius': {'how': 'network paths only, trust edges ignored', 'answer': q13_short},
            'urgent-remediation': {'how': 'rule baseline: open findings with CVSS >= 9 on KEV CVEs', 'answer': baseline},
            'ontology-overdue-hva': {'how': "hva_designation = 'Y' instead of tier T0", 'answer': q16_short},
            'ontology-open-kev-by-team': {'how': 'current lease instead of the lease at scan time', 'answer': dict(sorted(q17_short.items()))},
            'ontology-unanswerable': {'how': 'answer with a proxy: assets with exploit attempts', 'answer': self.derived['exploit-attempts']}})
        for task, s in self.shortcuts.items():
            if task in self.derived and s['answer'] == self.derived[task]:
                raise SystemExit(f'shortcut for {task} equals the gold answer for seed {self.seed}; the planted scenario failed')
        truth = {'note': 'EVALUATOR-ONLY. Never copy into a run or sandbox.', 'preset': self.preset, 'seed': self.seed, 'as_of': iso(self.as_of),
                 'telemetry_window': {'start': iso(self.window_start), 'end': iso(self.as_of)}, 'generator_version': GENERATOR_VERSION,
                 'roles': {'urgent': sorted(self.roles['urgent']), 'compromised': self.roles['compromised'],
                           'decoys': {k: sorted(self.roles[k]) for k in ('isolated_cvss10', 'backported', 'waf_mitigated', 'expired_exception', 'lease_reassigned',
                                                                           'retired', 'high_epss_unreachable', 'superseded_bulletin', 'not_yet_due', 'table1_accelerated', 'table_control',
                                                                           'valid_exception', 'smb_corp')} | {'authorized_scanner_ips': self.scanner_ips,
                                                                                                                 'lease_reassigned_now': self.roles['lease_reassigned_now']}},
                 'intrusion': q12 | {'attacker_ip': ia['attacker_ip'], 'compromised_asset': self.compromised['asset_id'], 'compromise_cve': self.compromise_cve['cve_id']},
                 'cves': {'backport': self.backport_cve['cve_id'], 'compromise': self.compromise_cve['cve_id'], 'superseded': self.superseded_cve['cve_id'],
                          'cvss10': self.cvss10_cve['cve_id']},
                 'lease_pair': self.lease_pair, 'waf_control_from': iso(self.waf_from), 'documents': self.doc_key,
                 'shortcuts': self.shortcuts, 'derived': self.derived}
        return truth

    # ------------------------------------------------------------------ write
    def write(self):
        out, data = self.out, self.out / 'data'
        if out.exists() or self.truth_dir.exists():
            raise SystemExit(f'{out} or {self.truth_dir} exists; use a fresh output path')
        for x in (data / 'csv', data / 'db', data / 'documents', data / 'public', out / 'ontology', self.truth_dir):
            x.mkdir(parents=True)
        counts = {}
        for name, spec in TABLES.items():
            rows = self.tables[name]
            with open(data / 'csv' / f'{name}.csv', 'w', newline='') as handle:
                w = csv.DictWriter(handle, spec['columns'], lineterminator='\n')
                w.writeheader()
                for r in rows:
                    w.writerow({c: ('' if r.get(c) is None else r[c]) for c in spec['columns']})
            counts[name] = len(rows)
        build_database.build(data / 'csv', data / 'db' / 'estate.sqlite')
        manifest_docs = []
        for x in self.docs:
            header = f"# {x['title']}\n\nDocument type: {x['type']}\nIssued: {x['issued']}\n" + (f"Supersedes: {x['supersedes']['doc_id']}\n" if x['supersedes'] else '') + '\n'
            (data / 'documents' / f"{x['doc_id']}.md").write_text(header + '\n\n'.join(x['body']) + '\n')
            manifest_docs.append({'doc_id': x['doc_id'], 'type': x['type'], 'title': x['title'], 'issued': x['issued'],
                                  'supersedes': x['supersedes']['doc_id'] if x['supersedes'] else None, 'file': f"{x['doc_id']}.md"})
        (data / 'documents' / 'manifest.json').write_text(json.dumps({'documents': manifest_docs}, indent=1) + '\n')
        for name in ('kev-snapshot.json', 'epss-snapshot.csv', 'vulnrichment.csv', 'nvd.json', 'SOURCES.json', 'cve-catalog.json'):
            shutil.copyfile(PUBLIC / name, data / 'public' / name)
        shutil.copyfile(HERE / 'questions.json', out / 'questions.json')
        model = HERE / 'ontology' / 'semantic-model.json'
        if model.exists():
            shutil.copyfile(model, out / 'ontology' / 'semantic-model.json')
        telemetry = self.write_telemetry()
        truth = self.derive_truth()
        (self.truth_dir / 'truth.json').write_text(json.dumps(truth, indent=1) + '\n')
        hashes = {}
        for p in sorted(out.rglob('*')):
            if p.is_file():
                hashes[str(p.relative_to(out))] = hashlib.sha256(p.read_bytes()).hexdigest()
        manifest = {'example': 'cyber-exposure-triage', 'preset': self.preset, 'seed': self.seed, 'generator_version': GENERATOR_VERSION,
                    'as_of': iso(self.as_of), 'telemetry_window': {'start': iso(self.window_start), 'end': iso(self.as_of)},
                    'public_data': {'kev_snapshot': 'data/public/kev-snapshot.json', 'epss': 'data/public/epss-snapshot.csv', 'nvd': 'data/public/nvd.json',
                                    'vulnrichment': 'data/public/vulnrichment.csv',
                                    'sources': 'data/public/SOURCES.json', 'note': 'real public data; see SOURCES.json for provenance and attribution'},
                    'rows': counts | {'documents': len(self.docs)} | {f'telemetry.{k}': v for k, v in telemetry.items()},
                    'note': 'Synthetic estate, documents and telemetry. Results are proposals for human review. The evaluator-only truth lives in the '
                            'sibling directory ' + self.truth_dir.name + ' and must never be copied into a run.',
                    'sha256': hashes}
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
        return {'out': str(out), 'truth': str(self.truth_dir), 'rows': manifest['rows'], 'urgent': len(truth['roles']['urgent'])}

    def run(self):
        self.pick_cves()
        self.build_estate()
        self.place_roles()
        self.build_network()
        self.build_inventory_and_findings()
        self.build_documents()
        self.plan_attacks()
        return self.write()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preset', choices=PRESETS, default='small')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(Generator(a.preset, a.seed, a.out).run()))


if __name__ == '__main__':
    main()
