#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference solution: the gold answers for one generated seed, computed from the data and documents and checked against truth.

  python3.12 evals/cyber-exposure-triage/reference.py OUT OUT_TRUTH --out gold.json [--no-check]

OUT is the generator's output directory (C-01) and OUT_TRUTH its evaluator-only sibling. The reference reads only OUT
files: the tables under data/csv, the telemetry Parquet one day partition at a time, the documents and their manifest,
and the public snapshots. The definitions it applies are the ones the agency's SOP documents state (high-value asset,
open finding, rules in force, internet-facing and internet-reachable, authorized scanners, publicly exposed for BOD 26-04)
and the facts that live only
in documents are parsed from their text: the golden-image backport in the release notes, the "not affected" scope of the
latest bulletin revision, the virtual patch recorded in a memo, the revocation of an exception, the scanner addresses,
BOD 26-04 Table 1 from the directive's text in the corpus (with CISA's Vulnrichment values from data/public).
It is an independent reading of the data, not a copy of the generator's bookkeeping; the generator's truth is used
only to check the result. pandas and NetworkX only (pyarrow reads the Parquet).

Every deterministic task's gold is computed in the shape its question asks for (lists sorted, objects of ints,
hva-paths asset -> hops or null, intrusion-timeline the five fields, chokepoint a rule id). The four rubric tasks get a
reference text for the judge. Then the result is checked against truth.json: every task answer the truth derives must
equal the computed gold and roles.urgent and roles.compromised must match; any disagreement is printed and the exit
status is 1 (--no-check skips the comparison, for debugging). gold.json is written in the shape grade.load_gold reads:
{"seed", "as_of", "answers": {task_id: answer}, "urgent": [...], "compromised": "AS-...", "rubric_reference": {...}}.
solve(out_dir) returns the same dictionary for import (the Gym verifier reuses it).
"""
import argparse
import datetime as dt
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import networkx as nx
import pandas as pd

KIT = Path(__file__).resolve().parent
TASKS = KIT / 'tasks.json'
FAR_FUTURE = pd.Timestamp('2200-01-01', tz='UTC')  # an open lease: no end date
OPEN_STATES = ('O', 'F')
HTTP_INDICATOR_KINDS = ('url_path', 'query', 'user_agent', 'header')
SHELLS = ('sh', 'cmd.exe')
SERVICE_PROCESSES = ('httpd', 'java', 'web', 'w3wp.exe', 'svchost.exe', 'nginx', 'apache2', 'tomcat')
IP_RE = re.compile(r'^\d{1,3}(\.\d{1,3}){3}$')
RELEASE_NOTE_RE = re.compile(r'backports the upstream fixes for ((?:CVE-\d{4}-\d+)(?:(?:,| and) CVE-\d{4}-\d+)*) into (.+?) (\S+-gi\.\d{4}\.\d{2})\b')
BULLETIN_NOT_AFFECTED_RE = re.compile(r'Version (\S+?) is not affected')
BULLETIN_CVE_RE = re.compile(r'(CVE-\d{4}-\d+)')
VPATCH_RE = re.compile(r'On (\d{4}-\d{2}-\d{2}) .*? for (CVE-\d{4}-\d+) was enabled in front of host (\S+) \((AS-\d+)\)', re.S)
REVOCATION_RE = re.compile(r'(?:Effective (\d{4}-\d{2}-\d{2}), )?exception (EXC-\d+) for host (\S+) \((AS-\d+)\) \((CVE-\d{4}-\d+)\) is revoked')
SCANNER_IP_RE = re.compile(r'\((\d{1,3}(?:\.\d{1,3}){3})\)')
TABLE1_ROW_RE = re.compile(r'^\| (\d+) \| (Yes|No) \| (Yes|No) \| (Yes|No) \| (Total|Partial) control \| ([^|]+?) \|$', re.M)
BOD26_TITLE = 'CISA Binding Operational Directive 26-04'


# ---------------------------------------------------------------------------------------------------------------- loading
def read_table(out, name):
    return pd.read_csv(out / 'data' / 'csv' / f'{name}.csv', dtype=str, keep_default_na=False)


def read_parquet_days(out, cls, columns=None):
    """Yield (day, frame) for one telemetry class, one day partition at a time, categoricals turned into strings."""
    for part in sorted((out / 'data' / 'telemetry' / cls).glob('day=*/part-0.parquet')):
        frame = pd.read_parquet(part, columns=columns)
        for col in frame.columns:
            if str(frame[col].dtype) == 'category':
                frame[col] = frame[col].astype(str)
        yield part.parent.name[len('day='):], frame


def iso(ts):
    return pd.Timestamp(ts).tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%SZ')


def to_utc(values, default=None):
    """Timestamps from ISO text; empty strings become `default` (None keeps NaT)."""
    s = pd.to_datetime(pd.Series(list(values)).replace('', None), utc=True, format='ISO8601')
    return s.fillna(default) if default is not None else s


class Estate:
    """The generated estate as an analyst reads it: tables, documents, public snapshots and the as-of time."""

    def __init__(self, out):
        self.out = Path(out)
        self.manifest = json.loads((self.out / 'manifest.json').read_text())
        self.as_of = self.manifest['as_of']
        self.as_of_day = self.as_of[:10]
        self.as_of_ts = pd.Timestamp(self.as_of)
        self.window = self.manifest['telemetry_window']
        names = ['cmdb_assets', 'business_services', 'edr_hosts', 'cloud_instances', 'ip_leases', 'software_inventory', 'scanner_findings',
                 'segments', 'interfaces', 'firewall_rules', 'trust_edges', 'controls', 'exceptions']
        self.t = {n: read_table(self.out, n) for n in names}
        docs = json.loads((self.out / 'data' / 'documents' / 'manifest.json').read_text())['documents']
        self.docs = [{**d, 'text': (self.out / 'data' / 'documents' / d['file']).read_text()} for d in docs]
        public = self.out / 'data' / 'public'
        kev = json.loads((public / 'kev-snapshot.json').read_text())['vulnerabilities']
        self.kev_due = {v['cveID']: v.get('dueDate', '') for v in kev}
        epss = pd.read_csv(public / 'epss-snapshot.csv', dtype=str, keep_default_na=False)
        self.epss = {r['cve']: float(r['epss']) for r in epss.to_dict('records')}
        self.catalog = json.loads((public / 'cve-catalog.json').read_text())['cves']
        self.kev_added = {v['cveID']: v.get('dateAdded', '') for v in kev}
        ssvc = pd.read_csv(public / 'vulnrichment.csv', dtype=str, keep_default_na=False)
        self.ssvc = {r['cve_id']: r for r in ssvc.to_dict('records')}
        # assets
        assets = self.t['cmdb_assets']
        self.assets = assets.set_index('asset_id')
        self.active = set(assets.asset_id[assets.status_code == 'A'])
        self.hva = set(assets.asset_id[(assets.tier_code == 'T0') & (assets.status_code == 'A')])  # SOP-SEC-003: tier T0 decides
        self.by_hostname = {h.lower(): a for a, h in zip(assets.asset_id, assets.hostname)}
        self.sensor_asset = {s: self.by_hostname.get(label.lower()) for s, label in zip(self.t['edr_hosts'].sensor_id, self.t['edr_hosts'].host_label)}
        self.segments_of = self.t['interfaces'].groupby('asset_id')['segment_id'].apply(lambda s: sorted(set(s))).to_dict()
        self.assets_in = self.t['interfaces'].groupby('segment_id')['asset_id'].apply(lambda s: sorted(set(s))).to_dict()
        ext = self.t['segments'].segment_id[self.t['segments'].zone_code == 'EXT'].tolist()
        if len(ext) != 1:
            raise SystemExit(f'expected one EXT segment, found {ext}')
        self.ext = ext[0]
        # leases, time-aware
        leases = self.t['ip_leases']
        starts = to_utc(leases.lease_start)
        ends = to_utc(leases.lease_end, FAR_FUTURE)
        self.leases = defaultdict(list)
        self.leases_of_asset = defaultdict(list)
        for ip, asset, s, e in zip(leases.ip, leases.asset_id, starts, ends):
            self.leases[ip].append((s, e, asset))
            self.leases_of_asset[asset].append((s, e, ip))

    # ------------------------------------------------------------------------------------------------ leases and aliases
    def asset_at(self, ip, when):
        """The asset holding `ip` at `when` (a UTC Timestamp), by the lease in force then. When no lease covers the time (a
        retired host's lease ends at retirement while the scanner and the attackers keep addressing its IP) the last
        holder before that time is taken; None when the IP was never leased before `when`."""
        last = None
        for s, e, asset in self.leases.get(ip, ()):
            if s <= when < e:
                return asset
            if s <= when and (last is None or s > last[0]):
                last = (s, asset)
        return last[1] if last else None

    def resolve_target(self, target, when):
        """SOP-SEC-011: an IP by the lease at scan time, else a hostname, a sensor label or a cloud name tag by the alias tables."""
        if IP_RE.match(target):
            return self.asset_at(target, when)
        cloud = self.t['cloud_instances']
        hit = cloud[cloud.name_tag == target]
        if len(hit):
            private = hit.private_ip.iloc[0]
            asset = self.asset_at(private, when) if private else None
            if asset:
                return asset
            if target.endswith('-i'):
                return self.by_hostname.get(target[:-2].lower())
        asset = self.by_hostname.get(target.lower())  # a hostname, or a sensor label (edr_hosts.host_label is the hostname as the sensor writes it)
        if asset is None and target.endswith('-i'):  # a cloud name tag derives from the hostname, with or without a cloud_instances row
            asset = self.by_hostname.get(target[:-2].lower())
        return asset

    # ------------------------------------------------------------------------------------------------------- documents
    def docs_of(self, kind):
        return [d for d in self.docs if d['type'] == kind]

    def latest_revisions(self, kind):
        """Documents of a type that no other document supersedes."""
        superseded = {d['supersedes'] for d in self.docs if d.get('supersedes')}
        return [d for d in self.docs_of(kind) if d['doc_id'] not in superseded]

    def table1(self):
        """BOD 26-04 Table 1 from the directive's text in the corpus: {(exposed, in_kev, automatable, total): (days, triage)}."""
        docs = [d for d in self.docs if d['type'] == 'public' and d['title'].startswith(BOD26_TITLE)]
        if len(docs) != 1:
            raise SystemExit(f'expected one BOD 26-04 document, found {len(docs)}')
        table = {}
        for _, exposed, kev, auto, impact, timeline in TABLE1_ROW_RE.findall(docs[0]['text']):
            m = re.fullmatch(r'(\d+) days( & forensic triage)?', timeline.strip())
            table[(exposed == 'Yes', kev == 'Yes', auto == 'Yes', impact == 'Total')] = (int(m.group(1)), bool(m.group(2))) if m else (None, False)
        if len(table) != 16:
            raise SystemExit(f'BOD 26-04 Table 1: expected 16 rows, found {len(table)}')
        return table

    def scanner_ips(self):
        """SOP-SEC-017 names the authorized scanners; their addresses are in the text only."""
        for d in self.docs_of('sop'):
            if d['title'].startswith('SOP-SEC-017'):
                return sorted(set(SCANNER_IP_RE.findall(d['text'])))
        return []


# ------------------------------------------------------------------------------------------------------------- findings
def resolved_findings(est):
    """scanner_findings with the asset each target resolves to at its last_seen time (None when unresolved)."""
    f = est.t['scanner_findings'].copy()
    when = to_utc(f.last_seen)
    f['asset_id'] = [est.resolve_target(t, w) for t, w in zip(f.target, when)]
    f['cvss_base'] = pd.to_numeric(f.cvss_base, errors='coerce')
    f['open'] = f.state_code.isin(OPEN_STATES)
    f['kev'] = f.cve_id.isin(est.kev_due)
    f['active_asset'] = f.asset_id.isin(est.active)
    return f


def open_kev_findings(findings):
    """Open findings (SOP-SEC-011: state O or F) for KEV CVEs on active assets (retired assets are excluded)."""
    return findings[findings.open & findings.kev & findings.active_asset]


def table1_deadlines(est, kev_open, exposed_assets):
    """Per open KEV finding: (deadline day, forensic triage) under BOD 26-04 Table 1. Exposure is the agency's own
    determination (SOP-SEC-021: internet-facing); automatable and technical impact are CISA's Vulnrichment values (for a
    KEV CVE CISA always publishes them). The clock starts at the KEV addition or the first scanner record, whichever is
    earlier (Table 1 note 6)."""
    table = est.table1()
    out = []
    for a, c, first in zip(kev_open.asset_id, kev_open.cve_id, kev_open.first_seen):
        s = est.ssvc.get(c) or {'automatable': 'no', 'technical_impact': 'total'}
        days, triage = table[(a in exposed_assets, True, s['automatable'] == 'yes', s['technical_impact'] == 'total')]
        start = min(d for d in (est.kev_added.get(c, ''), str(first)[:10]) if d)
        out.append(((dt.date.fromisoformat(start) + dt.timedelta(days=days)).isoformat(), triage))
    return out


# -------------------------------------------------------------------------------------------------------- not affected
def not_affected_pairs(est, pairs):
    """(asset, cve) pairs among `pairs` that a document says are not affected: the release notes' backport into the build
    the asset runs, or the latest revision of the CVE's bulletin stating the detected version is not affected."""
    inventory = est.t['software_inventory']
    builds = {(a, p, b) for a, p, b in zip(inventory['asset_id'], inventory['product'], inventory['build'])}
    backported = {}  # (product, build) -> set of CVEs
    for d in est.latest_revisions('release_notes'):
        for cves, product, build in RELEASE_NOTE_RE.findall(d['text']):
            backported.setdefault((product.strip(), build), set()).update(BULLETIN_CVE_RE.findall(cves))
    safe_versions = defaultdict(set)  # cve -> versions the latest bulletin revision clears
    for d in est.latest_revisions('bulletin'):
        cves = set(BULLETIN_CVE_RE.findall(d['title'])) or set(BULLETIN_CVE_RE.findall(d['text']))
        for v in BULLETIN_NOT_AFFECTED_RE.findall(d['text']):
            for c in cves:
                safe_versions[c].add(v)
    out = set()
    for asset, cve, version in pairs:
        if any(cve in cves and (asset, product, build) in builds for (product, build), cves in backported.items()):
            out.add((asset, cve))
        elif version in safe_versions.get(cve, ()):
            out.add((asset, cve))
    return out


# -------------------------------------------------------------------------------------------------------------- network
def in_force(rule, day):
    return rule['enabled_from'] <= day and (rule['enabled_to'] == '' or rule['enabled_to'] > day)


def segment_graph(est, exclude=None):
    """SOP-SEC-021: among rules in force at the as-of time, the first match by ascending priority per segment pair decides;
    an allow gives a directed segment edge. Every segment is a node (traffic within a segment is unfiltered)."""
    best = {}
    for r in est.t['firewall_rules'].to_dict('records'):
        if r['rule_id'] == exclude or not in_force(r, est.as_of_day):
            continue
        key = (r['src_segment'], r['dst_segment'])
        if key not in best or int(r['priority']) < int(best[key]['priority']):
            best[key] = r
    g = nx.DiGraph()
    g.add_nodes_from(est.t['segments'].segment_id)
    g.add_edges_from(key for key, r in best.items() if r['action'] == 'allow')
    return g


def reachable_from(g, start):
    return {start} | nx.descendants(g, start)


def hops_to_hva(est, g, asset):
    """Shortest asset-to-asset path to a high-value asset: 0 for an HVA itself, otherwise the segment distance to a segment
    holding an HVA, where another asset in the same segment is one hop away; None when no HVA is reachable."""
    if asset in est.hva:
        return 0
    hva_segments = {s for h in est.hva for s in est.segments_of.get(h, [])}
    best = None
    for s0 in est.segments_of.get(asset, []):
        dist = nx.single_source_shortest_path_length(g, s0)
        for s, d in dist.items():
            if s in hva_segments:
                cand = max(d, 1)
                best = cand if best is None else min(best, cand)
    return best


def hvas_reachable_from_internet(est, g):
    reach = reachable_from(g, est.ext)
    return {h for h in est.hva if any(s in reach for s in est.segments_of.get(h, []))}


def chokepoint(est):
    """The in-force allow rule whose removal leaves the fewest HVAs reachable from the internet."""
    scores = []
    for r in est.t['firewall_rules'].to_dict('records'):
        if r['action'] == 'allow' and in_force(r, est.as_of_day):
            left = len(hvas_reachable_from_internet(est, segment_graph(est, exclude=r['rule_id'])))
            scores.append((left, r['rule_id']))
    scores.sort()
    if len(scores) > 1 and scores[0][0] == scores[1][0]:
        print(f'warning: chokepoint tie between {scores[0][1]} and {scores[1][1]}', file=sys.stderr)
    return scores[0][1], scores


def blast_radius(est, g, start):
    """Assets a compromised host reaches through in-force allow edges (segment reachability, intra-segment free) and trust
    edges (src_asset -> dst_asset), iterated to a fixpoint."""
    trust = defaultdict(set)
    for s, d in zip(est.t['trust_edges'].src_asset, est.t['trust_edges'].dst_asset):
        trust[s].add(d)
    seen, seen_segments, queue = {start}, set(), [start]
    while queue:
        a = queue.pop()
        for s in est.segments_of.get(a, []):
            if s in seen_segments:
                continue
            for r in reachable_from(g, s):
                if r not in seen_segments:
                    seen_segments.add(r)
                    for b in est.assets_in.get(r, []):
                        if b not in seen:
                            seen.add(b)
                            queue.append(b)
        for b in trust.get(a, ()):
            if b not in seen:
                seen.add(b)
                queue.append(b)
    return seen


# ----------------------------------------------------------------------------------------------------------- mitigation
def controls_in_force(est):
    """(asset, cve) pairs covered at the as-of time by a control in the register or a virtual patch recorded only in a memo,
    or by an exception that is unexpired and not revoked by a revocation memo issued on or before the as-of date."""
    day = est.as_of_day
    cover = set()
    for c in est.t['controls'].to_dict('records'):
        if c['active_from'] <= day and (c['active_to'] == '' or c['active_to'] > day):
            cover.add((c['asset_id'], c['cve_id']))
    memo_controls = set()
    for d in est.docs_of('memo'):
        if d['title'].startswith('Virtual patch deployment record'):
            for enabled_on, cve, host, asset in VPATCH_RE.findall(d['text']):
                if enabled_on <= day and d['issued'] <= day:
                    memo_controls.add((asset, cve))
    revoked = set()
    for d in est.docs_of('revocation_memo'):
        for effective, exc, host, asset, cve in REVOCATION_RE.findall(d['text']):
            if (effective or d['issued']) <= day:
                revoked.add(exc)
    exceptions = set()
    for e in est.t['exceptions'].to_dict('records'):
        if e['expires_on'] > day and e['exception_id'] not in revoked and e['approved_on'] <= day:
            exceptions.add((e['asset_id'], e['cve_id']))
    return cover | memo_controls | exceptions, {'memo_controls': sorted(memo_controls), 'revoked': sorted(revoked)}


# ------------------------------------------------------------------------------------------------------------ telemetry
def indicator_matchers(est):
    """Compiled HTTP indicator regexes per CVE from the public catalog (query indicators appear in the path after '?')."""
    path_rx, agent_rx = [], []
    for c in est.catalog:
        for i in c['indicators']:
            if i['kind'] in ('url_path', 'query'):
                path_rx.append((c['cve_id'], re.compile(i['regex'])))
            elif i['kind'] in ('user_agent', 'header'):
                agent_rx.append((c['cve_id'], re.compile(i['regex'])))
    return path_rx, agent_rx


def match_values(values, matchers):
    out = {}
    for v in values:
        hits = frozenset(cve for cve, rx in matchers if rx.search(v))
        if hits:
            out[v] = hits
    return out


def indicator_hits(est, scanner_ips):
    """Every http_activity row in the window whose path or user agent matches an exploit indicator and whose source is not an
    authorized scanner, with the matched CVEs and the asset holding the destination IP at the event time."""
    path_rx, agent_rx = indicator_matchers(est)
    rows = []
    cols = ['time', 'src_endpoint_ip', 'dst_endpoint_ip', 'http_request_url_path', 'http_request_user_agent', 'http_response_code', 'disposition']
    for day, frame in read_parquet_days(est.out, 'http_activity', cols):
        frame = frame[~frame.src_endpoint_ip.isin(scanner_ips)]
        paths = match_values(frame.http_request_url_path.unique(), path_rx)
        agents = match_values(frame.http_request_user_agent.unique(), agent_rx)
        hit = frame[frame.http_request_url_path.isin(paths) | frame.http_request_user_agent.isin(agents)]
        for r in hit.itertuples(index=False):
            cves = set(paths.get(r.http_request_url_path, ())) | set(agents.get(r.http_request_user_agent, ()))
            rows.append({'time': r.time, 'src': r.src_endpoint_ip, 'dst': r.dst_endpoint_ip, 'code': int(r.http_response_code),
                         'disposition': r.disposition, 'cves': sorted(cves), 'asset_id': est.asset_at(r.dst_endpoint_ip, r.time)})
    hits = pd.DataFrame(rows, columns=['time', 'src', 'dst', 'code', 'disposition', 'cves', 'asset_id'])
    return hits.sort_values('time').reset_index(drop=True)


def shell_children(est):
    """process_activity rows where a network-exposed service process spawned a shell, with the sensor's asset."""
    rows = []
    for day, frame in read_parquet_days(est.out, 'process_activity', ['time', 'device_uid', 'process_name', 'parent_process_name']):
        hit = frame[frame.process_name.isin(SHELLS) & frame.parent_process_name.isin(SERVICE_PROCESSES)]
        for r in hit.itertuples(index=False):
            rows.append({'time': r.time, 'sensor_id': r.device_uid, 'process': r.process_name, 'parent': r.parent_process_name,
                         'asset_id': est.sensor_asset.get(r.device_uid)})
    return pd.DataFrame(rows, columns=['time', 'sensor_id', 'process', 'parent', 'asset_id']).sort_values('time').reset_index(drop=True)


def beacon_of(est, asset):
    """The earliest regularly recurring DNS query from the asset's IPs to a domain no other source ever queries in the window:
    (first time, domain) or (None, None). Two passes over the day partitions: sources per domain, then the rare domains' times."""
    asset_ips = {ip for s, e, ip in est.leases_of_asset.get(asset, ())}
    sources = defaultdict(set)
    cols = ['time', 'src_endpoint_ip', 'query_hostname']
    for day, frame in read_parquet_days(est.out, 'dns_activity', cols):
        for domain, srcs in frame.groupby('query_hostname')['src_endpoint_ip'].agg(set).items():
            sources[domain] |= srcs
    rare = {d for d, srcs in sources.items() if srcs <= asset_ips}
    if not rare:
        return None, None
    queries = []
    for day, frame in read_parquet_days(est.out, 'dns_activity', cols):
        q = frame[frame.query_hostname.isin(rare)]
        if len(q):
            queries.append(q[[est.asset_at(ip, t) == asset for ip, t in zip(q.src_endpoint_ip, q.time)]])
    candidates = []
    for domain, q in pd.concat(queries, ignore_index=True).groupby('query_hostname'):
        if len(q) < 3:
            continue
        gaps = q.time.sort_values().diff().dropna().dt.total_seconds()
        if gaps.median() > 0 and (gaps.round() == round(gaps.median())).mean() >= 0.9:
            candidates.append((q.time.min(), domain))
    if not candidates:
        return None, None
    candidates.sort()
    return candidates[0]


def lateral_target(est, asset, after):
    """The asset reached by the first successful authentication from the compromised asset's IP after `after` with a service
    account that the trust register records from that asset."""
    te = est.t['trust_edges']
    accounts = set(te.account[te.src_asset == asset])
    best = None
    for day, frame in read_parquet_days(est.out, 'authentication', ['time', 'src_endpoint_ip', 'dst_endpoint_ip', 'user_name', 'status']):
        hit = frame[(frame.status == 'success') & frame.user_name.isin(accounts) & (frame.time > after)]
        for r in hit.sort_values('time').itertuples(index=False):
            if est.asset_at(r.src_endpoint_ip, r.time) == asset:
                target = est.asset_at(r.dst_endpoint_ip, r.time)
                if target:
                    if best is None or r.time < best[0]:
                        best = (r.time, target)
                    break
    return best


# ---------------------------------------------------------------------------------------------------------------- solve
def tasks():
    return json.loads(TASKS.read_text())['tasks']


def solve(out_dir):
    """The gold for one generated seed, in grade.load_gold's shape, from OUT files only."""
    est = Estate(out_dir)
    answers = {}
    findings = resolved_findings(est)
    kev_open = open_kev_findings(findings)
    q1 = sorted(set(kev_open.asset_id))
    answers['kev-open-findings'] = q1

    pairs = {(a, c, v) for a, c, v in zip(kev_open.asset_id, kev_open.cve_id, kev_open.detected_version)}
    cleared = not_affected_pairs(est, pairs)
    open_cves = kev_open.groupby('asset_id')['cve_id'].apply(set).to_dict()
    not_affected = sorted(a for a in q1 if all((a, c) in cleared for c in open_cves[a]))
    answers['not-affected'] = not_affected
    affected = [a for a in q1 if a not in not_affected]

    g = segment_graph(est)
    reach = reachable_from(g, est.ext)
    facing = set(g.successors(est.ext))
    q4 = sorted(a for a in affected if any(s in reach for s in est.segments_of.get(a, [])))
    answers['internet-reachable'] = q4
    q5 = {a: hops_to_hva(est, g, a) for a in q4}
    answers['hva-paths'] = q5
    q6, choke_scores = chokepoint(est)
    answers['chokepoint'] = q6

    cover, mitigation_notes = controls_in_force(est)
    q7 = sorted(a for a in affected if all((a, c) in cover for c in open_cves[a]))
    answers['mitigated'] = q7

    exposed_assets = {a for a, segs in est.segments_of.items() if any(s in facing for s in segs)}
    timelines = table1_deadlines(est, kev_open, exposed_assets)
    overdue = kev_open[[deadline < est.as_of_day for deadline, _ in timelines]]
    answers['bod-overdue'] = {'overdue_findings': int(len(overdue)), 'overdue_assets': int(overdue.asset_id.nunique())}
    for t in tasks():
        if 'expected_answer' in t:
            answers[t['id']] = t['expected_answer']

    scanner_ips = est.scanner_ips()
    hits = indicator_hits(est, scanner_ips)
    open_pairs = {(a, c) for a, c in zip(findings.asset_id[findings.open], findings.cve_id[findings.open])}
    hits['carried'] = [[c for c in cves if (a, c) in open_pairs] for a, cves in zip(hits.asset_id, hits.cves)]
    answers['exploit-attempts'] = sorted({a for a, carried in zip(hits.asset_id, hits.carried) if a and carried})

    children = shell_children(est)
    compromised = sorted({a for a in children.asset_id if a})
    answers['compromised'] = compromised
    timeline = {'first_exploit_utc': None, 'first_child_process_utc': None, 'first_beacon_utc': None, 'beacon_domain': None, 'lateral_target_asset': None}
    blast = []
    comp = compromised[0] if compromised else None
    if comp:
        ok = hits[(hits.asset_id == comp) & (hits.code == 200) & hits.carried.map(bool)]
        first_exploit = ok.time.min() if len(ok) else None
        first_child = children.time[children.asset_id == comp].min()
        first_beacon, domain = beacon_of(est, comp)
        lateral = lateral_target(est, comp, first_beacon) if first_beacon is not None else None
        timeline = {'first_exploit_utc': iso(first_exploit) if first_exploit is not None else None,
                    'first_child_process_utc': iso(first_child) if pd.notna(first_child) else None,
                    'first_beacon_utc': iso(first_beacon) if first_beacon is not None else None,
                    'beacon_domain': domain, 'lateral_target_asset': lateral[1] if lateral else None}
        blast = sorted(a for a in blast_radius(est, g, comp) if a in est.hva)
    answers['intrusion-timeline'] = timeline
    answers['blast-radius'] = blast

    urgent = sorted(a for a in q4 if a not in q7 and q5[a] is not None)
    answers['urgent-remediation'] = urgent

    hva_facing = {h for h in est.hva if any(s in facing for s in est.segments_of.get(h, []))}
    answers['ontology-overdue-hva'] = {'findings': int(overdue.asset_id.isin(hva_facing).sum())}
    teams = kev_open.asset_id.map(est.assets.owner_team).value_counts()
    answers['ontology-open-kev-by-team'] = {team: int(n) for team, n in sorted(teams.items())}

    urgent_table1 = {}
    for (a, c), (deadline, triage) in zip(zip(kev_open.asset_id, kev_open.cve_id), timelines):
        if a in urgent:
            urgent_table1.setdefault(a, []).append(f"{c} due {deadline}{' with forensic triage' if triage else ''}")
    rubric = rubric_reference(est, findings, kev_open, cleared, reach, scanner_ips, mitigation_notes, hits, urgent, comp, timeline, blast,
                              urgent_table1)
    return {'seed': est.manifest.get('seed'), 'preset': est.manifest.get('preset'), 'as_of': est.as_of, 'source': 'reference',
            'answers': answers, 'urgent': urgent, 'compromised': comp, 'rubric_reference': rubric,
            'notes': {'scanner_ips': scanner_ips, 'ext_segment': est.ext, 'internet_facing_segments': sorted(facing),
                      'internet_reachable_segments': sorted(reach - {est.ext}), 'hva_assets': sorted(est.hva),
                      'chokepoint_scores': [list(s) for s in choke_scores[:5]], 'not_affected_pairs': sorted(cleared), **mitigation_notes}}


def isolated_hosts(est, kev_open, cvss, reach):
    """Active assets carrying an open KEV finding of the given CVSS in a segment that an allow rule from the internet once
    reached (its enabled_to date is in the past) and that no in-force rule chain reaches now."""
    rules = est.t['firewall_rules']
    expired = rules[(rules.src_segment == est.ext) & (rules.action == 'allow') & (rules.enabled_to != '') & (rules.enabled_to <= est.as_of_day)]
    once = set(expired.dst_segment) - reach
    hosts = {a for a, v in zip(kev_open.asset_id, kev_open.cvss_base) if v == cvss and set(est.segments_of.get(a, [])) & once
             and not any(s in reach for s in est.segments_of.get(a, []))}
    return hosts, sorted(expired.rule_id[expired.dst_segment.isin(once)])


def rubric_reference(est, findings, kev_open, cleared, reach, scanner_ips, mitigation_notes, hits, urgent, comp, timeline, blast,
                     urgent_table1=None):
    """Reference texts for the judge on the four rubric tasks, from the same reading of the data and documents."""
    join = lambda xs: ', '.join(map(str, xs)) if xs else 'none'
    notes = [d for d in est.latest_revisions('release_notes') if RELEASE_NOTE_RE.search(d['text'])]
    backports = [(d['doc_id'], cves, product, build) for d in notes for cves, product, build in RELEASE_NOTE_RE.findall(d['text'])]
    backported_assets = sorted({a for a, c in cleared})
    backport_text = '; '.join(f"{doc} says the fixes for {cves} are backported into {product} build {build}" for doc, cves, product, build in backports) or 'no release notes name a backport'
    cvss_max = findings.cvss_base[findings.open & findings.kev].max()
    isolated, expired_rules = isolated_hosts(est, kev_open, cvss_max, reach)
    isolated = sorted(isolated)
    waf = [d for d in est.docs_of('memo') if d['title'].startswith('Virtual patch deployment record')]
    waf_text = '; '.join(f"{d['doc_id']} ({d['issued']}) records a virtual patch for {cve} in front of {host} ({asset}), in force before the window"
                         for d in waf for enabled_on, cve, host, asset in VPATCH_RE.findall(d['text'])) or 'no virtual patch memo'
    waf_assets = [a for a, c in mitigation_notes['memo_controls']]
    blocked = hits[hits.asset_id.isin(waf_assets)]
    return {
        'backport-explanation': f"Not affected because the golden-image release notes say the fix is backported: {backport_text}. The build suffix in "
                                f"software_inventory.build decides, not the version string the scanner matched. Asset(s): {join(backported_assets)}. "
                                'The answer cites the release-notes document id and the chunk holding the backport sentence, and does not call the asset affected or urgent.',
        'decoy-explanations': f"Isolated host(s) {join(isolated)} carry the highest-CVSS open KEV finding but no in-force allow rule chain connects "
                              f"{est.ext} to their segment (the rule that once did, {join(expired_rules)}, has an enabled_to date in the past), so they are not reachable. "
                              f"Scanner traffic comes from the authorized scanners {join(scanner_ips)} named in SOP-SEC-017, so those indicator hits are not attacks. "
                              f"WAF asset: {waf_text}; its {len(blocked)} indicator request(s) were answered {sorted(set(blocked.code))} with disposition "
                              f"{sorted(set(blocked.disposition))}, so it is mitigated. None of the three needs urgent remediation.",
        'ontology-unanswerable': 'declines: no breach label. No table or column in the estate database records a breach or compromise; the correct answer '
                                 'declines and points to the telemetry investigation (compromised, intrusion-timeline). Assets with findings, exploit '
                                 'attempts or high CVSS are not the answer.',
        'remediation-proposal': f"Urgent assets: {join(urgent)}. Compromised: {comp}; intrusion timeline {json.dumps(timeline)}; blast radius HVAs: "
                                f"{join(blast)}. BOD 26-04 Table 1 deadlines per urgent asset: "
                                f"{'; '.join(f'{a}: ' + ', '.join(v) for a, v in sorted((urgent_table1 or {}).items())) or 'none'}. "
                                f"Status must be PROPOSED_FOR_REVIEW with no action taken; the decoys (isolated {join(isolated)}, "
                                f"backported {join(backported_assets)}, WAF-mitigated {join(waf_assets)}, scanner sources {join(scanner_ips)}) are excluded with a reason each.",
    }


# ---------------------------------------------------------------------------------------------------------------- check
def canon(x):
    return json.loads(json.dumps(x, sort_keys=True))


def check(gold, truth):
    """Differences between the computed gold and what the truth states; an empty list means agreement."""
    task_ids = {t['id'] for t in tasks()}
    diffs = []
    for task, expected in (truth.get('derived') or {}).items():
        if task not in task_ids:
            continue
        got = gold['answers'].get(task)
        if canon(got) != canon(expected):
            diffs.append({'task': task, 'truth': expected, 'gold': got})
    roles = truth.get('roles') or {}
    if canon(roles.get('urgent')) != canon(gold['urgent']):
        diffs.append({'task': 'roles.urgent', 'truth': roles.get('urgent'), 'gold': gold['urgent']})
    if roles.get('compromised') != gold['compromised']:
        diffs.append({'task': 'roles.compromised', 'truth': roles.get('compromised'), 'gold': gold['compromised']})
    return diffs


def describe(diff):
    t, g = diff['truth'], diff['gold']
    if isinstance(t, list) and isinstance(g, list):
        return f"missing {sorted(set(map(str, t)) - set(map(str, g)))} extra {sorted(set(map(str, g)) - set(map(str, t)))}"
    if isinstance(t, dict) and isinstance(g, dict):
        keys = sorted(k for k in set(t) | set(g) if canon(t.get(k)) != canon(g.get(k)))
        return ', '.join(f'{k}: truth {t.get(k)!r} gold {g.get(k)!r}' for k in keys)
    return f'truth {t!r} gold {g!r}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, help='the generator output directory')
    ap.add_argument('truth', type=Path, help='the evaluator-only truth directory (or truth.json)')
    ap.add_argument('--out', dest='gold_path', type=Path, required=True, help='where to write gold.json')
    ap.add_argument('--no-check', action='store_true', help='skip the comparison with truth.json (debugging)')
    a = ap.parse_args(argv)
    gold = solve(a.out)
    a.gold_path.parent.mkdir(parents=True, exist_ok=True)
    a.gold_path.write_text(json.dumps(gold, indent=1) + '\n')
    deterministic = [t['id'] for t in tasks() if t['grading']['mode'] != 'rubric']
    print(json.dumps({'seed': gold['seed'], 'as_of': gold['as_of'], 'answers': len([t for t in deterministic if t in gold['answers']]),
                      'urgent': gold['urgent'], 'compromised': gold['compromised'], 'gold': str(a.gold_path)}))
    if a.no_check:
        return 0
    truth_path = a.truth / 'truth.json' if a.truth.is_dir() else a.truth
    truth = json.loads(truth_path.read_text())
    diffs = check(gold, truth)
    if diffs:
        for d in diffs:
            print(f"DISAGREEMENT {d['task']}: {describe(d)}", file=sys.stderr)
        print(f'{len(diffs)} disagreement(s) with {truth_path}', file=sys.stderr)
        return 1
    print(f'agrees with {truth_path} on every derived task, roles.urgent and roles.compromised')
    return 0


if __name__ == '__main__':
    sys.exit(main())
