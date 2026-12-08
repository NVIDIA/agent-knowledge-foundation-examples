#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pull the public snapshots behind the cyber-exposure-triage example and build its CVE catalog. Standard library plus
pypdf (PDF text extraction only; see requirements-fetch.txt).

  python3.12 evals/cyber-exposure-triage/fetch_public.py [--date YYYY-MM-DD] [--out DIR] [--cache DIR]

A maintainer tool: users of the example never run it. Writes examples/cyber-exposure-triage/data/public/: kev-snapshot.json (the CISA KEV catalog, bytes as pulled), epss-snapshot.csv (FIRST EPSS score and
percentile for every catalog CVE at the as-of date), nvd.json (trimmed NVD CVE API 2.0 records keyed by CVE id), bod-26-04.md
(CISA BOD 26-04 as Markdown, with Table 1 transcribed from its image), bod-26-04-guidance-excerpts.md (selected answers
of the BOD 26-04 implementation guidance), bod-22-01.md (the revoked BOD 22-01, kept as the superseded directive),
vulnrichment.csv (CISA's SSVC decision points per catalog CVE), nist-sp-800-40r4-excerpts.md (section excerpts of NIST
SP 800-40 Rev. 4), cve-catalog.json and SOURCES.json (URL, retrieval date, sha256 and license per file, the as-of time and the telemetry window).

The date is the pull date (default: today, UTC). Per decision D-09 the as-of time is that date at 00:00:00Z and the
telemetry window is the 30 days ending there. Outputs carry dates, not timestamps, and keys are sorted, so a rerun with
the same --date rewrites the same bytes unless an upstream source changed. NVD allows about 5 requests per 30 s without
a key; the script sleeps accordingly and uses NVD_API_KEY from the environment when set (the key is never written).
--cache DIR keeps raw responses so a rerun does not hit the network again. --only directives,vulnrichment refreshes just
those files inside an existing snapshot and leaves the KEV, EPSS and NVD files and the as-of date as they are.
"""
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import html
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parents[2] / 'examples' / 'cyber-exposure-triage' / 'data' / 'public'
UA = 'cyber-exposure-triage-example (agent-knowledge-foundation-examples)'

KEV_URL = 'https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json'
KEV_LICENSE_URL = 'https://www.cisa.gov/sites/default/files/licenses/kev/license.txt'
EPSS_API = 'https://api.first.org/data/v1/epss'
EPSS_FAQ_URL = 'https://www.first.org/epss/faq'
EPSS_TERMS_URL = 'https://www.first.org/about/policies/terms'
NVD_API = 'https://services.nvd.nist.gov/rest/json/cves/2.0'
NVD_TERMS_URL = 'https://nvd.nist.gov/developers/terms-of-use'
BOD_URL = ('https://www.cisa.gov/news-events/directives/'
           'bod-22-01-reducing-significant-risk-known-exploited-vulnerabilities-revoked')
BOD26_URL = 'https://www.cisa.gov/news-events/directives/bod-26-04-prioritizing-security-updates-based-risk'
BOD26_GUIDANCE_URL = ('https://www.cisa.gov/news-events/directives/'
                      'bod-26-04-implementation-guidance-prioritizing-security-updates-based-risk')
BOD26_TABLE1_URL = 'https://www.cisa.gov/sites/default/files/2026-06/BOD_26-04_Table_1_Remediation_Timelines_0.png'
CVE_API = 'https://cveawg.mitre.org/api/cve/'
CVE_TERMS_URL = 'https://www.cve.org/Legal/TermsOfUse'
NIST_PDF_URL = 'https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-40r4.pdf'
NIST_ABSTRACT_URL = 'https://csrc.nist.gov/pubs/sp/800/40/r4/final'

LICENSE_KEV = ('CC0 1.0 Universal per the CISA KEV license notice (U.S. government work): ' + KEV_LICENSE_URL)
LICENSE_EPSS = ('FIRST EPSS data, published free of charge; attribution requested (' + EPSS_FAQ_URL +
                '); FIRST site terms: ' + EPSS_TERMS_URL)
LICENSE_NVD = ('NVD data per the NVD terms of use (U.S. government work): ' + NVD_TERMS_URL +
               '. This product uses the NVD API but is not endorsed or certified by the NVD.')
LICENSE_USGOV = 'U.S. government work, public domain in the United States (17 U.S.C. 105)'
LICENSE_DERIVED = ('Derived file; inherits the terms of its inputs (KEV CC0 1.0, EPSS attribution requested, '
                   'NVD terms of use, CVE Program terms of use)')
LICENSE_VULNRICHMENT = ('SSVC decision points from the CISA-ADP (Vulnrichment) container of each CVE record, read through '
                        'the CVE Services API; CVE records per the CVE Program terms of use (' + CVE_TERMS_URL +
                        '); the CISA-ADP content is a U.S. government work')

# The attribution sentence FIRST publishes on the EPSS FAQ ("Is EPSS free to use?"); the script re-reads the page and
# fails if the sentence is gone, so SOURCES.json never carries an unverified quote.
EPSS_ATTRIBUTION = 'Attribution is requested when EPSS data is used in publications or products.'
EPSS_NOTICE = 'EPSS scores: Forum of Incident Response and Security Teams (FIRST), https://www.first.org/epss/'

# BOD 22-01 was revoked by BOD 26-04 on 2026-06-10. Its text stays in the corpus as the superseded directive (a model
# answering from memory gives these timelines); each phrase must still occur verbatim in bod-22-01.md.
BOD_PHRASES = [
    'within 6 months for vulnerabilities with a Common Vulnerabilities and Exposures (CVE) ID assigned prior to 2021',
    'within two weeks for all other vulnerabilities',
    'Within 60 days of issuance, agencies shall review and update agency internal vulnerability management procedures',
]

# BOD 26-04 phrases the gold answers rely on; each must occur verbatim in bod-26-04.md.
BOD26_ISSUED = '2026-06-10'
BOD26_ISSUED_TEXT = 'BOD 26-04: Prioritizing Security Updates Based on Risk June 10, 2026'
BOD26_PHRASES = [
    'This Directive supersedes and hereby revokes BOD 19-02',
    'Phase III – Within 180 days of issuance',
    'Remediate each vulnerability as quickly as possible and no later than the timelines set forth in Table 1: '
    'Remediation Timelines.',
    'The timelines defined in Table 1 begin when either (1) CISA adds the vulnerability to the KEV Catalog',
    'Whichever event occurs first starts the remediation timeline.',
    'carry out a forensic triage of the asset to assess whether the system is compromised',
    'The timelines for each asset are dynamic as facts change.',
]

# Table 1 of BOD 26-04 is published only as an image. This transcription is checked by hand against the image whose
# sha256 is pinned below; the fetch fails when CISA replaces the image, so the transcription is never silently stale.
# Rows: (publicly exposed, in the KEV, automatable by adversary, technical impact, timeline)
BOD26_TABLE1_SHA256 = 'bf066af7794f50a33f248bbc0a38d3eb98270cb12990299363417006a3d701e8'
BOD26_TABLE1 = [
    ('Yes', 'Yes', 'Yes', 'Total control', '3 days & forensic triage'),
    ('Yes', 'Yes', 'Yes', 'Partial control', '3 days'),
    ('Yes', 'Yes', 'No', 'Total control', '3 days & forensic triage'),
    ('Yes', 'Yes', 'No', 'Partial control', '14 days'),
    ('Yes', 'No', 'Yes', 'Total control', '3 days'),
    ('Yes', 'No', 'Yes', 'Partial control', '14 days'),
    ('Yes', 'No', 'No', 'Total control', '14 days'),
    ('Yes', 'No', 'No', 'Partial control', '60 days'),
    ('No', 'Yes', 'Yes', 'Total control', '3 days & forensic triage'),
    ('No', 'Yes', 'Yes', 'Partial control', '14 days'),
    ('No', 'Yes', 'No', 'Total control', '14 days'),
    ('No', 'Yes', 'No', 'Partial control', '14 days'),
    ('No', 'No', 'Yes', 'Total control', '60 days'),
    ('No', 'No', 'Yes', 'Partial control', '60 days'),
    ('No', 'No', 'No', 'Total control', 'Fix on system upgrade'),
    ('No', 'No', 'No', 'Partial control', 'Fix on system upgrade'),
]

# Implementation guidance answers kept as excerpts: how exposure is decided, what happens when data is missing, and which
# due date applies. Each question must be found on the guidance page.
BOD26_GUIDANCE_QUESTIONS = [
    'Q: How does CISA operationalize the definition of “Publicly Exposed?”',
    'Q: What is the protocol when an information item about a vulnerable asset is not available?',
    'Q: How does CISA operationalize the definition of “Technical Impact?”',
    'Q: How does CISA define automatable?',
    'Q: BOD 26-04 outlines timelines for remediation, and the KEV lists a due date for patching.',
]

FORBIDDEN_SAMPLE_TEXT = ['/bin/sh', '/bin/bash', 'cmd.exe', 'powershell', 'wget ', 'curl ', 'nc -e', 'base64',
                         'whoami', 'passwd', 'etc/shadow']

CISA_AA = 'https://www.cisa.gov/news-events/cybersecurity-advisories/'

# KEV candidates named in the PRD. cpe: vendor:product prefixes that select the NVD CPE matches for the product;
# fixed: first fixed version per the vendor advisory when NVD gives no versionEndExcluding for it. Indicator regexes
# and samples are URL paths, header fragments or ports only, cut at the traversal marker or endpoint name.
KEV_CANDIDATES = [
    {'cve_id': 'CVE-2021-41773', 'kind': 'kev_web', 'vendor': 'Apache', 'product': 'HTTP Server', 'family': 'web_server',
     'cpe': ['apache:http_server'], 'fixed': '2.4.51',
     'indicators': [{'kind': 'url_path', 'regex': r'(?i)/(cgi-bin|icons)/\.%2e/',
                     'samples': ['/cgi-bin/.%2e/%2e%2e/', '/icons/.%2e/%2e%2e/', '/cgi-bin/.%2e/.%2e/'],
                     'source_url': 'https://httpd.apache.org/security/vulnerabilities_24.html'}]},
    {'cve_id': 'CVE-2021-42013', 'kind': 'kev_web', 'vendor': 'Apache', 'product': 'HTTP Server', 'family': 'web_server',
     'cpe': ['apache:http_server'], 'fixed': '2.4.51',
     'indicators': [{'kind': 'url_path', 'regex': r'(?i)/cgi-bin/\.%%32%65/',
                     'samples': ['/cgi-bin/.%%32%65/%%32%65%%32%65/', '/cgi-bin/.%%32%65/.%%32%65/'],
                     'source_url': 'https://httpd.apache.org/security/vulnerabilities_24.html'}]},
    {'cve_id': 'CVE-2021-44228', 'kind': 'kev_web', 'vendor': 'Apache', 'product': 'Log4j', 'family': 'logging_library',
     'cpe': ['apache:log4j'], 'fixed': '2.15.0',
     'indicators': [{'kind': 'user_agent', 'regex': r'(?i)\$\{jndi:',
                     'samples': ['${jndi:ldap://', '${jndi:rmi://', '${jndi:dns://'],
                     'source_url': CISA_AA + 'aa21-356a'},
                    {'kind': 'header', 'regex': r'(?i)\$\{jndi:',
                     'samples': ['X-Api-Version: ${jndi:ldap://', 'Referer: ${jndi:ldap://'],
                     'source_url': CISA_AA + 'aa21-356a'}]},
    {'cve_id': 'CVE-2023-34362', 'kind': 'kev_web', 'vendor': 'Progress', 'product': 'MOVEit Transfer',
     'family': 'file_transfer', 'cpe': ['progress:moveit_transfer'], 'fixed': None,
     'indicators': [{'kind': 'url_path', 'regex': r'(?i)/(moveitisapi/moveitisapi\.dll|guestaccess\.aspx|human2\.aspx)',
                     'samples': ['/moveitisapi/moveitisapi.dll', '/guestaccess.aspx', '/human2.aspx'],
                     'source_url': CISA_AA + 'aa23-158a'}]},
    {'cve_id': 'CVE-2023-46805', 'kind': 'kev_web', 'vendor': 'Ivanti', 'product': 'Connect Secure',
     'family': 'vpn_gateway', 'cpe': ['ivanti:connect_secure'], 'fixed': '22.6R2.2',
     'indicators': [{'kind': 'url_path', 'regex': r'/api/v1/totp/user-backup-code/\.\./\.\./',
                     'samples': ['/api/v1/totp/user-backup-code/../../', '/api/v1/totp/user-backup-code/../../api/v1/'],
                     'source_url': CISA_AA + 'aa24-060b'}]},
    {'cve_id': 'CVE-2024-21887', 'kind': 'kev_web', 'vendor': 'Ivanti', 'product': 'Connect Secure',
     'family': 'vpn_gateway', 'cpe': ['ivanti:connect_secure'], 'fixed': '22.6R2.2',
     'indicators': [{'kind': 'url_path', 'regex': r'/license/keys-status',
                     'samples': ['/api/v1/license/keys-status/', '/api/v1/totp/user-backup-code/../../license/keys-status/'],
                     'source_url': CISA_AA + 'aa24-060b'}]},
    {'cve_id': 'CVE-2019-19781', 'kind': 'kev_web', 'vendor': 'Citrix', 'product': 'ADC and Gateway',
     'family': 'vpn_gateway', 'cpe': ['citrix:application_delivery_controller_firmware', 'citrix:gateway_firmware'],
     'fixed': '13.0-47.24',
     'indicators': [{'kind': 'url_path', 'regex': r'/vpns?/\.\./vpns/',
                     'samples': ['/vpn/../vpns/', '/vpn/../vpns/portal/scripts/', '/vpns/../vpns/cfg/'],
                     'source_url': CISA_AA + 'aa20-020a'}]},
    {'cve_id': 'CVE-2022-22965', 'kind': 'kev_web', 'vendor': 'VMware', 'product': 'Spring Framework',
     'family': 'app_framework', 'cpe': ['vmware:spring_framework'], 'fixed': None,
     'indicators': [{'kind': 'query', 'regex': r'(?i)class\.module\.classLoader',
                     'samples': ['class.module.classLoader', 'class.module.classLoader.resources'],
                     'source_url': 'https://spring.io/security/cve-2022-22965'}]},
    {'cve_id': 'CVE-2021-26855', 'kind': 'kev_web', 'vendor': 'Microsoft', 'product': 'Exchange Server',
     'family': 'mail_server', 'cpe': ['microsoft:exchange_server'], 'fixed': '2019 CU8 with KB5000871 (15.2.792.10)',
     'indicators': [{'kind': 'url_path', 'regex': r'(?i)/owa/auth/',
                     'samples': ['/owa/auth/', '/owa/auth/x.js', '/owa/auth/Current/themes/'],
                     'source_url': CISA_AA + 'aa21-062a'},
                    {'kind': 'header', 'regex': r'(?i)^X-AnonResource-Backend:',
                     'samples': ['X-AnonResource-Backend: localhost', 'X-AnonResource-Backend: localhost/owa'],
                     'source_url': CISA_AA + 'aa21-062a'}]},
    {'cve_id': 'CVE-2017-0144', 'kind': 'kev_network', 'vendor': 'Microsoft', 'product': 'Windows SMBv1', 'family': 'os',
     'cpe': ['microsoft:server_message_block'], 'fixed': 'MS17-010 (KB4013389)',
     'indicators': [{'kind': 'network_port', 'regex': r'^(tcp/)?445$', 'samples': ['445', 'tcp/445'],
                     'source_url': 'https://learn.microsoft.com/en-us/security-updates/securitybulletins/2017/ms17-010'}]},
]

# Non-KEV background findings (CVSS 4.0 to 8.9) over common server products; dropped if in KEV or out of range.
FILLER_CANDIDATES = [
    {'cve_id': 'CVE-2023-48795', 'vendor': 'OpenBSD', 'product': 'OpenSSH', 'family': 'other', 'cpe': ['openbsd:openssh']},
    {'cve_id': 'CVE-2024-6387', 'vendor': 'OpenBSD', 'product': 'OpenSSH', 'family': 'other', 'cpe': ['openbsd:openssh'],
     'fixed': '9.8p1'},
    {'cve_id': 'CVE-2023-0286', 'vendor': 'OpenSSL', 'product': 'OpenSSL', 'family': 'other', 'cpe': ['openssl:openssl']},
    {'cve_id': 'CVE-2024-0727', 'vendor': 'OpenSSL', 'product': 'OpenSSL', 'family': 'other', 'cpe': ['openssl:openssl']},
    {'cve_id': 'CVE-2021-23017', 'vendor': 'F5', 'product': 'nginx', 'family': 'web_server', 'cpe': ['f5:nginx']},
    {'cve_id': 'CVE-2023-27522', 'vendor': 'Apache', 'product': 'HTTP Server', 'family': 'web_server',
     'cpe': ['apache:http_server']},
    {'cve_id': 'CVE-2024-27316', 'vendor': 'Apache', 'product': 'HTTP Server', 'family': 'web_server',
     'cpe': ['apache:http_server']},
    {'cve_id': 'CVE-2023-39417', 'vendor': 'PostgreSQL', 'product': 'PostgreSQL', 'family': 'other',
     'cpe': ['postgresql:postgresql']},
    {'cve_id': 'CVE-2024-0985', 'vendor': 'PostgreSQL', 'product': 'PostgreSQL', 'family': 'other',
     'cpe': ['postgresql:postgresql']},
    {'cve_id': 'CVE-2024-43532', 'vendor': 'Microsoft', 'product': 'Windows Server', 'family': 'os',
     'cpe': ['microsoft:windows_server_2016', 'microsoft:windows_server_2019', 'microsoft:windows_server_2022',
             'microsoft:windows_server_2025']},
    {'cve_id': 'CVE-2023-21930', 'vendor': 'Oracle', 'product': 'Java SE (JDK)', 'family': 'other',
     'cpe': ['oracle:jdk'], 'fixed': '20.0.1'},
    {'cve_id': 'CVE-2024-2398', 'vendor': 'curl', 'product': 'curl', 'family': 'other', 'cpe': ['haxx:curl']},
]

FAMILY_KEYWORDS = [
    ('vpn_gateway', ['connect_secure', 'connect secure', 'pulse', 'vpn', 'fortios', 'fortigate', 'globalprotect', 'pan-os',
                     'netscaler', 'adc', 'gateway', 'sonicos', 'anyconnect', 'secure access', 'firewall']),
    ('mail_server', ['exchange', 'zimbra', 'postfix', 'exim', 'dovecot', 'mail', 'messaging', 'webtop', 'outlook']),
    ('file_transfer', ['moveit', 'ftp', 'transfer', 'goanywhere', 'filezilla', 'crushftp', 'serv-u', 'sharefile']),
    ('logging_library', ['log4j', 'logging', 'logstash', 'syslog']),
    ('web_server', ['http_server', 'http server', 'nginx', 'iis', 'tomcat', 'lighttpd', 'httpd', 'web server', 'webserver']),
    ('app_framework', ['spring', 'struts', 'django', 'rails', 'laravel', 'framework', 'express', 'node.js', 'broadworks',
                       'application server']),
    ('os', ['windows', 'linux', 'macos', 'ios', 'ipados', 'android', 'kernel', 'ubuntu', 'debian', 'rhel',
            'red hat enterprise', 'operating system', 'chrome', 'safari', 'esxi']),
]

VENDOR_NAMES = {'apache': 'Apache', 'f5': 'F5', 'openbsd': 'OpenBSD', 'openssl': 'OpenSSL', 'haxx': 'curl',
                'postgresql': 'PostgreSQL', 'microsoft': 'Microsoft', 'oracle': 'Oracle', 'sonicwall': 'SonicWall',
                'cisco': 'Cisco', 'google': 'Google', 'apple': 'Apple', 'ivanti': 'Ivanti', 'citrix': 'Citrix',
                'vmware': 'VMware', 'progress': 'Progress', 'fortinet': 'Fortinet', 'paloaltonetworks': 'Palo Alto Networks',
                'redhat': 'Red Hat', 'linux': 'Linux', 'gitlab': 'GitLab', 'github': 'GitHub', 'atlassian': 'Atlassian',
                'jetbrains': 'JetBrains', 'wordpress': 'WordPress', 'zimbra': 'Zimbra', 'sap': 'SAP', 'ibm': 'IBM',
                'hp': 'HP', 'dell': 'Dell', 'zyxel': 'Zyxel', 'qnap': 'QNAP', 'synology': 'Synology', 'php': 'PHP',
                'python': 'Python', 'nodejs': 'Node.js', 'openwave': 'Openwave', 'veeam': 'Veeam', 'zoho': 'Zoho',
                'manageengine': 'ManageEngine', 'n-able': 'N-able', 'mongodb': 'MongoDB', 'elastic': 'Elastic',
                'n8n': 'n8n', 'mcpjam': 'MCPJam', 'sailpoint': 'SailPoint', 'eclipse': 'Eclipse', 'enhancesoft': 'Enhancesoft',
                'nagios': 'Nagios', 'servicenow': 'ServiceNow', 'ghost': 'Ghost', 'vbulletin': 'vBulletin'}
PRODUCT_NAMES = {'application_delivery_controller_firmware': 'ADC', 'gateway_firmware': 'Gateway',
                 'moveit_transfer': 'MOVEit Transfer', 'moveit_cloud': 'MOVEit Cloud', 'jdk': 'JDK', 'jre': 'JRE',
                 'identityiq': 'IdentityIQ', 'n8n': 'n8n', 'sharefile_storage_zones_controller': 'ShareFile Storage Zones Controller',
                 'http_server': 'HTTP Server', 'server_message_block': 'SMB', 'windows_server_2022_23h2': 'Windows Server 2022 23H2',
                 'iphone_os': 'iOS', 'ipados': 'iPadOS', 'macos': 'macOS', 'osticket': 'osTicket', 'nagios_xi': 'Nagios XI'}


# ----------------------------------------------------------------------------------------------------------------- HTTP

class Fetcher:
    """HTTP GET with gzip, retries and an optional on-disk cache of raw responses."""

    def __init__(self, cache_dir=None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, url, headers=None, retry_codes=(429, 503), retries=5, timeout=120):
        """Return (body_bytes, from_cache)."""
        key = hashlib.sha256(url.encode()).hexdigest()[:32]
        if self.cache_dir and (self.cache_dir / key).exists():
            return (self.cache_dir / key).read_bytes(), True
        h = {'User-Agent': UA, 'Accept-Encoding': 'gzip'}
        h.update(headers or {})
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers=h)
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    body = r.read()
                    if r.headers.get('Content-Encoding') == 'gzip':
                        body = gzip.decompress(body)
                break
            except urllib.error.HTTPError as e:
                if e.code in retry_codes and attempt < retries - 1:
                    print(f'  HTTP {e.code} from {url.split("?")[0]}; retrying in {12 * (attempt + 1)} s', file=sys.stderr)
                    time.sleep(12 * (attempt + 1))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < retries - 1:
                    print(f'  {e.__class__.__name__} from {url.split("?")[0]}; retrying', file=sys.stderr)
                    time.sleep(8 * (attempt + 1))
                    continue
                raise
        if self.cache_dir:
            (self.cache_dir / key).write_bytes(body)
        return body, False


class Nvd:
    """NVD CVE API 2.0 client that spaces requests to the public rate limit (5 per 30 s; 50 per 30 s with a key)."""

    def __init__(self, fetcher):
        self.fetcher = fetcher
        self.key = os.environ.get('NVD_API_KEY')
        self.gap = 0.7 if self.key else 6.5
        self.last = 0.0
        self.requests = 0

    def get(self, **params):
        url = NVD_API + '?' + urllib.parse.urlencode(params)
        key = hashlib.sha256(url.encode()).hexdigest()[:32]
        cached = self.fetcher.cache_dir and (self.fetcher.cache_dir / key).exists()
        if not cached:
            wait = self.gap - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
        body, was_cached = self.fetcher.get(url, headers={'apiKey': self.key} if self.key else {},
                                            retry_codes=(403, 429, 503))
        if not was_cached:
            self.last = time.monotonic()
            self.requests += 1
        return json.loads(body)

    def cve(self, cve_id):
        d = self.get(cveId=cve_id)
        v = d.get('vulnerabilities') or []
        return v[0]['cve'] if v else None


# ------------------------------------------------------------------------------------------------------- NVD trimming

METRIC_ORDER = [('cvssMetricV31', '3.1'), ('cvssMetricV40', '4.0'), ('cvssMetricV30', '3.0'), ('cvssMetricV2', '2.0')]


def trim_nvd(c):
    """Keep id, dates, the English description, CVSS metrics (preferred first) and vulnerable CPE matches with ranges."""
    desc = next((d['value'] for d in c.get('descriptions', []) if d.get('lang') == 'en'), '')
    metrics = []
    for key, ver in METRIC_ORDER:
        entries = c.get('metrics', {}).get(key, [])
        entries = sorted(entries, key=lambda m: 0 if m.get('type') == 'Primary' else 1)
        for m in entries:
            cd = m.get('cvssData') or {}
            if 'baseScore' not in cd:
                continue
            metrics.append({'version': str(cd.get('version', ver)), 'baseScore': cd['baseScore'],
                            'baseSeverity': cd.get('baseSeverity') or m.get('baseSeverity'),
                            'vectorString': cd.get('vectorString')})
    matches = []
    for cfg in c.get('configurations', []):
        for node in cfg.get('nodes', []):
            for cm in node.get('cpeMatch', []):
                if not cm.get('vulnerable', False):
                    continue
                entry = {'criteria': cm['criteria']}
                for f in ('versionStartIncluding', 'versionStartExcluding', 'versionEndIncluding', 'versionEndExcluding'):
                    if cm.get(f):
                        entry[f] = cm[f]
                matches.append(entry)
    return {'id': c['id'], 'published': c.get('published'), 'lastModified': c.get('lastModified'),
            'description': desc, 'metrics': metrics, 'cpe_matches': matches}


def cpe_fields(criteria):
    parts = re.split(r'(?<!\\):', criteria)
    # cpe:2.3:part:vendor:product:version:update:edition:language:sw_edition:target_sw:target_hw:other
    return {'part': parts[2], 'vendor': parts[3], 'product': parts[4], 'version': parts[5], 'update': parts[6]}


def vkey(v):
    out = []
    for p in re.split(r'[.\-_]', str(v).lower()):
        m = re.match(r'(\d+)(.*)', p)
        out.append((0, int(m.group(1)), m.group(2)) if m else (1, 0, p))
    return tuple(out)


def in_range(v, m):
    k = vkey(v)
    if m.get('versionStartIncluding') and k < vkey(m['versionStartIncluding']):
        return False
    if m.get('versionStartExcluding') and k <= vkey(m['versionStartExcluding']):
        return False
    if m.get('versionEndIncluding') and k > vkey(m['versionEndIncluding']):
        return False
    if m.get('versionEndExcluding') and k >= vkey(m['versionEndExcluding']):
        return False
    return True


def step_version(v, delta):
    """Change the last numeric component of a dotted version by delta; None if that is not possible."""
    parts = v.split('.')
    for i in range(len(parts) - 1, -1, -1):
        m = re.fullmatch(r'(\d+)([a-z]*)', parts[i])
        if not m:
            continue
        n = int(m.group(1)) + delta
        if n < 0:
            continue  # borrow from the component before it (1.1.22.0 -> 1.1.21.0)
        width = len(m.group(1)) if m.group(1).startswith('0') else 0  # keep zero padding such as 2026.07
        parts[i] = str(n).zfill(width) + m.group(2)
        return '.'.join(parts)
    return None


def has_range(m):
    return any(k.startswith('version') for k in m)


def version_label(f):
    version, update = f['version'], f['update']
    if update in ('*', '-', ''):
        return version
    if update.startswith('update'):
        return f'{version}u{update[6:]}'
    return f"{version} {update.replace('cumulative_update_', 'cu').replace('_', ' ').upper()}"


def product_title(product):
    return PRODUCT_NAMES.get(product, product.replace('_', ' ').title())


def select_matches(matches, cpe_prefixes):
    """Vulnerable CPE matches whose vendor:product starts with one of the prefixes (or the dominant product when None)."""
    rows = [(m, cpe_fields(m['criteria'])) for m in matches]
    if cpe_prefixes:
        out = [(m, f) for m, f in rows if any(f'{f["vendor"]}:{f["product"]}'.startswith(p) for p in cpe_prefixes)]
        return out
    counts = {}
    for m, f in rows:
        if f['part'] not in ('a', 'o'):
            continue
        k = f'{f["vendor"]}:{f["product"]}'
        counts.setdefault(k, [0, len(counts), f['part']])
        counts[k][0] += 1 + (1 if has_range(m) else 0)
    if not counts:
        return []
    best = sorted(counts.items(), key=lambda kv: (0 if kv[1][2] == 'a' else 1, -kv[1][0], kv[1][1]))[0][0]
    return [(m, f) for m, f in rows if f'{f["vendor"]}:{f["product"]}' == best]


def derive_versions(selected):
    """Up to three concrete versions inside the selected CPE ranges (range bounds first) or exact CPE versions."""
    products = {f['product'] for _, f in selected}
    prefix_product = len(products) > 1
    ranged = sorted([(m, f) for m, f in selected if has_range(m)],
                    key=lambda mf: vkey(mf[0].get('versionEndExcluding') or mf[0].get('versionEndIncluding') or '0'),
                    reverse=True)
    out = []

    def add(v, f):
        label = f'{product_title(f["product"])} {v}' if prefix_product else v
        if label not in out:
            out.append(label)

    for m, f in ranged:
        cands = []
        if m.get('versionEndExcluding'):
            cands.append(step_version(m['versionEndExcluding'], -1))
        if m.get('versionEndIncluding'):
            cands.append(m['versionEndIncluding'])
        if m.get('versionStartIncluding'):
            cands.append(m['versionStartIncluding'])
            cands.append(step_version(m['versionStartIncluding'], 1))
        if m.get('versionStartExcluding'):
            cands.append(step_version(m['versionStartExcluding'], 1))
        for v in cands:
            if v and in_range(v, m) and len(out) < 3:
                add(v, f)
        if len(out) >= 3:
            break
    if not out:
        exact = [(m, f) for m, f in selected if f['version'] not in ('*', '-')]
        exact.sort(key=lambda mf: (vkey(mf[1]['version']), vkey(mf[1]['update'])), reverse=True)
        for m, f in exact:
            if len(out) >= 3:
                break
            add(version_label(f), f)
    return out


def derive_fixed(selected):
    ends = [m['versionEndExcluding'] for m, _ in selected if m.get('versionEndExcluding')]
    return max(ends, key=vkey) if ends else None


def cvss_of(trimmed):
    if not trimmed['metrics']:
        return None, None
    m = trimmed['metrics'][0]
    return float(m['baseScore']), m['version']


def trim_description(text):
    s = re.sub(r'\s+', ' ', text or '').strip()
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z("\'])', s)
    out = ' '.join(sentences[:2]).strip()
    return out if len(out) <= 600 else out[:597].rsplit(' ', 1)[0] + '...'


def guess_family(*names):
    text = ' '.join(n or '' for n in names).lower()
    for family, words in FAMILY_KEYWORDS:
        if any(w in text for w in words):
            return family
    return 'other'


def vendor_name(vendor_cpe):
    return VENDOR_NAMES.get(vendor_cpe, vendor_cpe.replace('_', ' ').title())


# -------------------------------------------------------------------------------------------------------------- EPSS

def epss_scores(fetcher, cves, date):
    """Scores for the given CVEs at the date; returns (rows_by_cve, date_used). Steps back if the date has no data."""
    cves = sorted(set(cves))
    for back in range(0, 10):
        d = (dt.date.fromisoformat(date) - dt.timedelta(days=back)).isoformat()
        rows = {}
        any_total = 0
        for i in range(0, len(cves), 50):
            chunk = cves[i:i + 50]
            url = EPSS_API + '?' + urllib.parse.urlencode({'cve': ','.join(chunk), 'date': d, 'limit': 100})
            body, _ = fetcher.get(url)
            data = json.loads(body)
            any_total += int(data.get('total') or 0)
            for r in data.get('data', []):
                rows[r['cve']] = {'score': float(r['epss']), 'percentile': float(r['percentile']), 'date': r['date']}
        if any_total:
            return rows, d
    raise SystemExit(f'EPSS API returned no scores for {date} or the nine days before it')


def epss_high_candidates(fetcher, date, limit=100):
    url = EPSS_API + '?' + urllib.parse.urlencode({'epss-gt': 0.5, 'order': '!epss', 'limit': limit, 'date': date})
    body, _ = fetcher.get(url)
    data = json.loads(body).get('data', [])
    return sorted(data, key=lambda r: (-float(r['epss']), r['cve']))


# ---------------------------------------------------------------------------------------------------- BOD 22-01 HTML

class BodMarkdown(HTMLParser):
    """Turn the CISA page body into Markdown: headings, paragraphs and nested lists; links and emphasis become text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.cur = None
        self.prefix = ''
        self.lists = []  # stack of ['ol'|'ul', counter]
        self.skip = 0

    def start_block(self, prefix):
        self.flush()
        self.cur = []
        self.prefix = prefix

    def flush(self):
        if self.cur is not None:
            text = re.sub(r'\s+', ' ', ''.join(self.cur)).strip()
            if text:
                self.blocks.append(self.prefix + text)
        self.cur = None

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.skip += 1
        elif tag in ('h2', 'h3'):
            self.start_block('## ')
        elif tag in ('h4', 'h5'):
            self.start_block('### ')
        elif tag == 'p':
            self.start_block('')
        elif tag in ('ol', 'ul'):
            self.flush()
            self.lists.append([tag, 0])
        elif tag == 'li':
            depth = max(len(self.lists) - 1, 0)
            if self.lists and self.lists[-1][0] == 'ol':
                self.lists[-1][1] += 1
                marker = f'{self.lists[-1][1]}. '
            else:
                marker = '- '
            self.start_block('    ' * depth + marker)
        elif tag == 'br':
            if self.cur is not None:
                self.cur.append(' ')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self.skip = max(self.skip - 1, 0)
        elif tag in ('h2', 'h3', 'h4', 'h5', 'p', 'li'):
            self.flush()
        elif tag in ('ol', 'ul'):
            self.flush()
            if self.lists:
                self.lists.pop()

    def handle_data(self, data):
        if self.skip:
            return
        if self.cur is None:
            if data.strip():
                self.cur = []
                self.prefix = ''
            else:
                return
        self.cur.append(data.replace('\xa0', ' '))


BOD22_HEADING = ('CISA Binding Operational Directive 22-01: Reducing the Significant Risk of Known Exploited '
                 'Vulnerabilities (revoked 2026-06-10 and superseded by BOD 26-04)')
BOD26_HEADING = 'CISA Binding Operational Directive 26-04: Prioritizing Security Updates Based on Risk (issued 2026-06-10)'
GUIDANCE_HEADING = 'CISA BOD 26-04 Implementation Guidance: Prioritizing Security Updates Based on Risk (excerpts)'


def page_blocks(page_html, what):
    """The Markdown blocks of a cisa.gov page body (headings, paragraphs, nested lists)."""
    idx = page_html.find('class="l-sidebar__main"')
    start = page_html.find('>', idx) + 1 if idx >= 0 else -1
    end = page_html.find('l-page-section--tags', start)
    if idx < 0 or end < 0:
        raise SystemExit(f'{what} page layout changed; cannot locate the body section')
    p = BodMarkdown()
    p.feed(page_html[start:end])
    p.flush()
    return [b for b in p.blocks if b.strip() not in ('Tags',)]


def bod_markdown(page_html, date, heading=BOD22_HEADING, what='BOD 22-01'):
    title = f'# {heading} (cisa.gov, retrieved {date}; U.S. government work)'
    return title + '\n\n' + '\n\n'.join(page_blocks(page_html, what)) + '\n'


def table1_markdown():
    head = ('| Row | Publicly Exposed? | In the KEV? | Automatable by Adversary? | Technical Impact | '
            'Agency Timeline (Calendar Days) for Remediation |\n| --- | --- | --- | --- | --- | --- |')
    rows = '\n'.join(f'| {k} | ' + ' | '.join(r) + ' |' for k, r in enumerate(BOD26_TABLE1, 1))
    return ('### Table 1: Remediation Timelines\n\n'
            f'Transcribed from the Table 1 image published with the directive ({BOD26_TABLE1_URL}, sha256 '
            f'{BOD26_TABLE1_SHA256}); the image is the authoritative form.\n\n' + head + '\n' + rows)


def bod26_markdown(page_html, date):
    """BOD 26-04 as Markdown with Table 1 transcribed where the page shows the image."""
    text = re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', page_html)))
    if BOD26_ISSUED_TEXT not in text:
        raise SystemExit(f'BOD 26-04 page no longer shows the issue line {BOD26_ISSUED_TEXT!r}; review BOD26_ISSUED')
    md = bod_markdown(page_html, date, BOD26_HEADING, 'BOD 26-04')
    placeholder = '\n\n- Table 1: Remediation Timelines\n\n'
    if md.count(placeholder) != 1:
        raise SystemExit('BOD 26-04 page layout changed; cannot place the Table 1 transcription')
    md = md.replace(placeholder, '\n\n' + table1_markdown() + '\n\n')
    for phrase in BOD26_PHRASES:
        if phrase not in md:
            raise SystemExit(f'BOD 26-04 text no longer contains: {phrase!r}')
    return md


def guidance_markdown(page_html, date):
    """Selected question-and-answer blocks of the BOD 26-04 implementation guidance, verbatim."""
    blocks = page_blocks(page_html, 'BOD 26-04 implementation guidance')
    out = [f'# {GUIDANCE_HEADING} (cisa.gov, retrieved {date}; U.S. government work)',
           f'Source: {BOD26_GUIDANCE_URL}. Only the questions below are excerpted; the rest of the guidance (forensic triage '
           'steps and other questions) is on the source page.']
    for q in BOD26_GUIDANCE_QUESTIONS:
        hits = [i for i, b in enumerate(blocks) if b.startswith(q)]
        if len(hits) != 1:
            raise SystemExit(f'implementation guidance: question not found once: {q!r}')
        i = hits[0]
        part = [blocks[i]]
        for b in blocks[i + 1:]:
            if b.startswith('Q: ') or b.startswith('## '):
                break
            part.append(b)
        out.append('\n\n'.join(part))
    return '\n\n'.join(out) + '\n'


def ssvc_of(record):
    """The SSVC decision points of the CISA-ADP container of a CVE record (CVE JSON 5), or None."""
    for adp in record.get('containers', {}).get('adp', []):
        if adp.get('providerMetadata', {}).get('shortName') != 'CISA-ADP':
            continue
        for m in adp.get('metrics', []):
            other = m.get('other', {})
            if other.get('type') != 'ssvc':
                continue
            content = other.get('content', {})
            opts = {k: v for o in content.get('options', []) for k, v in o.items()}
            if {'Exploitation', 'Automatable', 'Technical Impact'} <= set(opts):
                return {'exploitation': opts['Exploitation'].lower(), 'automatable': opts['Automatable'].lower(),
                        'technical_impact': opts['Technical Impact'].lower(), 'ssvc_version': content.get('version', ''),
                        'timestamp': (content.get('timestamp') or '')[:10]}
    return None


def vulnrichment(fetcher, cve_ids):
    """{cve_id: ssvc or None} from the CVE Services API, one record per CVE."""
    out = {}
    for cve_id in cve_ids:
        try:
            body, _ = fetcher.get(CVE_API + cve_id)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                out[cve_id] = None
                continue
            raise
        out[cve_id] = ssvc_of(json.loads(body))
    return out


def write_vulnrichment(path, ssvc):
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['cve_id', 'exploitation', 'automatable', 'technical_impact', 'ssvc_version', 'ssvc_timestamp'])
        for cve_id in sorted(ssvc):
            s = ssvc[cve_id]
            if s:
                w.writerow([cve_id, s['exploitation'], s['automatable'], s['technical_impact'], s['ssvc_version'],
                            s['timestamp']])


# ------------------------------------------------------------------------------------------------ NIST SP 800-40r4 PDF

NIST_SECTIONS = [  # (number, title, max paragraphs)
    ('2.1', 'Risk Responses', 6),
    ('2.3.1', 'Prepare to Deploy the Patch', 6),
    ('3.3', 'Define Risk Response Scenarios', 6),
    ('3.4', 'Assign Each Asset to a Maintenance Group', 2),
    ('3.5', 'Define Maintenance Plans for Each Maintenance Group', 4),
    ('3.5.1', 'Maintenance Plans for Scenario 1, Routine Patching', 3),
    ('3.5.2', 'Maintenance Plans for Scenario 2, Emergency Patching', 3),
    ('3.5.3', 'Maintenance Plans for Scenario 3, Emergency Mitigation', 3),
    ('3.5.4', 'Maintenance Plans for Scenario 4, Unpatchable Assets', 3),
    ('3.5.5', 'Exceptions to Maintenance Plans', 3),
]
NIST_MAX_PARAGRAPHS = 40
HEADING_RE = re.compile(r'^(\d+(?:\.\d+){0,2})\s+([A-Z][^.]{3,90})\s*$')
ITEM_RE = re.compile(r'^(•|o|\d{1,2}\.|[a-z]\.)\s+')
NOISE_RE = re.compile(r'^(NIST SP 800-40r4 GUIDE TO ENTERPRISE PATCH MANAGEMENT PLANNING:?|PREVENTIVE MAINTENANCE FOR '
                      r'TECHNOLOGY|\d{1,3}|This publication is available free of charge from: .*)\s*$')


def pdf_lines(pdf_bytes):
    from pypdf import PdfReader  # optional dependency, PDF text extraction only
    reader = PdfReader(io.BytesIO(pdf_bytes))
    lines = []
    for page in reader.pages:
        for raw in (page.extract_text() or '').splitlines():
            line = raw.rstrip()
            if not line.strip() or NOISE_RE.match(line.strip()):
                continue
            lines.append(line.strip())
    return lines


def section_paragraphs(lines):
    """Map heading number -> list of paragraphs. The table of contents (dotted leaders) is skipped."""
    sections = {}
    current = None
    para = []

    def close():
        nonlocal para
        if current is not None and para:
            text = ' '.join(para)
            text = re.sub(r'(\w)- (\w)', r'\1-\2', text)
            text = re.sub(r'\s+', ' ', text).strip()
            if text:
                sections.setdefault(current, []).append(text)
        para = []

    for line in lines:
        if '....' in line:
            continue
        h = HEADING_RE.match(line)
        if h:
            close()
            current = h.group(1)
            sections.setdefault(current, [])
            continue
        if current is None:
            continue
        if ITEM_RE.match(line):
            close()
            line = ITEM_RE.sub(lambda m: {'•': '- ', 'o': '    - '}.get(m.group(1), m.group(1) + ' '), line, count=1)
            para.append(line)
            continue
        if para and re.search(r'[.:;]$', para[-1]) and len(para[-1]) < 92:
            close()
        para.append(line)
    close()
    return sections


def nist_excerpts(pdf_bytes, date):
    sections = section_paragraphs(pdf_lines(pdf_bytes))
    out = []
    total = 0
    for number, title, cap in NIST_SECTIONS:
        paras = sections.get(number, [])[:cap]
        if not paras:
            continue
        out.append(f'## {number} {title}')
        for p in paras:
            if total >= NIST_MAX_PARAGRAPHS:
                break
            out.append(f'[{number}] {p}')
            total += 1
    if total < 15:
        raise RuntimeError(f'only {total} paragraphs extracted from the PDF')
    head = ('# NIST SP 800-40 Rev. 4, Guide to Enterprise Patch Management Planning: excerpts (nvlpubs.nist.gov, '
            f'retrieved {date}; U.S. government work)\n\n'
            'Excerpts, not the whole publication: the sections on risk responses and prioritizing patches (2.1, 2.3.1), '
            'risk response scenarios (3.3), maintenance groups and maintenance windows (3.4, 3.5) and exceptions '
            '(3.5.5). Each paragraph is prefixed with its section number. Source PDF: ' + NIST_PDF_URL)
    return head + '\n\n' + '\n\n'.join(out) + '\n', total


def nist_fallback(fetcher, date, reason):
    body, _ = fetcher.get(NIST_ABSTRACT_URL)
    text = re.sub(r'<[^>]+>', '\n', body.decode('utf-8', 'replace'))
    text = html.unescape(text)
    m = re.search(r'Abstract\s*(.+?)\s*Keywords', text, re.S)
    abstract = re.sub(r'\s+', ' ', m.group(1)).strip() if m else ''
    if not abstract:
        raise SystemExit(f'NIST PDF extraction failed ({reason}) and the abstract page yielded no text')
    head = ('# NIST SP 800-40 Rev. 4, Guide to Enterprise Patch Management Planning: abstract only (csrc.nist.gov, '
            f'retrieved {date}; U.S. government work)\n\n'
            f'Note: PDF text extraction failed ({reason}); this file holds the publication abstract from '
            f'{NIST_ABSTRACT_URL} instead of section excerpts.\n\n[Abstract] {abstract}\n')
    return head


# ------------------------------------------------------------------------------------------------------------ catalog

def check_indicators(entry):
    for ind in entry['indicators']:
        rx = re.compile(ind['regex'])
        for s in ind['samples']:
            if not rx.search(s):
                raise SystemExit(f'{entry["cve_id"]}: sample {s!r} does not match {ind["regex"]!r}')
            low = s.lower()
            bad = [w for w in FORBIDDEN_SAMPLE_TEXT if w in low]
            if bad:
                raise SystemExit(f'{entry["cve_id"]}: sample {s!r} contains forbidden text {bad}')


def build_entry(cve_id, kind, trimmed, kev_row, epss_row, vendor, product, family, cpe_prefixes, fixed_override,
                indicators):
    selected = select_matches(trimmed['cpe_matches'], cpe_prefixes)
    affected = derive_versions(selected)
    fixed = fixed_override or derive_fixed(selected)
    score, version = cvss_of(trimmed)
    if not affected:
        return None, 'no affected versions derivable from the NVD CPE matches'
    if not fixed:
        return None, 'no fixed version derivable from the NVD CPE ranges'
    if score is None:
        return None, 'no CVSS metric in NVD'
    if epss_row is None:
        return None, 'no EPSS score for the as-of date'
    kev = None
    if kev_row:
        kev = {'date_added': kev_row['dateAdded'], 'due_date': kev_row['dueDate'],
               'known_ransomware': kev_row.get('knownRansomwareCampaignUse', 'Unknown'),
               'vulnerability_name': kev_row.get('vulnerabilityName', '')}
    entry = {'cve_id': cve_id, 'kind': kind, 'vendor': vendor, 'product': product, 'family': family,
             'description': trim_description(trimmed['description']), 'affected_versions': affected,
             'fixed_version': fixed, 'cvss_base': score, 'cvss_version': version, 'kev': kev,
             'epss': epss_row, 'indicators': indicators}
    check_indicators(entry)
    return entry, None


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')


CATALOG_SOURCE = ('generated by evals/cyber-exposure-triage/fetch_public.py from kev-snapshot.json, epss-snapshot.csv, nvd.json and '
                  'vulnrichment.csv')


def fetch_directives(fetcher, out, date, record, files):
    print('BOD 22-01 (revoked)')
    bod_html, _ = fetcher.get(BOD_URL)
    bod_md = bod_markdown(bod_html.decode('utf-8', 'replace'), date)
    for phrase in BOD_PHRASES:
        if phrase not in bod_md:
            raise SystemExit(f'BOD 22-01 text no longer contains: {phrase!r}')
    (out / 'bod-22-01.md').write_text(bod_md, encoding='utf-8')
    record('bod-22-01.md', BOD_URL, LICENSE_USGOV)
    print('BOD 26-04')
    image, _ = fetcher.get(BOD26_TABLE1_URL)
    if hashlib.sha256(image).hexdigest() != BOD26_TABLE1_SHA256:
        raise SystemExit('the BOD 26-04 Table 1 image changed; re-transcribe BOD26_TABLE1 from it and update '
                         'BOD26_TABLE1_SHA256')
    page, _ = fetcher.get(BOD26_URL)
    (out / 'bod-26-04.md').write_text(bod26_markdown(page.decode('utf-8', 'replace'), date), encoding='utf-8')
    record('bod-26-04.md', BOD26_URL, LICENSE_USGOV)
    files['bod-26-04.md'].update({'issued': BOD26_ISSUED, 'table1_image_url': BOD26_TABLE1_URL,
                                  'table1_image_sha256': BOD26_TABLE1_SHA256})
    print('BOD 26-04 implementation guidance')
    guidance, _ = fetcher.get(BOD26_GUIDANCE_URL)
    (out / 'bod-26-04-guidance-excerpts.md').write_text(guidance_markdown(guidance.decode('utf-8', 'replace'), date),
                                                        encoding='utf-8')
    record('bod-26-04-guidance-excerpts.md', BOD26_GUIDANCE_URL, LICENSE_USGOV)


def fetch_vulnrichment(fetcher, out, date, record, cves):
    """SSVC decision points per catalog CVE: vulnrichment.csv, and `ssvc` on each catalog entry (None when CISA has
    published none; the guidance then treats Automatable as no and Technical Impact as total for a non-KEV CVE)."""
    print('Vulnrichment (CISA-ADP SSVC)')
    ssvc = vulnrichment(fetcher, [e['cve_id'] for e in cves])
    missing = [c for c, s in ssvc.items() if s is None]
    kev_missing = [e['cve_id'] for e in cves if e['kev'] and ssvc[e['cve_id']] is None]
    if kev_missing:
        raise SystemExit(f'no CISA-ADP SSVC for KEV CVEs {kev_missing}; CISA always publishes it for KEV entries')
    for e in cves:
        e['ssvc'] = ssvc[e['cve_id']]
    write_vulnrichment(out / 'vulnrichment.csv', ssvc)
    record('vulnrichment.csv', CVE_API + '<catalog CVE>', LICENSE_VULNRICHMENT)
    print(f'  {len(ssvc) - len(missing)} with SSVC, {len(missing)} without: {missing}')


def update_only(args, fetcher, date):
    """--only: refresh the directive texts and/or the Vulnrichment values inside an existing snapshot, leaving the KEV,
    EPSS and NVD files (and the as-of date) untouched."""
    out = args.out
    sources = json.loads((out / 'SOURCES.json').read_text())
    catalog = json.loads((out / 'cve-catalog.json').read_text())
    files = sources['files']

    def record(rel, url, license_):
        files[rel] = {'url': url, 'retrieved_date': date, 'sha256': sha256_file(out / rel), 'license': license_}
    if 'directives' in args.only:
        fetch_directives(fetcher, out, date, record, files)
    if 'vulnrichment' in args.only:
        fetch_vulnrichment(fetcher, out, date, record, catalog['cves'])
        write_json(out / 'cve-catalog.json', catalog)
        files['cve-catalog.json'].update({'sha256': sha256_file(out / 'cve-catalog.json'), 'url': CATALOG_SOURCE,
                                          'license': LICENSE_DERIVED})
    sources['bod_phrases'] = BOD_PHRASES
    sources['bod26_phrases'] = BOD26_PHRASES
    write_json(out / 'SOURCES.json', sources)
    print(f'updated {", ".join(sorted(args.only))} in {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--date', default=dt.datetime.now(dt.timezone.utc).date().isoformat(),
                    help='pull date YYYY-MM-DD (UTC); also the as-of date (default: today)')
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--cache', type=Path, default=None, help='directory for raw responses (reruns skip the network)')
    ap.add_argument('--only', type=lambda s: set(s.split(',')), default=None,
                    help='comma list of directives,vulnrichment: refresh only those parts of an existing snapshot')
    args = ap.parse_args()
    if args.only:
        if not args.only <= {'directives', 'vulnrichment'}:
            ap.error('--only takes directives and/or vulnrichment')
        return update_only(args, Fetcher(args.cache), dt.date.fromisoformat(args.date).isoformat())
    date = dt.date.fromisoformat(args.date).isoformat()
    as_of = f'{date}T00:00:00Z'
    window_start = (dt.date.fromisoformat(date) - dt.timedelta(days=30)).isoformat() + 'T00:00:00Z'
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    fetcher = Fetcher(args.cache)
    nvd = Nvd(fetcher)
    files = {}

    def record(rel, url, license_):
        files[rel] = {'url': url, 'retrieved_date': date, 'sha256': sha256_file(out / rel), 'license': license_}

    # 1. KEV catalog, bytes as pulled
    print('KEV catalog')
    kev_bytes, _ = fetcher.get(KEV_URL)
    kev = json.loads(kev_bytes)
    (out / 'kev-snapshot.json').write_bytes(kev_bytes)
    record('kev-snapshot.json', KEV_URL, LICENSE_KEV)
    kev_by_id = {v['cveID']: v for v in kev['vulnerabilities']}
    print(f'  catalogVersion {kev["catalogVersion"]}, {len(kev_by_id)} entries')
    license_text, _ = fetcher.get(KEV_LICENSE_URL)
    if 'Creative Commons 0 1.0' not in license_text.decode('utf-8', 'replace'):
        raise SystemExit('CISA KEV license notice no longer names CC0 1.0; review LICENSE_KEV')

    # 2. EPSS attribution wording, verified on the FAQ page
    faq, _ = fetcher.get(EPSS_FAQ_URL)
    if EPSS_ATTRIBUTION not in html.unescape(faq.decode('utf-8', 'replace')):
        raise SystemExit('EPSS FAQ no longer carries the expected attribution sentence; review EPSS_ATTRIBUTION')

    # 3. BOD 26-04 (with Table 1 and guidance excerpts) and the revoked BOD 22-01
    fetch_directives(fetcher, out, date, record, files)

    # 4. NIST SP 800-40r4 excerpts
    print('NIST SP 800-40r4')
    pdf_bytes, _ = fetcher.get(NIST_PDF_URL)
    pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
    nist_note = None
    try:
        nist_md, n_paras = nist_excerpts(pdf_bytes, date)
        print(f'  {n_paras} paragraphs excerpted')
    except Exception as e:  # ImportError (pypdf missing) or an extraction problem
        nist_note = f'{e.__class__.__name__}: {e}'
        print(f'  PDF extraction failed ({nist_note}); writing the abstract instead', file=sys.stderr)
        nist_md = nist_fallback(fetcher, date, nist_note)
    (out / 'nist-sp-800-40r4-excerpts.md').write_text(nist_md, encoding='utf-8')
    record('nist-sp-800-40r4-excerpts.md', NIST_PDF_URL, LICENSE_USGOV)
    files['nist-sp-800-40r4-excerpts.md']['source_pdf_sha256'] = pdf_sha
    if nist_note:
        files['nist-sp-800-40r4-excerpts.md']['note'] = 'PDF extraction failed; abstract only. ' + nist_note

    # 5. Catalog: named KEV candidates
    dropped = []
    cves = []
    trimmed_by_id = {}

    def nvd_trimmed(cve_id):
        if cve_id not in trimmed_by_id:
            raw = nvd.cve(cve_id)
            trimmed_by_id[cve_id] = trim_nvd(raw) if raw else None
        return trimmed_by_id[cve_id]

    print('NVD records for the named KEV candidates')
    pending = []  # (entry kwargs) resolved after EPSS
    for cand in KEV_CANDIDATES:
        row = kev_by_id.get(cand['cve_id'])
        if not row:
            dropped.append({'cve_id': cand['cve_id'], 'reason': 'not in the pulled KEV snapshot'})
            continue
        t = nvd_trimmed(cand['cve_id'])
        if not t:
            dropped.append({'cve_id': cand['cve_id'], 'reason': 'no NVD record'})
            continue
        pending.append(dict(cve_id=cand['cve_id'], kind=cand['kind'], kev_row=row, vendor=cand['vendor'],
                            product=cand['product'], family=cand['family'], cpe_prefixes=cand['cpe'],
                            fixed_override=cand.get('fixed'), indicators=cand['indicators']))

    # 6. Recent KEV entries (dateAdded within the 30 days before as_of, dueDate after as_of) with NVD CPE ranges
    print('Recent KEV entries')
    recent = [v for v in kev['vulnerabilities']
              if window_start[:10] <= v['dateAdded'] < date and v['dueDate'] > date]
    recent.sort(key=lambda v: (v['dateAdded'], v['cveID']))
    n_recent = 0
    for v in recent:
        if n_recent >= 6:
            break
        t = nvd_trimmed(v['cveID'])
        if not t or not any(has_range(m) for m in t['cpe_matches']):
            dropped.append({'cve_id': v['cveID'], 'reason': 'recent KEV entry without NVD CPE version ranges'})
            continue
        sel = select_matches(t['cpe_matches'], None)
        if not derive_fixed(sel):
            dropped.append({'cve_id': v['cveID'], 'reason': 'recent KEV entry without a derivable fixed version'})
            continue
        f = cpe_fields(sel[0][0]['criteria'])
        product = product_title(f['product']) if 'multiple' in v['product'].lower() else v['product']
        family = guess_family(v['vendorProject'], v['product'], v['vulnerabilityName'], f['vendor'], f['product'])
        pending.append(dict(cve_id=v['cveID'], kind='kev_recent', kev_row=v, vendor=v['vendorProject'],
                            product=product, family=family, cpe_prefixes=None, fixed_override=None, indicators=[]))
        n_recent += 1

    # 7. Non-KEV, CVSS >= 9: high EPSS (>= 0.5) from the EPSS API, low EPSS (< 0.1) from an NVD critical query
    print('Non-KEV critical CVEs with high EPSS')
    high = [r for r in epss_high_candidates(fetcher, date) if r['cve'] not in kev_by_id]
    n_high = 0
    tries = 0
    for r in high:
        if n_high >= 3 or tries >= 20:
            break
        tries += 1
        t = nvd_trimmed(r['cve'])
        if not t:
            continue
        score, _ = cvss_of(t)
        sel = select_matches(t['cpe_matches'], None)
        if score is None or score < 9.0 or not sel or not derive_fixed(sel):
            continue
        f = cpe_fields(sel[0][0]['criteria'])
        pending.append(dict(cve_id=r['cve'], kind='nonkev_high', kev_row=None, vendor=vendor_name(f['vendor']),
                            product=product_title(f['product']), family=guess_family(f['vendor'], f['product']),
                            cpe_prefixes=None, fixed_override=None, indicators=[]))
        n_high += 1

    print('Non-KEV critical CVEs with low EPSS')
    pub_start = (dt.date.fromisoformat(date) - dt.timedelta(days=120)).isoformat() + 'T00:00:00.000'
    pub_end = (dt.date.fromisoformat(date) - dt.timedelta(days=30)).isoformat() + 'T00:00:00.000'
    crit = nvd.get(cvssV3Severity='CRITICAL', pubStartDate=pub_start, pubEndDate=pub_end, resultsPerPage=300,
                   noRejected='')
    crit_candidates = []
    for v in crit.get('vulnerabilities', []):
        t = trim_nvd(v['cve'])
        if t['id'] in kev_by_id or t['id'] in trimmed_by_id:
            continue
        score, _ = cvss_of(t)
        sel = select_matches(t['cpe_matches'], None)
        if score is None or score < 9.0 or not sel or not derive_fixed(sel) or not derive_versions(sel):
            continue
        crit_candidates.append(t)
    crit_candidates.sort(key=lambda t: t['id'])
    crit_scores, _ = epss_scores(fetcher, [t['id'] for t in crit_candidates], date) if crit_candidates else ({}, date)
    n_low = 0
    for t in crit_candidates:
        if n_low >= 3:
            break
        e = crit_scores.get(t['id'])
        if not e or e['score'] >= 0.1:
            continue
        trimmed_by_id[t['id']] = t
        sel = select_matches(t['cpe_matches'], None)
        f = cpe_fields(sel[0][0]['criteria'])
        pending.append(dict(cve_id=t['id'], kind='nonkev_high', kev_row=None, vendor=vendor_name(f['vendor']),
                            product=product_title(f['product']), family=guess_family(f['vendor'], f['product']),
                            cpe_prefixes=None, fixed_override=None, indicators=[]))
        n_low += 1

    # 8. Non-KEV filler (CVSS 4.0 to 8.9) over common server products
    print('Non-KEV filler CVEs')
    for cand in FILLER_CANDIDATES:
        if cand['cve_id'] in kev_by_id:
            dropped.append({'cve_id': cand['cve_id'], 'reason': 'filler candidate is in the KEV snapshot'})
            continue
        t = nvd_trimmed(cand['cve_id'])
        if not t:
            dropped.append({'cve_id': cand['cve_id'], 'reason': 'no NVD record'})
            continue
        score, _ = cvss_of(t)
        if score is None or not 4.0 <= score <= 8.9:
            dropped.append({'cve_id': cand['cve_id'], 'reason': f'filler candidate CVSS {score} outside 4.0 to 8.9'})
            continue
        pending.append(dict(cve_id=cand['cve_id'], kind='nonkev_filler', kev_row=None, vendor=cand['vendor'],
                            product=cand['product'], family=cand['family'], cpe_prefixes=cand['cpe'],
                            fixed_override=cand.get('fixed'), indicators=[]))

    # 9. EPSS for every pending CVE, then the entries
    print('EPSS scores')
    scores, epss_date = epss_scores(fetcher, [p['cve_id'] for p in pending], date)
    if epss_date != date:
        print(f'  no scores for {date}; using {epss_date}')
    for p in pending:
        entry, reason = build_entry(trimmed=trimmed_by_id[p['cve_id']], epss_row=scores.get(p['cve_id']), **p)
        if entry is None:
            dropped.append({'cve_id': p['cve_id'], 'reason': reason})
            continue
        cves.append(entry)

    counts = {}
    for e in cves:
        counts[e['kind']] = counts.get(e['kind'], 0) + 1
    problems = []
    if counts.get('kev_recent', 0) < 4:
        problems.append(f'only {counts.get("kev_recent", 0)} kev_recent entries (need 4)')
    nonkev = [e for e in cves if e['kind'] == 'nonkev_high']
    if len(nonkev) < 6 or sum(e['epss']['score'] >= 0.5 for e in nonkev) < 2 or \
            sum(e['epss']['score'] < 0.1 for e in nonkev) < 2:
        problems.append('nonkev_high needs 6 entries, 2 with EPSS >= 0.5 and 2 with EPSS < 0.1')
    if not 8 <= counts.get('nonkev_filler', 0) <= 12:
        problems.append(f'{counts.get("nonkev_filler", 0)} nonkev_filler entries (need 8 to 12)')
    if not any(e['cvss_base'] == 10.0 for e in cves if e['kev']):
        problems.append('no KEV entry with CVSS 10.0')
    if not counts.get('kev_network'):
        problems.append('no kev_network entry')
    if problems:
        raise SystemExit('catalog composition: ' + '; '.join(problems))

    # 10. Vulnrichment, then NVD records, EPSS CSV, catalog, SOURCES
    fetch_vulnrichment(fetcher, out, date, record, cves)
    write_json(out / 'nvd.json', {e['cve_id']: trimmed_by_id[e['cve_id']] for e in cves})
    record('nvd.json', NVD_API + '?cveId=<catalog CVE>', LICENSE_NVD)
    with (out / 'epss-snapshot.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['cve', 'epss', 'percentile', 'date'])
        for e in sorted(cves, key=lambda e: e['cve_id']):
            w.writerow([e['cve_id'], f'{e["epss"]["score"]:.5f}', f'{e["epss"]["percentile"]:.5f}', e['epss']['date']])
    record('epss-snapshot.csv', EPSS_API + '?cve=<catalog CVEs>&date=' + epss_date, LICENSE_EPSS)

    catalog = {'pulled_date': date, 'as_of': as_of, 'kev_snapshot': 'kev-snapshot.json', 'dropped': dropped, 'cves': cves}
    write_json(out / 'cve-catalog.json', catalog)
    record('cve-catalog.json', CATALOG_SOURCE, LICENSE_DERIVED)

    sources = {'pulled_date': date, 'as_of': as_of,
               'telemetry_window': {'start': window_start, 'end': as_of},
               'kev_catalog_version': kev['catalogVersion'], 'kev_date_released': kev['dateReleased'],
               'epss_date': epss_date,
               'epss_attribution': f'"{EPSS_ATTRIBUTION}" ({EPSS_FAQ_URL}, section "Is EPSS free to use?")',
               'epss_attribution_notice': EPSS_NOTICE,
               'bod_phrases': BOD_PHRASES, 'bod26_phrases': BOD26_PHRASES,
               'files': files}
    write_json(out / 'SOURCES.json', sources)
    print(f'wrote {len(files)} files to {out}; catalog kinds {json.dumps(counts, sort_keys=True)}; '
          f'{len(dropped)} dropped; NVD requests {nvd.requests}')


if __name__ == '__main__':
    main()
