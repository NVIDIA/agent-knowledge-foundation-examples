#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebuild data/documents/ from public US-government sources (public domain). Standard library only.

  - eCFR Title 17, as of 2026-08-17: 17 CFR 229.106 (Regulation S-K Item 106) and 17 CFR 240.13a-11
  - SEC final rule 88 FR 51896 (Federal Register 2023-16194): Form 8-K Item 1.05 and General Instruction B.1

Only the Federal Register file is checked against a pinned SHA-256; the eCFR hashes are recorded in manifest.json,
not enforced. The committed documents are the output of this script, so running it again is only needed to audit them.
It fetches from the network and overwrites the documents in --out (default: data/documents/).

  python3 utilities/fetch_documents.py [--out DIR]
"""
import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parent.parent / 'data' / 'documents'
ECFR = 'https://www.ecfr.gov/api/versioner/v1/full/2026-08-17/title-17.xml?section='
FR_URL = 'https://www.federalregister.gov/documents/full_text/xml/2023/08/04/2023-16194.xml'
FR_SHA256 = 'c1f5314824b4f97e08bc791a0098f33a37b7d65198c392a7b3652c43ac42119e'


def get(url):
    req = urllib.request.Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'market-analysis-example'})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.read()
    except Exception:  # the eCFR API requires a compression-capable client
        import gzip
        req.headers['Accept-Encoding'] = 'gzip'
        with urllib.request.urlopen(req, timeout=90) as r:
            body = r.read()
            return gzip.decompress(body) if r.headers.get('Content-Encoding') == 'gzip' else body


def text(xml):
    s = re.sub(r'<[^>]+>', '\n', xml.decode('utf-8'))
    s = re.sub(r'[ \t]+', ' ', s)
    return re.sub(r'\n\s*\n+', '\n', s).strip()


def paragraphs(s):
    """Join the XML's inline fragments back into paragraphs: a line starting '(x)' or '§' starts a paragraph."""
    out = []
    for line in s.splitlines():
        line = line.strip()
        if not out or re.match(r'^(§|\([a-z0-9]+\)|\d+\.|Instructions to Item)\s', line) or re.match(r'^(§|\([a-z0-9]+\))$', line):
            out.append(line)
        else:
            out[-1] += ' ' + line
    return '\n\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT, help='directory to write the documents to')
    OUT = ap.parse_args().out
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for section, name, title in (('229.106', 'regulation-s-k-item-106.md', '17 CFR 229.106 (Regulation S-K Item 106): Cybersecurity'),
                                 ('240.13a-11', 'rule-13a-11.md', '17 CFR 240.13a-11: Current reports on Form 8-K')):
        body = get(ECFR + section)
        (OUT / name).write_text(f'# {title}\n\nSource: eCFR Title 17 as of 2026-08-17 ({ECFR}{section}). US government work.\n\n'
                                + paragraphs(text(body)) + '\n')
        manifest[name] = {'source': ECFR + section, 'sha256': hashlib.sha256(body).hexdigest()}

    fr = get(FR_URL)
    assert hashlib.sha256(fr).hexdigest() == FR_SHA256, 'Federal Register text changed; review before re-pinning'
    t = text(fr)
    start = [m.start() for m in re.finditer(r'Item 1\.05\s+Material Cybersecurity Incidents', t)][-1]
    end = t.find('Appendix D', start)
    item = paragraphs(t[start:end])
    flat = re.sub(r'\s+', ' ', t)
    instr = re.search(r'(A report pursuant to Item 1\.05 is to be filed within four business days.*?material cybersecurity incident\.)', flat)
    assert item and instr
    (OUT / 'form-8k-item-1-05.md').write_text(
        '# Form 8-K Item 1.05 (Material Cybersecurity Incidents) and its filing deadline\n\n'
        'Source: SEC final rule, Cybersecurity Risk Management, Strategy, Governance, and Incident Disclosure, '
        f'88 FR 51896 (Federal Register 2023-16194, 2023-08-04), Appendix C. {FR_URL}. US government work.\n\n'
        '## General Instruction B.1 to Form 8-K (filing deadline)\n\n'
        + instr.group(1) + '\n\n## Item 1.05\n\n' + item + '\n')
    manifest['form-8k-item-1-05.md'] = {'source': FR_URL, 'sha256': FR_SHA256}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('wrote', ', '.join(sorted(manifest)))


if __name__ == '__main__':
    main()
