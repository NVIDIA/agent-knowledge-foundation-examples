#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebuild data/documents/ from the eCFR (US government work, public domain). Standard library only.

  python3 utilities/fetch_documents.py [--out DIR]

Fetches four sections of 42 CFR (as of 2026-08-17): 424.535 (revocation of Medicare enrollment), 455.23 (payment
suspension on a credible allegation of fraud), 1001.951 (fraud and kickbacks exclusion) and 411.353 (referral
prohibition). Writes one Markdown file per section plus manifest.json with each source URL and SHA-256 (recorded, not
enforced). The committed documents are this script's output; rerun only to audit them.
"""
import argparse
import gzip
import hashlib
import json
import re
import urllib.request
from pathlib import Path

DEFAULT_OUT = Path(__file__).resolve().parent.parent / 'data' / 'documents'
AS_OF = '2026-08-17'
SECTIONS = {'42-cfr-424-535-revocation.md': '424.535', '42-cfr-455-23-payment-suspension.md': '455.23',
            '42-cfr-1001-951-fraud-and-kickbacks.md': '1001.951', '42-cfr-411-353-referral-prohibition.md': '411.353'}


def get(url):
    req = urllib.request.Request(url, headers={'Accept-Encoding': 'gzip', 'User-Agent': 'provider-billing-integrity-example'})
    with urllib.request.urlopen(req, timeout=90) as r:
        body = r.read()
        return gzip.decompress(body) if r.headers.get('Content-Encoding') == 'gzip' else body


def paragraphs(xml):
    s = re.sub(r'<[^>]+>', '\n', xml.decode('utf-8'))
    s = re.sub(r'[ \t]+', ' ', s)
    out = []
    for line in (x.strip() for x in s.splitlines() if x.strip()):
        if not out or re.match(r'^(§|\([a-zA-Z0-9]+\))(\s|$)', line):
            out.append(line)
        else:
            out[-1] += ' ' + line
    return '\n\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, section in SECTIONS.items():
        url = f'https://www.ecfr.gov/api/versioner/v1/full/{AS_OF}/title-42.xml?section={section}'
        body = paragraphs(get(url)) + '\n'
        (out / name).write_text(f'# 42 CFR {section} (eCFR, as of {AS_OF})\n\n{body}')
        manifest[name] = {'source': url, 'sha256': hashlib.sha256(body.encode()).hexdigest()}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'wrote {len(SECTIONS)} documents to {out}')


if __name__ == '__main__':
    main()
