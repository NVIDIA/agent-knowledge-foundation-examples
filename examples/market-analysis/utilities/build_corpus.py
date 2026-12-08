#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the large document set: every section of 17 CFR Part 229 (Regulation S-K) and Part 240 (Exchange Act rules).

  python3 utilities/build_corpus.py data/corpus

The document switch (prepare_run.py --documents corpus uses it): with three short rule texts there is nothing for retrieval
to find, so this corpus gives Question 6 a document set far larger than a prompt. The eval kit's retrieval study uses it too.

Fetches both parts from the eCFR as of 2026-08-17 (the date of the example's rule texts; public domain), splits them into
one document per section, then chunks long sections to at most 4,000 characters. Adds the example's Form 8-K Item 1.05
document, which the CFR does not contain. Writes OUT_DIR/docs/<section>#<chunk>.md and OUT_DIR/manifest.json with the
source URLs and SHA-256 of what was fetched. Standard library only; needs the network.
"""
import hashlib
import html
import json
import re
import sys
import urllib.request
from pathlib import Path

ECFR = 'https://www.ecfr.gov/api/versioner/v1/full/2026-08-17/title-17.xml?part='
EXAMPLE_DOCS = Path(__file__).resolve().parents[1] / 'data' / 'documents'
CHUNK = 4000


def get(url):
    import gzip
    req = urllib.request.Request(url, headers={'Accept-Encoding': 'gzip', 'User-Agent': 'market-analysis-eval-kit'})
    with urllib.request.urlopen(req, timeout=300) as r:
        body = r.read()
        return gzip.decompress(body) if r.headers.get('Content-Encoding') == 'gzip' else body


def text(xml):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', xml))).strip()


def chunks(body):
    out, current = [], ''
    for sentence in re.split(r'(?<=[.;:])\s+(?=\(|[A-Z])', body):
        if current and len(current) + len(sentence) > CHUNK:
            out.append(current)
            current = ''
        current = (current + ' ' + sentence).strip()
        while len(current) > CHUNK:
            out.append(current[:CHUNK])
            current = current[CHUNK:]
    return out + ([current] if current else [])


def main():
    out = Path(sys.argv[1])
    docs = out / 'docs'
    docs.mkdir(parents=True, exist_ok=False)
    manifest = {'sources': {}, 'documents': 0, 'sections': 0}
    for part in ('229', '240'):
        xml = get(ECFR + part)
        manifest['sources'][f'17 CFR Part {part}'] = {'url': ECFR + part, 'sha256': hashlib.sha256(xml).hexdigest()}
        for m in re.finditer(r'<DIV8 N="([^"]+)"[^>]*>(.*?)</DIV8>', xml.decode('utf-8'), re.S):
            section, body = m.group(1).replace('§', '').strip(), text(m.group(2))
            if not body:
                continue
            manifest['sections'] += 1
            for i, piece in enumerate(chunks(body)):
                (docs / f'{section}#{i}.md').write_text(f'17 CFR {section}\n\n{piece}\n')
                manifest['documents'] += 1
    form = (EXAMPLE_DOCS / 'form-8k-item-1-05.md').read_text()
    for i, piece in enumerate(chunks(re.sub(r'\s+', ' ', form))):
        (docs / f'form-8k-item-1-05#{i}.md').write_text(piece + '\n')
        manifest['documents'] += 1
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(f"{manifest['sections']} sections, {manifest['documents']} documents -> {docs}")


if __name__ == '__main__':
    main()
