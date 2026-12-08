#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieve citation-ready passages for Question 6, by Nemotron embed + rerank or by BM25.

  python3 utilities/retrieve.py --query "..." --output receipts/q6-retrieval.json [--method nemotron|bm25]
                                [--documents DIR] [--top 5] [--candidates 20]

The document set and method default to the run's settings.json (prepare_run.py): `documents` is `rules` (data/documents,
three rule texts) or `corpus` (data/corpus/docs, 725 sections of 17 CFR Parts 229 and 240 from utilities/build_corpus.py);
`retrieval` is `nemotron` or `bm25` (`none` means answer without retrieval, so this script is not used). Documents are split
into paragraph chunks. Nemotron embeds the chunks and the query (`embed` in models.json), takes the closest by cosine and
reorders them with the reranker (`rerank`); BM25 ranks the same chunks locally. Standard library only; vectors are cached
in outputs/ so a corpus is embedded once per run. The receipt records the method, models, query and each passage with its
document, chunk, text and score, so an answer can cite exactly what was retrieved. Nemotron needs NVIDIA_API_KEY (a
build.nvidia.com key). A failed call is reported, never faked: Question 6's retrieval is then answered as blocked. Chunks are
embedded one per request with retries, because the hosted 3.5 embedder answered some multi-input batches with HTTP 500.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(HERE))
MODELS = json.loads((RUN / 'models.json').read_text())
SETTINGS = json.loads((RUN / 'settings.json').read_text()) if (RUN / 'settings.json').exists() else {}
DOCUMENT_SETS = {'rules': RUN / 'data' / 'documents', 'corpus': RUN / 'data' / 'corpus' / 'docs'}
MAX_CHARS = 1500
ATTEMPTS = 3


def chunks(documents):
    out = []
    for path in sorted(documents.glob('*.md')):
        buffer, number = '', 0
        for paragraph in path.read_text().split('\n\n'):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if buffer and len(buffer) + len(paragraph) > MAX_CHARS:
                out.append({'document': path.name, 'chunk': number, 'text': buffer})
                number, buffer = number + 1, ''
            buffer = (buffer + '\n\n' + paragraph).strip()
            while len(buffer) > MAX_CHARS:  # one paragraph longer than the limit
                out.append({'document': path.name, 'chunk': number, 'text': buffer[:MAX_CHARS]})
                number, buffer = number + 1, buffer[MAX_CHARS:]
        if buffer:
            out.append({'document': path.name, 'chunk': number, 'text': buffer})
    return out


def embed(call, texts, input_type, cache=None):
    vectors = []
    for text in texts:
        key = hashlib.sha256(f'{input_type}:{text}'.encode()).hexdigest()
        if cache is not None and key in cache:
            vectors.append(cache[key])
            continue
        for attempt in range(ATTEMPTS):
            try:
                receipt = call({'model': MODELS['embed']['model'], 'input': [text], 'input_type': input_type,
                                'encoding_format': 'float', 'truncate': 'END'}, 'embed')
                break
            except urllib.error.HTTPError as error:
                if error.code < 500 or attempt == ATTEMPTS - 1:
                    raise
                time.sleep(2)
        vectors.append(receipt['response']['data'][0]['embedding'])
        if cache is not None:
            cache[key] = vectors[-1]
    return vectors


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def rerank_order(response, count):
    """The reranker's ordering as [(index, score)], best first, accepting the shapes NIM rerankers return."""
    items = response.get('results') or response.get('rankings') or response.get('data') or []
    scored = [(item['index'], item.get('relevance_score', item.get('logit', item.get('score')))) for item in items]
    if not scored or any(i not in range(count) or s is None for i, s in scored):
        raise ValueError('unrecognized rerank response')
    return sorted(scored, key=lambda pair: -pair[1])


def bm25(query, parts, top, k1=1.5, b=0.75):
    tok = lambda s: re.findall(r'[a-z0-9]+', s.lower())
    docs = [tok(p['text']) for p in parts]
    df = Counter(t for d in docs for t in set(d))
    avg = sum(map(len, docs)) / len(docs)
    def score(d):
        tf = Counter(d)
        return sum(math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5)) * tf[t] * (k1 + 1)
                   / (tf[t] + k1 * (1 - b + b * len(d) / avg)) for t in set(tok(query)) if tf[t])
    scores = [score(d) for d in docs]
    return sorted(range(len(parts)), key=lambda i: -scores[i])[:top], scores


def retrieve(query, top, candidates, call, documents, method, cache=None):
    parts = chunks(documents)
    base = {'tool': 'bm25' if method == 'bm25' else 'nemotron_embed_rerank', 'method': method,
            'documents': documents.relative_to(RUN).as_posix() if documents.is_relative_to(RUN) else str(documents),
            'query': query, 'chunks_indexed': len(parts)}
    if method == 'bm25':
        order, scores = bm25(query, parts, top)
        return base | {'passages': [{'rank': r + 1, 'document': parts[i]['document'], 'chunk': parts[i]['chunk'],
                                     'score': round(scores[i], 6), 'text': parts[i]['text']} for r, i in enumerate(order)]}
    vectors = embed(call, [p['text'] for p in parts], 'passage', cache)
    query_vector = embed(call, [query], 'query')[0]
    nearest = sorted(range(len(parts)), key=lambda i: -cosine(query_vector, vectors[i]))[:candidates]
    receipt = call({'model': MODELS['rerank']['model'], 'query': {'text': query},
                    'passages': [{'text': parts[i]['text']} for i in nearest]}, 'rerank')
    order = rerank_order(receipt['response'], len(nearest))[:top]
    return base | {'embed_model': MODELS['embed']['model'], 'rerank_model': MODELS['rerank']['model'], 'candidates': len(nearest),
                   'passages': [{'rank': r + 1, 'document': parts[nearest[i]]['document'], 'chunk': parts[nearest[i]]['chunk'],
                                 'score': score, 'rerank_score': score,
                                 'embed_similarity': round(cosine(query_vector, vectors[nearest[i]]), 6),
                                 'text': parts[nearest[i]]['text']} for r, (i, score) in enumerate(order)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--query', required=True)
    ap.add_argument('--method', choices=['nemotron', 'bm25'], default=SETTINGS.get('retrieval') if SETTINGS.get('retrieval') in ('nemotron', 'bm25') else 'nemotron')
    ap.add_argument('--documents', type=Path, default=DOCUMENT_SETS[SETTINGS.get('documents', 'rules')])
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--candidates', type=int, default=20)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Use a fresh output path')
    if not any(args.documents.glob('*.md')):
        ap.exit(1, f'No documents in {args.documents}; report Question 6\'s retrieval as blocked.\n')
    from models import call
    cache_file = RUN / 'outputs' / f"vectors-{MODELS['embed']['model'].rsplit('/', 1)[-1]}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    try:
        result = retrieve(args.query, args.top, args.candidates, call, args.documents.resolve(), args.method, cache)
    except Exception as exc:
        ap.exit(1, f'Retrieval not recorded: {type(exc).__name__}: {exc}; no fallback. Report Question 6\'s retrieval as blocked.\n')
    finally:
        if args.method == 'nemotron' and cache:
            cache_file.parent.mkdir(exist_ok=True)
            cache_file.write_text(json.dumps(cache))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
