#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieve citation-ready passages from data/documents/ with Nemotron embed and rerank.

  python3 utilities/retrieve.py --query "..." [--top 5] [--candidates 20] --output receipts/q07-retrieval.json

Splits each document into paragraph chunks, embeds the chunks and the query (`embed` in models.json), takes the closest
chunks by cosine similarity, then reorders them with the reranker (`rerank`). Standard library only; there is no vector
database. Passage vectors are cached under outputs/retrieval-cache/<corpus-sha256>.json, where the hash covers the chunk
texts in order and the embed model id, so a corpus is embedded once per run and later queries only embed the query.
The receipt records the models and endpoints (no keys), the query, timing, whether the cache was hit, and each returned
passage with its document, chunk number, the manifest metadata of its document (doc_id, type, title, issued,
supersedes), text and scores, so an answer can cite exactly what was retrieved and say which revision it came from.

Needs NVIDIA_API_KEY, a build.nvidia.com key (the URLs are in models.json). A failed call is reported and nothing is
faked or written: the question is then answered as blocked. The embed request is the API Catalog's OpenAI-style
/embeddings; the rerank request is the retrieval NIM's {query: {text}, passages: [{text}]} and its answer
{rankings: [{index, logit}]} (the {results: [{index, relevance_score}]} shape is accepted too). Chunks are embedded one
per request with retries, because the hosted embedder answered some multi-input batches with HTTP 500.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DOCUMENTS = HERE.parent / 'data' / 'documents'
CACHE_DIR = HERE.parent / 'outputs' / 'retrieval-cache'
MODELS = json.loads((HERE.parent / 'models.json').read_text())
MANIFEST_FIELDS = ('doc_id', 'type', 'title', 'issued', 'supersedes')
MAX_CHARS = 1500
ATTEMPTS = 3  # the hosted embedder answered some multi-input batches with HTTP 500, so inputs go one per request
RETRY_SLEEP = 2.0


def manifest(documents=DOCUMENTS):
    """Manifest entries by file name. A missing manifest, or a document without an entry, yields nulls."""
    path = Path(documents) / 'manifest.json'
    if not path.exists():
        return {}
    entries = json.loads(path.read_text()).get('documents', [])
    return {entry.get('file') or f"{entry.get('doc_id')}.md": entry for entry in entries if isinstance(entry, dict)}


def chunks(documents=DOCUMENTS):
    documents = Path(documents)
    meta = manifest(documents)
    out = []
    for path in sorted(documents.glob('*.md')):
        entry = meta.get(path.name, {})
        fields = {field: entry.get(field) for field in MANIFEST_FIELDS}
        buffer = ''
        number = 0
        for paragraph in path.read_text().split('\n\n'):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if buffer and len(buffer) + len(paragraph) > MAX_CHARS:
                out.append({'document': path.name, 'chunk': number, 'text': buffer, **fields})
                number, buffer = number + 1, ''
            buffer = (buffer + '\n\n' + paragraph).strip()
            while len(buffer) > MAX_CHARS:  # one paragraph longer than the limit
                out.append({'document': path.name, 'chunk': number, 'text': buffer[:MAX_CHARS], **fields})
                number, buffer = number + 1, buffer[MAX_CHARS:]
        if buffer:
            out.append({'document': path.name, 'chunk': number, 'text': buffer, **fields})
    return out


def corpus_key(texts, embed_model=None):
    """sha256 over the embed model id and the chunk texts in order (length-prefixed, so boundaries are unambiguous)."""
    digest = hashlib.sha256()
    digest.update((embed_model or MODELS['embed']['model']).encode())
    digest.update(b'\0')
    for text in texts:
        encoded = text.encode()
        digest.update(f'{len(encoded)}:'.encode())
        digest.update(encoded)
        digest.update(b'\n')
    return digest.hexdigest()


def embed(call, texts, input_type):
    vectors = []
    for text in texts:
        for attempt in range(ATTEMPTS):
            try:
                receipt = call({'model': MODELS['embed']['model'], 'input': [text], 'input_type': input_type,
                                'encoding_format': 'float', 'truncate': 'END'}, 'embed')
                break
            except urllib.error.HTTPError as error:
                if error.code < 500 or attempt == ATTEMPTS - 1:
                    raise
                time.sleep(RETRY_SLEEP)
            except urllib.error.URLError:
                if attempt == ATTEMPTS - 1:
                    raise
                time.sleep(RETRY_SLEEP)
        vectors.append(receipt['response']['data'][0]['embedding'])
    return vectors


def passage_vectors(call, parts, cache_dir):
    """Embed the chunks once per corpus: the vectors live under cache_dir/<corpus sha256>.json. Returns (vectors, hit)."""
    texts = [p['text'] for p in parts]
    key = corpus_key(texts)
    cache_dir = Path(cache_dir)
    cached = cache_dir / f'{key}.json'
    if cached.exists():
        try:
            stored = json.loads(cached.read_text())
            vectors = stored.get('vectors')
            if stored.get('embed_model') == MODELS['embed']['model'] and isinstance(vectors, list) and len(vectors) == len(texts):
                return vectors, True
        except (OSError, ValueError):
            pass  # an unreadable cache file is rebuilt, never trusted
    vectors = embed(call, texts, 'passage')
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = cached.with_suffix(f'.{os.getpid()}.tmp')
    partial.write_text(json.dumps({'embed_model': MODELS['embed']['model'], 'corpus_sha256': key, 'chunks': len(texts),
                                   'vectors': vectors}))
    partial.replace(cached)
    return vectors, False


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def rerank_order(response, count):
    """The reranker's ordering as [(index, score)], best first, accepting the shapes NIM rerankers return."""
    items = response.get('results') or response.get('rankings') or response.get('data') or []
    scored = [(item['index'], item.get('relevance_score', item.get('logit', item.get('score')))) for item in items]
    if not scored or any(i not in range(count) or s is None for i, s in scored):
        raise ValueError('unrecognized rerank response')
    return sorted(scored, key=lambda pair: -pair[1])


def retrieve(query, top, candidates, call, documents=DOCUMENTS, cache_dir=CACHE_DIR):
    started_utc = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    started = time.monotonic()
    parts = chunks(documents)
    if not parts:
        raise FileNotFoundError(f'no documents under {documents}')
    vectors, cache_hit = passage_vectors(call, parts, cache_dir)
    query_vector = embed(call, [query], 'query')[0]
    nearest = sorted(range(len(parts)), key=lambda i: -cosine(query_vector, vectors[i]))[:candidates]
    receipt = call({'model': MODELS['rerank']['model'], 'query': {'text': query},
                    'passages': [{'text': parts[i]['text']} for i in nearest]}, 'rerank')
    order = rerank_order(receipt['response'], len(nearest))[:top]
    passages = []
    for rank, (i, score) in enumerate(order):
        part = parts[nearest[i]]
        passages.append({'rank': rank + 1, 'document': part['document'], 'chunk': part['chunk'],
                         **{field: part[field] for field in MANIFEST_FIELDS},
                         'rerank_score': score, 'embed_similarity': round(cosine(query_vector, vectors[nearest[i]]), 6),
                         'text': part['text']})
    return {'tool': 'nemotron_embed_rerank', 'embed_model': MODELS['embed']['model'], 'rerank_model': MODELS['rerank']['model'],
            'embed_url': MODELS['embed']['url'], 'rerank_url': MODELS['rerank']['url'], 'query': query,
            'started_utc': started_utc, 'seconds': round(time.monotonic() - started, 3),
            'chunks_indexed': len(parts), 'candidates': len(nearest), 'cache_hit': cache_hit, 'passages': passages}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--query', required=True)
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--candidates', type=int, default=20)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--documents', type=Path, default=None,
                    help='Tests only: a documents directory laid out like RUN/data/documents; the cache then goes under '
                         'that RUN/outputs/retrieval-cache instead of the default.')
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Use a fresh output path')
    documents, cache_dir = DOCUMENTS, CACHE_DIR
    if args.documents is not None:
        documents = args.documents.resolve()
        cache_dir = documents.parent.parent / 'outputs' / 'retrieval-cache'
    from models import call
    try:
        result = retrieve(args.query, args.top, args.candidates, call, documents, cache_dir)
    except Exception as exc:
        ap.exit(1, f'Retrieval not recorded: {type(exc).__name__}: {exc}; no fallback. Report the question as blocked.\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
