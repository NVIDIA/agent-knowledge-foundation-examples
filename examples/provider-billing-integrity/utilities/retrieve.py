#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieve citation-ready passages from data/documents/ with Nemotron embed and rerank (the policy-evidence question).

  python3 utilities/retrieve.py --query "..." [--top 5] [--candidates 20] --output receipts/q6-retrieval.json

Splits each document into paragraph chunks, embeds the chunks and the query (`embed` in models.json), takes the closest
chunks by cosine similarity, then reorders them with the reranker (`rerank`). Standard library only; the vectors are kept
in memory, so there is no vector database. The receipt records the models, the query, and each returned passage with its
document, chunk number, text and scores, so an answer can cite exactly what was retrieved. Needs NVIDIA_API_KEY, a
build.nvidia.com key (the URLs are in models.json). A failed call is reported and nothing is faked: the policy-evidence question is then
answered as blocked. The embed request is the API Catalog's OpenAI-style /embeddings; the rerank request is the retrieval
NIM's {query: {text}, passages: [{text}]} and its answer {rankings: [{index, logit}]}, as used in live runs
the runs. Chunks are embedded one per request with retries, because the hosted 3.5 embedder answered some
multi-input batches with HTTP 500.
"""
import argparse
import json
import math
import sys
import time
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DOCUMENTS = HERE.parent / 'data' / 'documents'
MODELS = json.loads((HERE.parent / 'models.json').read_text())
MAX_CHARS = 1500
ATTEMPTS = 3  # the hosted embedder answered some multi-input batches with HTTP 500, so inputs go one per request


def chunks():
    out = []
    for path in sorted(DOCUMENTS.glob('*.md')):
        buffer = ''
        number = 0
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
                time.sleep(2)
        vectors.append(receipt['response']['data'][0]['embedding'])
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


def retrieve(query, top, candidates, call):
    parts = chunks()
    vectors = embed(call, [p['text'] for p in parts], 'passage')
    query_vector = embed(call, [query], 'query')[0]
    nearest = sorted(range(len(parts)), key=lambda i: -cosine(query_vector, vectors[i]))[:candidates]
    receipt = call({'model': MODELS['rerank']['model'], 'query': {'text': query},
                    'passages': [{'text': parts[i]['text']} for i in nearest]}, 'rerank')
    order = rerank_order(receipt['response'], len(nearest))[:top]
    return {'tool': 'nemotron_embed_rerank', 'embed_model': MODELS['embed']['model'], 'rerank_model': MODELS['rerank']['model'],
            'query': query, 'chunks_indexed': len(parts), 'candidates': len(nearest),
            'passages': [{'rank': r + 1, 'document': parts[nearest[i]]['document'], 'chunk': parts[nearest[i]]['chunk'],
                          'rerank_score': score, 'embed_similarity': round(cosine(query_vector, vectors[nearest[i]]), 6),
                          'text': parts[nearest[i]]['text']} for r, (i, score) in enumerate(order)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--query', required=True)
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--candidates', type=int, default=20)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Use a fresh output path')
    from models import call
    try:
        result = retrieve(args.query, args.top, args.candidates, call)
    except Exception as exc:
        ap.exit(1, f'Retrieval not recorded: {type(exc).__name__}: {exc}; no fallback. Report the policy-evidence question as blocked.\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
