# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-run: schema-linking retrieval on WideWorldImporters, old vs new Nemotron embed and rerank.

Query = benchmark question; relevant = tables referenced by its gold SQL (evaluator-only).
Docs = one per table: qualified name + column names (no descriptions, same for every model).
Embed arms rank all 48 tables; rerank arms rerank each embed arm's top 20.
"""
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

WWI = Path(os.environ['OSE'], 'datasets/wideworldimporters')  # OSE: an ontology-sql-eval checkout
OUT = Path(sys.argv[1])
EMBED = {'old': 'nvidia/nvidia/llama-nemotron-embed-vl-1b-v2', 'new': 'nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4',
         'new-unprefixed': 'nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4'}
# The hosted 3.5 embed ignores input_type (identical vectors for query/passage/none); it needs text prefixes.
PREFIX = {'new': ('query: ', 'passage: ')}
RERANK = {'old': 'nvidia/nvidia/llama-nemotron-rerank-vl-1b-v2', 'new': 'nvidia/nvidia/nemotron-3.5-rerank-8b-bf16'}
URL, KEY = os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/'), os.environ['NVIDIA_INFERENCE_API_KEY']


def post(route, body, tries=4):
    for i in range(tries):
        try:
            req = Request(URL + route, json.dumps(body).encode(), {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY})
            with urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


ddl = (WWI / 'ddl/03_tables.sql').read_text()
tables = {}
for name, body in re.findall(r'CREATE TABLE (\w+\.\w+) \((.*?)\n\);', ddl, re.S):
    cols = [c.split()[0] for c in body.strip().splitlines() if c.strip() and not c.strip().upper().startswith(('PRIMARY', 'CONSTRAINT', 'UNIQUE'))]
    tables[name.lower()] = f"Table {name}. Columns: {', '.join(cols)}."
names = list(tables)
questions = []
for q in json.loads((WWI / 'evaluation.json').read_text()):
    gold = sorted(set(re.findall(r'(?:from|join)\s+([a-z_]+\.[a-z_]+)', q['SQL'].lower())) & set(names))
    if gold:
        questions.append({'id': q['question_id'], 'q': q['question'], 'gold': gold})


def embed(model, texts, kind):
    out = []
    for i in range(0, len(texts), 32):
        out += [d['embedding'] for d in post('/embeddings', {'model': model, 'input': texts[i:i + 32], 'input_type': kind})['data']]
    return out


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def metrics(ranked, gold):
    first = next((i for i, t in enumerate(ranked) if t in gold), None)
    return {'recall@5': len(set(ranked[:5]) & set(gold)) / len(gold), 'recall@10': len(set(ranked[:10]) & set(gold)) / len(gold),
            'all@10': float(set(gold) <= set(ranked[:10])), 'mrr': 0.0 if first is None else 1 / (first + 1)}


rankings = {}
for tag, model in EMBED.items():
    qp, dp = PREFIX.get(tag, ('', ''))
    dv = embed(model, [dp + tables[n] for n in names], 'passage')
    qv = embed(model, [qp + q['q'] for q in questions], 'query')
    rankings[f'embed:{tag}'] = [sorted(names, key=lambda n, v=v: -cos(v, dv[names.index(n)])) for v in qv]
for etag in ('old', 'new'):
    for rtag, model in RERANK.items():
        out = []
        for q, ranked in zip(questions, rankings[f'embed:{etag}']):
            top = ranked[:20]
            res = post('/rerank', {'model': model, 'query': q['q'], 'documents': [tables[n] for n in top]})['results']
            out.append([top[r['index']] for r in sorted(res, key=lambda r: -r['relevance_score'])] + ranked[20:])
        rankings[f'embed:{etag}+rerank:{rtag}'] = out
summary, per_query = {}, {}
for arm, ranks in rankings.items():
    ms = [metrics(r, q['gold']) for r, q in zip(ranks, questions)]
    summary[arm] = {k: round(sum(m[k] for m in ms) / len(ms), 3) for k in ms[0]}
    per_query[arm] = [round(m['mrr'], 3) for m in ms]
paired = {}
for a, b in (('embed:old', 'embed:new'), ('embed:new', 'embed:new+rerank:new'), ('embed:new+rerank:old', 'embed:new+rerank:new'), ('embed:old+rerank:old', 'embed:new+rerank:new')):
    w = sum(y > x for x, y in zip(per_query[a], per_query[b])); l = sum(y < x for x, y in zip(per_query[a], per_query[b]))
    paired[f'{b} vs {a} (MRR per query)'] = {'better': w, 'worse': l, 'same': len(questions) - w - l}
OUT.write_text(json.dumps({'models': {'embed': EMBED, 'rerank': RERANK}, 'tables': len(names), 'questions': len(questions),
                           'mean_gold_tables': round(sum(len(q['gold']) for q in questions) / len(questions), 2),
                           'summary': summary, 'paired': paired}, indent=1) + '\n')
print(json.dumps(summary, indent=1)); print(json.dumps(paired, indent=1))
