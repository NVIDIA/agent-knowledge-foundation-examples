# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-run: is the new embed model's poor schema-linking score a usage issue? Try request variants."""
import json, math, os, re, sys
sys.argv = ['x', '/dev/null']
src = open('schema_linking.py').read()
exec(src.split('rankings = {}')[0])  # reuse loaders/helpers only
def try_post(body):
    try: return post('/embeddings', body, tries=2)
    except Exception as e: return {'error': str(e)[:120]}
M = 'nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4'
probe = {k: try_post({'model': M, 'input': ['sales orders table'], **({'input_type': k} if k else {})}) for k in ('query', 'passage', 'document', None)}
vec = {k: (v['data'][0]['embedding'][:3] if 'data' in v else v.get('error')) for k, v in probe.items()}
print('input_type probe (first 3 dims):', json.dumps({str(k): v for k, v in vec.items()}))
def mrr(qtexts, dtexts, qkind, dkind):
    dv = embed_v(dtexts, dkind); qv = embed_v(qtexts, qkind); out = []
    for v, q in zip(qv, questions):
        ranked = sorted(names, key=lambda n: -cos(v, dv[names.index(n)]))
        out.append(metrics(ranked, q['gold'])['mrr'])
    return round(sum(out) / len(out), 3)
def embed_v(texts, kind):
    res = []
    for i in range(0, len(texts), 32):
        body = {'model': M, 'input': texts[i:i+32]}
        if kind: body['input_type'] = kind
        res += [d['embedding'] for d in post('/embeddings', body)['data']]
    return res
Q = [q['q'] for q in questions]; D = [tables[n] for n in names]
print('query/passage', mrr(Q, D, 'query', 'passage'))
print('no input_type', mrr(Q, D, None, None))
print('prefix query:/passage:', mrr(['query: ' + x for x in Q], ['passage: ' + x for x in D], None, None))
print('instruct prefix', mrr(['Instruct: Given a question, retrieve the database tables needed to answer it\nQuery: ' + x for x in Q], D, None, None))
print('query/document', mrr(Q, D, 'query', 'document') if 'data' in probe['document'] else 'document input_type rejected')
