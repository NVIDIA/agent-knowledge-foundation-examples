# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q0: find decision-relevant documents in data/docs with NVIDIA embed + rerank (hosted models).

Embeds every document (title + first 1500 chars) with the embed model, retrieves the top 40 per query by
cosine similarity, then reranks those with the rerank model. Embeddings are cached in outputs/ so a rerun
does not re-bill. Output: outputs/doc_retrieval.json (ranked hits per query) and outputs/doc_register.csv.
"""
import json, os, re, time, urllib.request, concurrent.futures as cf
from pathlib import Path
import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
DOCS = RUN / 'data' / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
models = json.load(open(RUN / 'models.json'))
EP = os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/')
KEY = os.environ['NVIDIA_INFERENCE_API_KEY']
EMBED, RERANK = models['embed']['model'], models['rerank']['model']


def post(path, body, tries=4):
    for t in range(tries):
        try:
            req = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                         headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(req, timeout=180))
        except Exception as e:  # retry transient errors
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


def embed(texts, kind):
    # inference-api: prefix + (observed) input_type is required by the endpoint for this asymmetric model
    d = post('/embeddings', {'model': EMBED, 'input': [f'{kind}: {t}' for t in texts], 'input_type': kind})
    return np.array([r['embedding'] for r in sorted(d['data'], key=lambda r: r['index'])], dtype=np.float32)


files = sorted(DOCS.glob('*.md'))
texts = {f.stem: f.read_text() for f in files}
ids = list(texts)
cache = OUT / 'doc_embeddings.npz'
if cache.exists() and list(np.load(cache)['ids']) == ids:
    E = np.load(cache)['E']
else:
    batches = [ids[i:i + 128] for i in range(0, len(ids), 128)]
    with cf.ThreadPoolExecutor(6) as ex:
        parts = list(ex.map(lambda b: embed([texts[i][:1500] for i in b], 'passage'), batches))
    E = np.vstack(parts)
    np.savez_compressed(cache, ids=np.array(ids), E=E)
E = E / np.linalg.norm(E, axis=1, keepdims=True)

QUERIES = {
    'supplier_notice': 'formal supplier notice revising advance shipment notice quantities because of an outage',
    'supplier_correction': 'correction or amendment to a supplier notice that revises shipment quantities again',
    'informal_supplier': 'informal email from supplier warning of a shortage next week',
    'expedite_quote': 'expedite quotation price per unit delivered before the need-by date, quote validity',
    'customer_priority': 'contract amendment designating a customer as a priority account, fill firm orders first',
    'data_definitions': 'SOP definitions of usable stock, inventory status, firm demand, allocation plan status',
    'logistics_notice': 'carrier or logistics notice affecting shipment quantities or freight',
}
qE = embed(list(QUERIES.values()), 'query')
qE = qE / np.linalg.norm(qE, axis=1, keepdims=True)
result = {'backend': 'numpy cosine retrieval (CPU) + hosted NVIDIA embed/rerank', 'embed_model': EMBED,
          'rerank_model': RERANK, 'endpoint': EP, 'n_docs': len(ids), 'queries': {}}
for (name, q), qv in zip(QUERIES.items(), qE):
    sims = E @ qv
    top = np.argsort(-sims)[:40]
    cand = [ids[i] for i in top]
    rr = post('/rerank', {'model': RERANK, 'query': q, 'documents': [texts[c][:2000] for c in cand]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
    result['queries'][name] = {'query': q, 'hits': [
        {'doc': cand[r['index']], 'title': texts[cand[r['index']]].splitlines()[0].lstrip('# '),
         'rerank_score': round(r['relevance_score'], 3), 'cosine': round(float(sims[top[r['index']]]), 4)}
        for r in ranked[:8]]}
json.dump(result, open(OUT / 'doc_retrieval.json', 'w'), indent=1)

# Register of every top-3 reranked hit with header metadata (authority assessed in answers/q1.md)
rows = []
for name, v in result['queries'].items():
    for h in v['hits'][:3]:
        t = texts[h['doc']]
        frm = re.search(r'^From: (.*)$', t, re.M)
        dt = re.search(r'^Date: (.*)$', t, re.M)
        rows.append({'query': name, 'doc': h['doc'], 'title': h['title'], 'from': frm.group(1) if frm else None,
                     'date': dt.group(1) if dt else None, 'rerank_score': h['rerank_score']})
pd.DataFrame(rows).to_csv(OUT / 'doc_register.csv', index=False)
for name, v in result['queries'].items():
    print(name, [(h['doc'], h['title'][:45], h['rerank_score']) for h in v['hits'][:4]])
