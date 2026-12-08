# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 document retrieval: NVIDIA Nemotron embed (dense recall over all 8012 docs) + Nemotron rerank (precision).
Hosted models run on NVIDIA inference API; the cosine search itself is NumPy (CPU)."""
import json, os, re, urllib.request, urllib.error, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import DATA, OUT, save_json, backend

EP = os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/')
KEY = os.environ['NVIDIA_INFERENCE_API_KEY']
M = json.load(open(DATA.parent / 'models.json'))
EMB, RR = M['embed']['model'], M['rerank']['model']


def post(path, body, tries=5):
    for i in range(tries):
        try:
            r = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                       headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(r, timeout=180))
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def embed(texts, kind):
    # inference-api requires input_type for this model (observed 400 without it); also prefix per models.json
    body = {'model': EMB, 'input': [f'{kind}: {t}' for t in texts], 'input_type': kind}
    return [d['embedding'] for d in sorted(post('/embeddings', body)['data'], key=lambda d: d['index'])]


docs = sorted((DATA / 'docs').glob('*.md'))
ids = [p.stem for p in docs]
texts = [p.read_text()[:1500] for p in docs]
cache = OUT / 'doc_embeddings.npy'
if cache.exists() and (OUT / 'doc_embeddings_ids.json').exists() and json.load(open(OUT / 'doc_embeddings_ids.json')) == ids:
    E = np.load(cache)
else:
    batches = [texts[i:i + 64] for i in range(0, len(texts), 64)]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda b: embed(b, 'passage'), batches))
    E = np.array([v for b in res for v in b], dtype=np.float32)
    np.save(cache, E)
    json.dump(ids, open(OUT / 'doc_embeddings_ids.json', 'w'))
E = E / np.linalg.norm(E, axis=1, keepdims=True)

QUERIES = {
    'supplier_revision': 'formal supplier notice revising advance shipment notice quantities due to outage or shortage',
    'supplier_correction': 'correction to supplier notice, revised shipment quantities again after partial recovery',
    'priority_contracts': 'contract amendment designating customer as priority account to fill firm orders first',
    'expedite_quotes': 'expedite quotation price per unit delivered before need-by date validity',
    'data_definitions': 'definition of usable stock, firm demand, current allocation plan status, units of measure',
    'informal_shortage': 'email heads up about shortage on frames and sensors next week',
}
qv = np.array(embed(list(QUERIES.values()), 'query'), dtype=np.float32)
qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
out = {'backend': f'NVIDIA hosted embed {EMB} + rerank {RR}; cosine search NumPy {np.__version__} (CPU)',
       'n_docs': len(ids), 'truncation_chars': 1500, 'queries': {}}
for (name, qtext), v in zip(QUERIES.items(), qv):
    sims = E @ v
    top = np.argsort(-sims)[:40]
    rr = post('/rerank', {'model': RR, 'query': qtext, 'documents': [texts[i][:1200] for i in top]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
    out['queries'][name] = {'query': qtext, 'top': [
        {'doc': ids[top[r['index']]], 'title': texts[top[r['index']]].splitlines()[0],
         'rerank': round(r['relevance_score'], 3), 'cosine': round(float(sims[top[r['index']]]), 4)} for r in ranked[:8]]}
    print(name, [(t['doc'], t['title'][:50], t['rerank']) for t in out['queries'][name]['top'][:5]])
save_json('q1_doc_retrieval.json', out)
