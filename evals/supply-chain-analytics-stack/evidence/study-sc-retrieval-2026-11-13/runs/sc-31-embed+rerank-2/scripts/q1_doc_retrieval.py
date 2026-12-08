# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 document retrieval: NVIDIA embed (dense recall) + NVIDIA rerank (precision) over data/docs.

Hosted models (models.json): nemotron-3.5-embed-1b-nvfp4 (/embeddings), nemotron-3.5-rerank-8b-bf16 (/rerank).
Endpoint note: this inference-api deployment REQUIRES `input_type` (query/passage) for the embed model; the
prefix-only form returned HTTP 400, so input_type is sent. Cosine top-k and merging are numpy (CPU).
Output: outputs/q1_doc_retrieval.json (+ cached embeddings outputs/doc_embeddings.npy).
"""
import json, os, re, time, urllib.request, urllib.error
from pathlib import Path
import numpy as np

RUN = Path(__file__).resolve().parents[1]
DOCS = RUN / 'data' / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
EP = os.environ.get('NVIDIA_INFERENCE_ENDPOINT', '').rstrip('/')
KEY = os.environ.get('NVIDIA_INFERENCE_API_KEY', '')
M = json.load(open(RUN / 'models.json'))
EMB, RRK = M['embed']['model'], M['rerank']['model']


def post(path, body, tries=4):
    for t in range(tries):
        req = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
        try:
            return json.load(urllib.request.urlopen(req, timeout=180))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


files = sorted(DOCS.glob('*.md'))
texts = [f.read_text() for f in files]
ids = [f.stem for f in files]
snip = [t[:700] for t in texts]  # long notices: header + first lines carry the meaning

cache = OUT / 'doc_embeddings.npy'
if cache.exists() and np.load(cache).shape[0] == len(files):
    E = np.load(cache)
else:
    from concurrent.futures import ThreadPoolExecutor
    B = 32

    def emb(i):
        r = post('/embeddings', {'model': EMB, 'input': snip[i:i + B], 'input_type': 'passage'})
        return [d['embedding'] for d in sorted(r['data'], key=lambda d: d['index'])]
    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(emb, range(0, len(snip), B)))
    E = np.asarray([v for p in parts for v in p], dtype=np.float32)
    np.save(cache, E)
E = E / np.linalg.norm(E, axis=1, keepdims=True)

QUERIES = {
    'supplier_quantity_revision': 'formal supplier notice revising advance shipment notice quantities because of a shortage or outage',
    'supplier_correction': 'correction or update to a supplier shipment revision notice',
    'informal_supplier_signal': 'email from supplier warning shipments will be short next week',
    'expedite_quotes': 'expedite quotation price per unit delivered before need-by date validity',
    'customer_priority_contracts': 'contract amendment designating a priority-one customer account to fill firm orders first',
    'data_definitions': 'SOP data definitions usable stock inventory status firm demand allocation plan version',
    'freight_carrier_changes': 'carrier freight surcharge or logistics change affecting shipments',
}
K, RK = 60, 25
results = {}
for name, q in QUERIES.items():
    qv = np.asarray(post('/embeddings', {'model': EMB, 'input': [q], 'input_type': 'query'})['data'][0]['embedding'], dtype=np.float32)
    qv /= np.linalg.norm(qv)
    sims = E @ qv
    top = np.argsort(-sims)[:K]
    rr = post('/rerank', {'model': RRK, 'query': q, 'documents': [texts[i][:2000] for i in top]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])[:RK]
    results[name] = {'query': q, 'hits': [
        {'doc': ids[top[r['index']]], 'title': texts[top[r['index']]].splitlines()[0].lstrip('# '),
         'rerank_score': round(r['relevance_score'], 3), 'cosine': round(float(sims[top[r['index']]]), 4),
         'cosine_rank': int(r['index']) + 1} for r in ranked]}

# Selection: a hit is decision-relevant if its rerank score clears the query's own noise band
# (median score of reranked ranks 5..25) by > 0.5. Relative, because absolute rerank logits vary by query.
routine = re.compile(r'^# .* #\d+$')
selected = {}
for name, r in results.items():
    noise = float(np.median([h['rerank_score'] for h in r['hits'][4:]]))
    r['noise_band'] = round(noise, 3)
    for h in r['hits'][:10]:
        if h['rerank_score'] > noise + 0.5:
            selected.setdefault(h['doc'], {'title': h['title'], 'queries': []})['queries'].append(name)

# Lexical completeness check (CPU control): every non-template doc in the corpus.
nontemplate = [ids[i] for i, t in enumerate(texts) if not routine.match(t.splitlines()[0])]
out = {
    'backend': 'NVIDIA hosted embed+rerank (inference-api) for retrieval; numpy cosine on CPU; regex completeness check is a CPU control',
    'embed_model': EMB, 'rerank_model': RRK, 'endpoint': EP, 'n_docs': len(files),
    'embed_input_type_note': 'input_type required by endpoint (prefix-only form rejected with HTTP 400)',
    'queries': results, 'selected_docs': selected,
    'nontemplate_docs_by_title_pattern': nontemplate,
    'recall_of_nontemplate_by_retrieval': sorted(set(nontemplate) - set(selected)),
}
json.dump(out, open(OUT / 'q1_doc_retrieval.json', 'w'), indent=1)
print(json.dumps({k: v['title'] + ' <- ' + ','.join(v['queries']) for k, v in selected.items()}, indent=1))
print('missed by retrieval:', out['recall_of_nontemplate_by_retrieval'])
