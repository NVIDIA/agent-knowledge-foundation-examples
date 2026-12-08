# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 document retrieval: embed the whole corpus (NVIDIA embed model), retrieve per query by cosine,
rerank the top candidates (NVIDIA rerank model). Outputs outputs/q1_retrieval.json.
The embedding matrix is cached in outputs/doc_embeddings.npy (keyed by doc list) so reruns only call rerank.
"""
import json, os, time, urllib.request, urllib.error
from pathlib import Path
import numpy as np

RUN = Path(__file__).resolve().parents[1]
DOCS = RUN / 'data' / 'docs'
OUT = RUN / 'outputs'; OUT.mkdir(exist_ok=True)
models = json.loads((RUN / 'models.json').read_text())
EMBED, RERANK = models['embed']['model'], models['rerank']['model']
EP = os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/')
KEY = os.environ['NVIDIA_INFERENCE_API_KEY']
MAXC = 1500  # chars of each document sent to embed / rerank (head carries title, sender, date, purpose)


def post(path, body, tries=4):
    for t in range(tries):
        try:
            r = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                       headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(r, timeout=180))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


def embed(texts, kind):
    # inference-api: prefix texts; this deployment ALSO rejects requests without input_type (HTTP 400 observed), so send both
    out = []
    for i in range(0, len(texts), 128):
        d = post('/embeddings', {'model': EMBED, 'input': [f'{kind}: {t}' for t in texts[i:i + 128]], 'input_type': kind})
        out += [x['embedding'] for x in sorted(d['data'], key=lambda x: x['index'])]
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


files = sorted(DOCS.glob('*.md'))
ids = [f.stem for f in files]
texts = [f.read_text()[:MAXC] for f in files]
cache_e, cache_i = OUT / 'doc_embeddings.npy', OUT / 'doc_embeddings_ids.json'
if cache_e.exists() and cache_i.exists() and json.loads(cache_i.read_text()) == ids:
    E = np.load(cache_e); embedded_now = False
else:
    E = embed(texts, 'passage'); np.save(cache_e, E); cache_i.write_text(json.dumps(ids)); embedded_now = True

QUERIES = {
    'supplier_revision': 'formal supplier notice revising advance shipment notice quantities because of an outage',
    'supplier_correction': 'correction or revision to an earlier supplier notice about shipment quantities',
    'informal_supplier': 'email from supplier warning shipments will be short next week',
    'expedite_quote': 'expedite quotation price per unit delivered before need-by date, validity',
    'contract_priority': 'contract amendment designating a customer priority account to be filled first',
    'data_definitions': 'SOP data definitions usable stock firm demand allocation plan status',
    'carrier_logistics': 'carrier or freight notice affecting shipment quantities',
}
TOPK = 40
Q = embed(list(QUERIES.values()), 'query')
res = {}
for (name, qtext), qv in zip(QUERIES.items(), Q):
    sims = E @ qv
    cand = np.argsort(-sims)[:TOPK]
    rr = post('/rerank', {'model': RERANK, 'query': qtext, 'documents': [texts[i] for i in cand]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
    res[name] = {'query': qtext, 'hits': [{
        'doc': ids[cand[r['index']]], 'title': texts[cand[r['index']]].splitlines()[0].lstrip('# '),
        'cosine': round(float(sims[cand[r['index']]]), 4), 'cosine_rank': int(r['index']) + 1,
        'rerank_score': round(r['relevance_score'], 4)} for r in ranked[:10]]}

out = {'backend': f'NVIDIA hosted embed ({EMBED}) + rerank ({RERANK}) via {EP}; cosine/top-k in numpy {np.__version__} (CPU)',
       'corpus_docs': len(ids), 'chars_per_doc': MAXC, 'embedded_this_run': embedded_now,
       'candidates_per_query': TOPK, 'queries': res}
(OUT / 'q1_retrieval.json').write_text(json.dumps(out, indent=1))
for n, r in res.items():
    print(n, [(h['doc'], h['title'][:45], h['rerank_score']) for h in r['hits'][:6]])
