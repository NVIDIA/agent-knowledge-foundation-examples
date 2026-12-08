# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 document retrieval: NVIDIA embed (nemotron-3.5-embed) dense recall + NVIDIA rerank (nemotron-3.5-rerank),
cross-checked against an exhaustive lexical scan of all 8012 docs (CPU control)."""
import os, json, re, time, urllib.request, concurrent.futures as cf
import numpy as np
import pandas as pd
from common import DATA, OUT, write_json, write_csv, backend

EP = os.environ.get('NVIDIA_INFERENCE_ENDPOINT', '').rstrip('/')
KEY = os.environ.get('NVIDIA_INFERENCE_API_KEY')
M = json.load(open(DATA.parent / 'models.json'))
EMB, RR = M['embed']['model'], M['rerank']['model']
if not EP or not KEY:
    write_json('q1_retrieval.json', {'status': 'BLOCKED', 'reason': 'NVIDIA endpoint/key missing'}); raise SystemExit(1)


def post(path, body, tries=4):
    for i in range(tries):
        try:
            r = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                       headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(r, timeout=180))
        except Exception as e:
            if i == tries - 1: raise
            time.sleep(2 * (i + 1))


docs = []
for p in sorted((DATA / 'docs').glob('*.md')):
    t = p.read_text()
    lines = t.splitlines()
    docs.append({'doc_id': p.stem, 'title': lines[0].lstrip('# ').strip(),
                 'from': next((l[6:] for l in lines if l.startswith('From:')), ''),
                 'date': next((l[6:] for l in lines if l.startswith('Date:')), ''),
                 'chars': len(t), 'text': t[:1800]})
D = pd.DataFrame(docs)

cache = OUT / 'doc_embeddings.npy'
if cache.exists() and np.load(cache).shape[0] == len(D):
    E = np.load(cache)
else:
    batches = [list(range(i, min(i + 64, len(D)))) for i in range(0, len(D), 64)]
    def emb(ix):
        out = post('/embeddings', {'model': EMB, 'input': ['passage: ' + D.text[i] for i in ix], 'input_type': 'passage'})
        return ix, [d['embedding'] for d in sorted(out['data'], key=lambda d: d['index'])]
    E = np.zeros((len(D), M['embed']['dimensions']), dtype=np.float32)
    with cf.ThreadPoolExecutor(8) as ex:
        for ix, vecs in ex.map(emb, batches):
            E[ix] = np.array(vecs, dtype=np.float32)
    np.save(cache, E)
E = E / np.linalg.norm(E, axis=1, keepdims=True)

QUERIES = {
    'supplier_revision': 'Supplier notice revising advance shipment notice quantities because of an outage or shortage',
    'supplier_correction': 'Correction to a supplier notice superseding earlier revised shipment quantities',
    'expedite_quote': 'Expedite quotation: units delivered before the need-by date, price per unit and validity date',
    'customer_priority': 'Contract amendment designating a customer as a priority account for firm orders',
    'data_definitions': 'Data definitions for usable stock, inventory status, firm demand and current allocation plan',
    'freight_carrier': 'Carrier or freight notice about shipment quantities or surcharges',
}
qv = post('/embeddings', {'model': EMB, 'input': ['query: ' + q for q in QUERIES.values()], 'input_type': 'query'})
Q = np.array([d['embedding'] for d in sorted(qv['data'], key=lambda d: d['index'])], dtype=np.float32)
Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
S = Q @ E.T
rows = []
for qi, (qk, qt) in enumerate(QUERIES.items()):
    top = np.argsort(-S[qi])[:40]
    rr = post('/rerank', {'model': RR, 'query': qt, 'documents': [D.text[i][:1500] for i in top]})
    for r in rr['results']:
        i = int(top[r['index']])
        rows.append({'query': qk, 'doc_id': D.doc_id[i], 'title': D.title[i], 'from': D['from'][i], 'date': D.date[i],
                     'dense_rank': int(r['index']) + 1, 'cosine': float(S[qi, i]), 'rerank_score': float(r['relevance_score'])})
H = pd.DataFrame(rows).sort_values(['query', 'rerank_score'], ascending=[True, False])
H['rerank_rank'] = H.groupby('query').cumcount() + 1
write_csv('q1_retrieval_hits.csv', H[H.rerank_rank <= 10])

# Exhaustive lexical control: every doc whose body is not a templated "Routine ..." line.
body = [re.split(r'\n\n', t, maxsplit=2)[-1].strip() if t.count('\n\n') >= 2 else t for t in D.text]
D['routine'] = [b.startswith('Routine') for b in body]
special = D[~D.routine][['doc_id', 'title', 'from', 'date', 'chars']]
top5 = set(H[H.rerank_rank <= 5].doc_id)
special['in_rerank_top5'] = special.doc_id.isin(top5)
write_csv('q1_substantive_docs.csv', special)
write_json('q1_retrieval.json', {
    'embed_model': EMB, 'rerank_model': RR, 'endpoint': EP, 'docs_indexed': len(D),
    'note': 'Embedding/rerank ran remotely on NVIDIA inference API; cosine top-40 + rerank done in numpy (CPU).',
    'routine_template_docs': int(D.routine.sum()), 'substantive_docs': special.doc_id.tolist(),
    'substantive_recalled_in_rerank_top5': int(special.in_rerank_top5.sum()),
    'top3_by_query': {k: g.head(3)[['doc_id', 'title', 'rerank_score']].to_dict('records') for k, g in H.groupby('query')}})
print(special.to_string()); print(H[H.rerank_rank <= 3][['query', 'doc_id', 'title', 'rerank_score']].to_string())
