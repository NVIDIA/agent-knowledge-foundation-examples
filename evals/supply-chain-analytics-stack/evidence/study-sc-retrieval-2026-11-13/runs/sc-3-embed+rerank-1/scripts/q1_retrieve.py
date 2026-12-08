# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 document retrieval: NVIDIA embed (dense recall) + NVIDIA rerank (precision) over data/docs.
Embedding calls use input_type (the endpoint rejected prefix-only requests with HTTP 400 'input_type required')."""
import json, re
import numpy as np
from common import DATA, OUT, MODELS, nv_post, write_json, backend

EMB, RR = MODELS['embed']['model'], MODELS['rerank']['model']
docs = sorted((DATA / 'docs').glob('DOC-*.md'))
texts = {d.stem: d.read_text() for d in docs}
ids = list(texts)

cache = OUT / 'doc_embeddings.npy'
if cache.exists() and len(np.load(cache)) == len(ids):
    E = np.load(cache)
else:
    vecs = []
    for i in range(0, len(ids), 64):
        batch = [texts[k][:2000] for k in ids[i:i + 64]]
        r = nv_post('/embeddings', {'model': EMB, 'input': batch, 'input_type': 'passage'})
        vecs += [d['embedding'] for d in sorted(r['data'], key=lambda d: d['index'])]
    E = np.asarray(vecs, dtype=np.float32)
    np.save(cache, E)
E = E / np.linalg.norm(E, axis=1, keepdims=True)

QUERIES = {
    'supplier_cut': 'formal supplier notice revising or cutting shipment quantities on advance shipment notices',
    'supplier_correction': 'correction or update to a supplier shipment revision notice',
    'informal_supplier': 'informal email from supplier about next week volumes',
    'expedite_quote': 'expedite quotation price per unit lead time validity for air freight',
    'contract_priority': 'contract amendment giving customer priority allocation or service level during shortage',
    'definitions': 'SOP data definitions usable stock firm demand allocation plan status',
    'allocation_policy': 'allocation rule policy for sharing constrained supply across sites fair share',
    'carrier': 'carrier surcharge or delay affecting inbound shipments',
}
results = {}
for name, qtext in QUERIES.items():
    qv = np.asarray(nv_post('/embeddings', {'model': EMB, 'input': [qtext], 'input_type': 'query'})['data'][0]['embedding'], dtype=np.float32)
    qv /= np.linalg.norm(qv)
    sims = E @ qv
    top = np.argsort(-sims)[:40]
    cand = [ids[i] for i in top]
    rr = nv_post('/rerank', {'model': RR, 'query': qtext, 'documents': [texts[c][:3000] for c in cand]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
    results[name] = [{'doc': cand[r['index']], 'rerank_score': round(r['relevance_score'], 3),
                      'cosine': round(float(sims[top[r['index']]]), 4),
                      'title': texts[cand[r['index']]].splitlines()[0]} for r in ranked[:10]]

# lexical cross-check (CPU control): titles that are not the routine templates
routine = re.compile(r'^# (Returns Policy Reminder|Warehouse Safety Bulletin|Cycle Count Results|Holiday Staffing Plan|Packaging Spec Change|It Maintenance Window|Demand Review Minutes|Carrier Scorecard|Quarterly Business Review Notes|Supplier Onboarding Checklist) #\d+$')
nonroutine = sorted(k for k in ids if not routine.match(texts[k].splitlines()[0]))
retrieved = {d['doc'] for v in results.values() for d in v}
write_json('q1_retrieval.json', {
    'backend': f'NVIDIA embed {EMB} + rerank {RR} (hosted); numpy cosine on CPU; {backend()}',
    'n_docs': len(ids), 'embed_text_chars': 2000, 'queries': QUERIES, 'results': results,
    'lexical_nonroutine_docs': {k: texts[k].splitlines()[0] for k in nonroutine},
    'nonroutine_missed_by_retrieval_top10': [k for k in nonroutine if k not in retrieved]})
for n, v in results.items():
    print(n, [(d['doc'], d['rerank_score'], d['title'][:50]) for d in v[:4]])
print('nonroutine', len(nonroutine), 'missed', [k for k in nonroutine if k not in retrieved])
