# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 document retrieval: embed the whole corpus (NVIDIA embed), shortlist by cosine per information need,
rerank the shortlist (NVIDIA rerank), and keep a lexical completeness sweep as an independent cross-check.
Output: outputs/q1_doc_retrieval.json (+ cached embeddings in outputs/doc_embeddings.npy)."""
import json
import re
import time

import numpy as np

from common import DOCS, OUT, nvidia_post, write_json

MODELS = json.load(open(DOCS.parent.parent / 'models.json'))
EMBED, RERANK = MODELS['embed']['model'], MODELS['rerank']['model']

docs = sorted(DOCS.glob('DOC-*.md'))
ids = [p.stem for p in docs]
texts = [p.read_text() for p in docs]
heads = [t[:1200] for t in texts]   # long notices are ASN lists; header + first lines carry the meaning

cache = OUT / 'doc_embeddings.npy'
if cache.exists() and np.load(cache).shape[0] == len(ids):
    E = np.load(cache)
    embed_calls = 0
else:
    vecs, embed_calls = [], 0
    for i in range(0, len(heads), 64):
        batch = ['passage: ' + h for h in heads[i:i + 64]]
        for attempt in range(4):
            try:
                r = nvidia_post('/embeddings', {'model': EMBED, 'input': batch, 'input_type': 'passage'})
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        else:
            raise SystemExit('BLOCKER: embedding endpoint unavailable')
        embed_calls += 1
        vecs += [d['embedding'] for d in sorted(r['data'], key=lambda d: d['index'])]
    E = np.asarray(vecs, dtype=np.float32)
    np.save(cache, E)
E = E / np.linalg.norm(E, axis=1, keepdims=True)

NEEDS = {
    'supplier_revision': 'Supplier formal notice or correction revising advance shipment notice (ASN) quantities, shortfall, outage',
    'supplier_informal': 'Supplier email warning about short shipments next week',
    'expedite_quote': 'Expedite quotation: units, price per unit, delivery before need-by date, validity date',
    'priority_contract': 'Contract amendment designating a customer a priority-one account; fill firm orders first',
    'data_definitions': 'SOP data definitions: usable stock inventory status, case conversion, firm demand, allocation plan status',
    'carrier_logistics': 'Carrier or freight notice affecting shipment quantities or delivery dates',
}
retrieval = {}
for need, q in NEEDS.items():
    qv = np.asarray(nvidia_post('/embeddings', {'model': EMBED, 'input': ['query: ' + q], 'input_type': 'query'})['data'][0]['embedding'], dtype=np.float32)
    qv /= np.linalg.norm(qv)
    sims = E @ qv
    top = np.argsort(-sims)[:40]
    rr = nvidia_post('/rerank', {'model': RERANK, 'query': q, 'documents': [heads[i][:1000] for i in top]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
    retrieval[need] = {'query': q, 'hits': [{'doc': ids[top[r['index']]], 'title': texts[top[r['index']]].splitlines()[0].lstrip('# '),
                                              'rerank_score': round(r['relevance_score'], 3), 'cosine': round(float(sims[top[r['index']]]), 4)}
                                             for r in ranked[:8]]}

# Independent lexical sweep (completeness check, not retrieval): everything that is not a routine boilerplate memo
routine = re.compile(r'^Routine ', re.M)
nonroutine = [(ids[i], texts[i].splitlines()[0].lstrip('# ')) for i in range(len(ids)) if not routine.search(texts[i])]
asn_mentions = [ids[i] for i in range(len(ids)) if re.search(r'ASN \d+', texts[i])]
reranked_top = {h['doc'] for v in retrieval.values() for h in v['hits'][:5]}
write_json('q1_doc_retrieval.json', {
    'backend': f'NVIDIA hosted embed ({EMBED}) + rerank ({RERANK}); numpy cosine on CPU',
    'corpus_docs': len(ids), 'embed_batches_called': embed_calls, 'embedding_dim': int(E.shape[1]),
    'retrieval': retrieval,
    'lexical_sweep': {'non_routine_docs': nonroutine, 'docs_mentioning_ASN': asn_mentions,
                      'non_routine_missed_by_rerank_top5': sorted({d for d, _ in nonroutine} - reranked_top)},
})
print(json.dumps({k: [h['doc'] + ' ' + h['title'] for h in v['hits'][:4]] for k, v in retrieval.items()}, indent=1))
print('non-routine missed by rerank top5:', sorted({d for d, _ in nonroutine} - reranked_top))
