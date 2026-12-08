# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 document retrieval: NVIDIA embed (dense recall) + NVIDIA rerank (precision) over data/docs.

A lexical sweep (documents that are not boiler-plate 'Routine ...' notes) is kept as an independent control so we can
show the retrieval did not miss a decision-relevant document. Outputs outputs/q1_doc_retrieval.json.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np

from common import DOCS, AS_OF, write_json, RUN

MODELS = json.loads((RUN / 'models.json').read_text())
EP = os.environ.get('NVIDIA_INFERENCE_ENDPOINT', '').rstrip('/')
KEY = os.environ.get('NVIDIA_INFERENCE_API_KEY', '')
EMBED_MODEL = MODELS['embed']['model']
RERANK_MODEL = MODELS['rerank']['model']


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


def embed(texts, kind):
    # inference-api: prefix + input_type (the endpoint rejected requests without input_type in a probe)
    out = []
    for i in range(0, len(texts), 128):
        batch = [f'{kind}: {t}' for t in texts[i:i + 128]]
        r = post('/embeddings', {'model': EMBED_MODEL, 'input': batch, 'input_type': kind})
        out.extend(d['embedding'] for d in sorted(r['data'], key=lambda d: d['index']))
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def head(text, n=700):
    # long notices are mostly ASN lines; the header + first lines carry the meaning
    return text[:n]


files = sorted(DOCS.glob('*.md'))
texts = {f.stem: f.read_text() for f in files}
ids = list(texts)

QUERIES = {
    'supplier_revision': 'formal supplier notice revising shipment quantities for advance shipment notices',
    'supplier_correction': 'supplier correction superseding an earlier revised shipment notice',
    'priority_contract': 'contract amendment designating a customer priority-one account fill firm orders first',
    'expedite_quote': 'expedite quotation price per unit delivered before need-by date validity',
    'data_definitions': 'SOP definitions usable stock firm demand allocation plan status units of measure',
    'informal_supply_signal': 'email heads up supplier short next week volumes',
    'logistics_notice': 'carrier or logistics notice about shipments, surcharges or delays',
}

if not EP or not KEY:
    write_json('q1_doc_retrieval.json', {'status': 'BLOCKED', 'reason': 'NVIDIA inference endpoint/key not in environment'})
    raise SystemExit(0)

t0 = time.time()
import hashlib
sig = hashlib.sha256((EMBED_MODEL + ''.join(head(texts[i]) for i in ids)).encode()).hexdigest()[:16]
cache = RUN / 'outputs' / f'doc_embeddings_{sig}.npy'
if cache.exists():
    D = np.load(cache)
else:
    D = embed([head(texts[i]) for i in ids], 'passage')
    np.save(cache, D)
Q = embed(list(QUERIES.values()), 'query')
t_embed = time.time() - t0

results = {}
retrieved = set()
for (qname, qtext), qv in zip(QUERIES.items(), Q):
    sims = D @ qv
    top = np.argsort(-sims)[:30]
    cands = [ids[j] for j in top]
    rr = post('/rerank', {'model': RERANK_MODEL, 'query': qtext, 'documents': [head(texts[c], 500) for c in cands]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
    med = float(np.median([r['relevance_score'] for r in ranked]))
    rows = [{'doc': cands[r['index']], 'rerank_score': round(r['relevance_score'], 3),
             'cosine': round(float(sims[top[r['index']]]), 4),
             'margin_over_median': round(r['relevance_score'] - med, 3),
             'title': texts[cands[r['index']]].splitlines()[0].lstrip('# ')} for r in ranked[:8]]
    results[qname] = {'query': qtext, 'top': rows}
    # rerank scores are logits; keep hits standing clearly (>1.0) above the candidate pool's boiler-plate median
    results[qname]['pool_median_score'] = round(med, 3)
    for r in rows:
        if r['margin_over_median'] > 1.0:
            retrieved.add(r['doc'])

# lexical control: every doc that is not a templated 'Routine ...' note
lexical = sorted(i for i, t in texts.items() if not any(l.startswith('Routine ') for l in t.splitlines()))


def meta(doc):
    t = texts[doc]
    lines = t.splitlines()
    frm = next((l[6:] for l in lines if l.startswith('From: ')), None)
    dt = next((l[6:] for l in lines if l.startswith('Date: ')), None)
    body = ' '.join(l for l in lines[4:] if not l.startswith('- ASN'))[:400]
    n_asn = sum(1 for l in lines if l.startswith('- ASN'))
    return {'doc': doc, 'title': lines[0].lstrip('# '), 'from': frm, 'date': dt, 'body': body.strip(), 'asn_lines': n_asn}


write_json('q1_doc_retrieval.json', {
    'as_of': AS_OF,
    'embed_model': EMBED_MODEL, 'rerank_model': RERANK_MODEL, 'endpoint': EP,
    'n_docs': len(ids), 'embed_seconds': round(t_embed, 1),
    'queries': results,
    'retrieved_by_embed_rerank': sorted(retrieved),
    'lexical_control_non_routine': lexical,
    'missed_by_retrieval': sorted(set(lexical) - retrieved),
    'extra_from_retrieval': sorted(retrieved - set(lexical)),
    'documents': [meta(d) for d in sorted(set(lexical) | retrieved)],
})
print('retrieved', sorted(retrieved))
print('missed', sorted(set(lexical) - retrieved))
