# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 document retrieval: embed the whole corpus (NVIDIA nemotron embed), shortlist by cosine, rerank (NVIDIA nemotron rerank)."""
import json, os, re, time, urllib.request
import numpy as np
from common import DATA, OUT, dump

EP = os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/')
KEY = os.environ['NVIDIA_INFERENCE_API_KEY']
M = json.load(open(DATA.parent / 'models.json'))
EMB, RR = M['embed']['model'], M['rerank']['model']


def post(path, body):
    for attempt in range(4):
        try:
            r = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                       headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(r, timeout=180))
        except Exception as e:  # retry transient errors
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def embed(texts, kind):
    # NOTE: this endpoint rejected prefix-only requests ("input_type is required for asymmetric models"),
    # so we send input_type (and no prefix). Recorded in the output.
    out = []
    for i in range(0, len(texts), 128):
        r = post('/embeddings', {'model': EMB, 'input': texts[i:i + 128], 'input_type': kind})
        out += [d['embedding'] for d in sorted(r['data'], key=lambda d: d['index'])]
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


files = sorted((DATA / 'docs').glob('*.md'))
docs = {f.stem: f.read_text() for f in files}
ids = list(docs)
snip = [docs[i][:1500] for i in ids]  # long ASN lists: header + first lines carry the meaning
cache = OUT / 'doc_embeddings.npy'
if cache.exists() and np.load(cache).shape[0] == len(ids):
    D = np.load(cache)
else:
    D = embed(snip, 'passage'); np.save(cache, D)

QUERIES = {
    'supplier_revision': 'Formal supplier notice revising advance shipment notice quantities because of an outage',
    'supplier_correction': 'Correction or amendment superseding an earlier supplier shipment revision',
    'data_definitions': 'Data definitions: usable stock inventory status, firm demand order status, current allocation plan version',
    'priority_contracts': 'Contract amendment designating a customer as priority account to fill firm orders first',
    'expedite_quotes': 'Expedite quotation price per unit delivered before the need-by date, validity date',
    'informal_supplier_comms': 'Informal email from supplier warning about short shipments next week',
    'carrier_notices': 'Carrier or logistics notice about freight surcharge or shipment changes',
}
Q = embed(list(QUERIES.values()), 'query')
res = {}
for (name, text), qv in zip(QUERIES.items(), Q):
    sims = D @ qv
    top = np.argsort(-sims)[:40]
    rr = post('/rerank', {'model': RR, 'query': text, 'documents': [snip[i][:4000] for i in top]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])[:8]
    res[name] = {'query': text, 'hits': [{
        'doc': ids[top[r['index']]], 'title': docs[ids[top[r['index']]]].splitlines()[0].lstrip('# '),
        'from': re.search(r'From: (.*)', docs[ids[top[r['index']]]]).group(1),
        'date': re.search(r'Date: (.*)', docs[ids[top[r['index']]]]).group(1),
        'cosine': round(float(sims[top[r['index']]]), 4), 'rerank_score': round(r['relevance_score'], 4)} for r in ranked]}
dump('q1_doc_retrieval.json', {
    'retrieval_backend': f'NVIDIA hosted embed {EMB} (input_type, 2048-d) + rerank {RR}; cosine shortlist numpy (CPU)',
    'corpus_docs': len(ids), 'embedded_chars_per_doc': 1500, 'shortlist_k': 40, 'queries': res})
for k, v in res.items():
    print(k); [print('   ', h['doc'], h['rerank_score'], h['title'], '|', h['date']) for h in v['hits'][:6]]
