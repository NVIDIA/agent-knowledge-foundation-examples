# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 evidence retrieval over data/docs with NVIDIA embed (dense recall) + NVIDIA rerank (precision).

Dense stage: nemotron embed over every document (first 1500 chars), cosine top-K per query.
Rerank stage: nemotron rerank over the dense top-K. A lexical keyword scan is kept as a recall CONTROL only.
"""
import json, os, re, time, urllib.request, urllib.error
import numpy as np
from common import DATA, OUT, dump, backend

EP = os.environ.get('NVIDIA_INFERENCE_ENDPOINT', '').rstrip('/')
KEY = os.environ.get('NVIDIA_INFERENCE_API_KEY', '')
MODELS = json.load(open(DATA.parent / 'models.json'))
EMB, RR = MODELS['embed']['model'], MODELS['rerank']['model']
TOPK = 40

QUERIES = {
    'supplier_revision': 'formal supplier notice revising advance shipment notice quantities because of an outage',
    'supplier_correction': 'correction to a supplier notice revising shipment quantities again',
    'informal_supplier': 'email from supplier warning about short shipment next week',
    'data_definitions': 'SOP data definitions: usable stock inventory status, firm demand order status, current allocation plan version',
    'priority_contract': 'contract amendment designating a customer a priority account to fill firm orders first',
    'expedite_quote': 'expedite quotation: units, price per unit, delivery before need-by date, validity date',
    'carrier_notice': 'carrier or logistics notice affecting shipments or freight',
}


def post(path, body, tries=4):
    for i in range(tries):
        req = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
        try:
            return json.load(urllib.request.urlopen(req, timeout=180))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def embed(texts, input_type):
    # This endpoint rejected requests without input_type (HTTP 400 "input_type parameter is required"),
    # and returns distinct vectors per input_type, so input_type is sent and no text prefix is added.
    out = []
    for i in range(0, len(texts), 128):
        r = post('/embeddings', {'model': EMB, 'input': texts[i:i + 128], 'input_type': input_type})
        out += [d['embedding'] for d in sorted(r['data'], key=lambda d: d['index'])]
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    if not EP or not KEY:
        dump('q1_doc_retrieval.json', {'status': 'BLOCKED', 'reason': 'NVIDIA endpoint/key not in environment'})
        raise SystemExit('blocked: no endpoint')
    files = sorted((DATA / 'docs').glob('*.md'))
    ids = [f.stem for f in files]
    texts = [f.read_text() for f in files]
    cache = OUT / 'doc_embeddings.npz'
    if cache.exists() and list(np.load(cache)['ids']) == ids:
        D = np.load(cache)['emb']; emb_calls = 'cached'
    else:
        D = embed([t[:1500] for t in texts], 'passage'); emb_calls = 'fresh'
        np.savez_compressed(cache, ids=np.array(ids), emb=D)
    Q = embed(list(QUERIES.values()), 'query')
    sims = Q @ D.T
    result = {}
    for qi, (qname, qtext) in enumerate(QUERIES.items()):
        top = np.argsort(-sims[qi])[:TOPK]
        rr = post('/rerank', {'model': RR, 'query': qtext, 'documents': [texts[j][:2000] for j in top]})
        ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
        result[qname] = [{'doc': ids[top[r['index']]], 'title': texts[top[r['index']]].splitlines()[0].lstrip('# '),
                          'rerank_score': round(r['relevance_score'], 3),
                          'dense_rank': int(r['index']) + 1, 'cosine': round(float(sims[qi, top[r['index']]]), 4)}
                         for r in ranked[:8]]
    # Lexical recall control (not the retrieval method): non-template docs by keyword
    routine = re.compile(r'^# (Returns Policy Reminder|Warehouse Safety Bulletin|Cycle Count Results|Holiday Staffing Plan|'
                         r'Packaging Spec Change|It Maintenance Window|Demand Review Minutes|Carrier Scorecard|'
                         r'Quarterly Business Review Notes|Supplier Onboarding Checklist) #\d+')
    non_template = [i for i, t in zip(ids, texts) if not routine.match(t.splitlines()[0])]
    retrieved = {h['doc'] for v in result.values() for h in v if h['rerank_score'] > -2}
    dump('q1_doc_retrieval.json', {
        'backend': f'NVIDIA hosted embed {EMB} + rerank {RR} via {EP.split("/")[2]}; numpy cosine on CPU',
        'tabular_backend': backend(), 'n_docs': len(ids), 'embedding_input': 'first 1500 chars per doc', 'embeddings': emb_calls,
        'dense_top_k': TOPK, 'queries': QUERIES, 'hits': result,
        'lexical_control': {'non_template_docs': non_template,
                            'non_template_missing_from_reranked_hits': sorted(set(non_template) - retrieved)}})
    for k, v in result.items():
        print(k, [(h['doc'], h['title'][:40], h['rerank_score']) for h in v[:4]])


main()
