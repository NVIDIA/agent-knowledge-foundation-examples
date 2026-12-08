# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 evidence retrieval over data/docs: NVIDIA embed (dense recall) -> NVIDIA rerank (precision).

A keyword/title scan is kept as an independent CPU control so recall of the retriever can be checked.
"""
import json
import os
import re
import time
import urllib.request

import numpy as np

from common import DOCS, OUT, backend, write_json

EP = os.environ.get('NVIDIA_INFERENCE_ENDPOINT', '').rstrip('/')
KEY = os.environ.get('NVIDIA_INFERENCE_API_KEY', '')
MODELS = json.load(open(OUT.parent / 'models.json'))
RERANK_FLOOR = -3.0  # rerank logits; set after inspecting the first run's score distribution
EMBED, RERANK = MODELS['embed']['model'], MODELS['rerank']['model']

QUERIES = {
    'supplier_revision': 'supplier formal notice revising advance shipment notice quantities due to outage or shortage',
    'supplier_correction': 'correction to a supplier notice superseding earlier revised shipment quantities',
    'supplier_informal': 'supplier email warning that next week deliveries will be short',
    'expedite_quote': 'expedite quotation price per unit delivered before need-by date validity',
    'priority_contract': 'contract amendment designating a customer priority account fill firm orders first',
    'data_definitions': 'SOP definitions of usable stock, firm demand, allocation plan status and units of measure',
    'logistics_change': 'carrier or freight change affecting shipment quantities or timing',
}


def post(path, body, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                         headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(req, timeout=180))
        except Exception as e:  # noqa
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def embed(texts, kind):
    # inference-api: prefix + input_type (the endpoint rejects the asymmetric model without input_type)
    out = []
    for i in range(0, len(texts), 64):
        batch = [f'{kind}: {t}' for t in texts[i:i + 64]]
        r = post('/embeddings', {'model': EMBED, 'input': batch, 'input_type': kind})
        out.extend(d['embedding'] for d in sorted(r['data'], key=lambda d: d['index']))
    a = np.asarray(out, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def main():
    files = sorted(DOCS.glob('DOC-*.md'))
    docs = {}
    for f in files:
        t = f.read_text()
        title = t.splitlines()[0].lstrip('# ').strip()
        sender = re.search(r'^From: (.*)$', t, re.M)
        date = re.search(r'^Date: (.*)$', t, re.M)
        docs[f.stem] = dict(title=title, sender=sender.group(1) if sender else None, date=date.group(1) if date else None,
                            chars=len(t), snippet=t[:1500])
    ids = list(docs)
    status = {'embed': None, 'rerank': None}
    cache = OUT / 'doc_embeddings.npy'
    t0 = time.time()
    if not EP or not KEY:
        raise SystemExit('BLOCKER: NVIDIA inference endpoint/key not in environment')
    if cache.exists() and np.load(cache).shape[0] == len(ids):
        D = np.load(cache)
        status['embed'] = 'reused cached passage embeddings from earlier run of this script'
    else:
        D = embed([docs[i]['snippet'] for i in ids], 'passage')
        np.save(cache, D)
        status['embed'] = f'embedded {len(ids)} passages'
    Q = embed(list(QUERIES.values()), 'query')
    sims = Q @ D.T
    results = {}
    for qi, (qk, qtext) in enumerate(QUERIES.items()):
        top = np.argsort(-sims[qi])[:40]
        cands = [ids[j] for j in top]
        rr = post('/rerank', {'model': RERANK, 'query': qtext, 'documents': [docs[c]['snippet'][:1200] for c in cands]})
        ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
        results[qk] = [{'doc': cands[r['index']], 'title': docs[cands[r['index']]]['title'],
                        'rerank_score': round(r['relevance_score'], 3),
                        'dense_rank': int(r['index']) + 1, 'cosine': round(float(sims[qi][top[r['index']]]), 4)}
                       for r in ranked[:8]]
    status['rerank'] = f'reranked top-40 dense candidates for {len(QUERIES)} queries'
    # Selected evidence set: rerank top-5 per query with logit above RERANK_FLOOR (routine templates score <= -3.0)
    selected = {}
    for qk, rows in results.items():
        for r in rows[:5]:
            if r['rerank_score'] > RERANK_FLOOR:
                selected.setdefault(r['doc'], {'title': r['title'], 'queries': []})['queries'].append(qk)
    for d in selected:
        selected[d].update(sender=docs[d]['sender'], date=docs[d]['date'], chars=docs[d]['chars'])
    # Independent control: titles that are not one of the ten recurring routine templates
    routine = re.compile(r'^(Packaging Spec Change|Cycle Count Results|Supplier Onboarding Checklist|It Maintenance Window|'
                         r'Holiday Staffing Plan|Quarterly Business Review Notes|Returns Policy Reminder|Demand Review Minutes|'
                         r'Carrier Scorecard|Warehouse Safety Bulletin) #\d+$')
    control = sorted(i for i in ids if not routine.match(docs[i]['title']))
    write_json('q1_doc_retrieval.json', {
        'backend': f'NVIDIA hosted {EMBED} (embeddings) + {RERANK} (rerank) via {EP.split("//")[-1].split("/")[0]}; '
                   f'vector math and keyword control on numpy/{backend()}',
        'corpus_docs': len(ids), 'embedded_text': 'first 1500 chars per doc; rerank sees first 1200 chars',
        'status': status, 'seconds_wall': round(time.time() - t0, 1),
        'queries': QUERIES, 'ranked': results, 'selected_evidence': selected,
        'control_non_routine_titles': {i: docs[i]['title'] for i in control},
        'control_recall_of_retriever': sorted(set(control) - set(selected)),
        'retriever_extra_vs_control': sorted(set(selected) - set(control)),
    })
    print(json.dumps({k: v['title'] for k, v in selected.items()}, indent=1))
    print('missed vs control:', sorted(set(control) - set(selected)))


if __name__ == '__main__':
    main()
