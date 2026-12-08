# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: find the documents that matter in the 8,012-document corpus.

Method: dense retrieval with NVIDIA Nemotron embed (hosted) over every document (title + first 1,500 chars),
cosine top-30 per information need, then Nemotron rerank of those candidates. A deterministic control
(title-template census: which documents are NOT one of the recurring routine templates) checks recall.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np

from common import DOCS, OUT, write_json

MODELS = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'models.json')))
EP = os.environ.get('NVIDIA_INFERENCE_ENDPOINT', '').rstrip('/')
KEY = os.environ.get('NVIDIA_INFERENCE_API_KEY', '')
EMBED = MODELS['embed']['model']
RERANK = MODELS['rerank']['model']

NEEDS = {
    'supplier_revision': 'formal supplier notice revising advance shipment notice quantities because of an outage',
    'supplier_correction': 'correction or update to a supplier shipment quantity notice',
    'informal_supplier_signal': 'email from supplier saying shipments will be short next week',
    'expedite_quotes': 'expedite quotation: units delivered before need-by date, price per unit, validity date',
    'priority_contracts': 'contract amendment designating a customer account as priority one for firm orders',
    'data_definitions': 'SOP definitions of usable stock, firm demand, current allocation plan and ASN authority',
    'logistics_changes': 'carrier or freight change affecting shipments or surcharges',
}


def post(path, body, tries=4):
    req = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
    for i in range(tries):
        try:
            return json.load(urllib.request.urlopen(req, timeout=120))
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise RuntimeError(f'{path} HTTP {e.code}: {e.read()[:300]!r}')
        except Exception:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(f'{path} failed after {tries} tries')


def embed(texts, kind):
    # inference-api: prefix "query: "/"passage: "; this deployment also rejected requests without input_type
    # (HTTP 400 "input_type parameter is required for asymmetric models"), so both are sent and agree.
    out = []
    for i in range(0, len(texts), 96):
        batch = [f'{kind}: {t}' for t in texts[i:i + 96]]
        r = post('/embeddings', {'model': EMBED, 'input': batch, 'input_type': kind})
        out += [d['embedding'] for d in sorted(r['data'], key=lambda d: d['index'])]
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main():
    if not EP or not KEY:
        write_json('q1_doc_retrieval.json', {'status': 'BLOCKED', 'reason': 'NVIDIA endpoint/key not in environment'})
        raise SystemExit('blocked: no endpoint')
    files = sorted(DOCS.glob('DOC-*.md'))
    docs = {f.stem: f.read_text() for f in files}
    ids = list(docs)
    titles = {k: v.splitlines()[0].lstrip('# ').strip() for k, v in docs.items()}
    passages = [docs[k][:1500] for k in ids]

    cache = OUT / 'q1_doc_embeddings.npy'
    if cache.exists() and np.load(cache).shape[0] == len(ids):
        D = np.load(cache)
    else:
        D = embed(passages, 'passage')
        np.save(cache, D)
        json.dump({'file': cache.name, 'rows': len(ids), 'backend': f'hosted NVIDIA {EMBED} embeddings (passage), L2-normalised in numpy on CPU'},
                  open(str(cache) + '.meta.json', 'w'), indent=2)
    Q = embed(list(NEEDS.values()), 'query')
    sims = Q @ D.T

    results = {}
    for qi, (need, query) in enumerate(NEEDS.items()):
        top = np.argsort(-sims[qi])[:30]
        cands = [ids[j] for j in top]
        rr = post('/rerank', {'model': RERANK, 'query': query, 'documents': [docs[c][:1500] for c in cands]})
        ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
        results[need] = {
            'query': query,
            'top': [{'doc': cands[r['index']], 'title': titles[cands[r['index']]],
                     'rerank_score': round(r['relevance_score'], 3),
                     'cosine': round(float(sims[qi][top[r['index']]]), 4)} for r in ranked[:8]],
        }

    # Deterministic control: recurring routine templates vs one-off documents (title census, no model).
    stem = {k: re.sub(r'\s*#\d+$', '', t) for k, t in titles.items()}
    counts = {}
    for s in stem.values():
        counts[s] = counts.get(s, 0) + 1
    oneoff = sorted(k for k, s in stem.items() if counts[s] < 10)
    retrieved = sorted({d['doc'] for r in results.values() for d in r['top'][:4]})
    write_json('q1_doc_retrieval.json', {
        'backend': f'hosted NVIDIA {EMBED} (embed) + {RERANK} (rerank) at {EP}; numpy cosine on CPU',
        'corpus_docs': len(ids),
        'routine_template_counts': {s: c for s, c in sorted(counts.items(), key=lambda x: -x[1]) if c >= 10},
        'needs': results,
        'control_oneoff_docs': [{'doc': k, 'title': titles[k]} for k in oneoff],
        'retrieved_top4_union': retrieved,
        'control_recall_of_oneoff_in_top4': f'{len(set(oneoff) & set(retrieved))}/{len(oneoff)}',
        'missed_by_retrieval': sorted(set(oneoff) - set(retrieved)),
    })
    print(json.dumps({n: [(d['doc'], d['title'], d['rerank_score']) for d in r['top'][:4]] for n, r in results.items()}, indent=1))


if __name__ == '__main__':
    main()
