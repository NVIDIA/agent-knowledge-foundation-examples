# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieve decision-relevant documents from data/docs with NVIDIA embed + rerank.

Pipeline: chunk every document (title+header kept with each chunk), embed passages with the
Nemotron embed model, embed one query per evidence need, take cosine top-K chunks, rerank the
distinct candidate documents with the Nemotron reranker, and write ranked results to
outputs/doc_retrieval.json. Embeddings are cached in outputs/ (keyed by chunk text hash).
Credentials are read from the environment and never written.
"""
import hashlib, json, os, sys, time, urllib.request, urllib.error
from pathlib import Path
import numpy as np

RUN = Path(__file__).resolve().parents[1]
DOCS = RUN / 'data' / 'docs'
OUT = RUN / 'outputs'
OUT.mkdir(exist_ok=True)
EP = os.environ.get('NVIDIA_INFERENCE_ENDPOINT', '').rstrip('/')
KEY = os.environ.get('NVIDIA_INFERENCE_API_KEY', '')
MODELS = json.loads((RUN / 'models.json').read_text())
EMBED, RERANK = MODELS['embed']['model'], MODELS['rerank']['model']
if not EP or not KEY:
    json.dump({'status': 'BLOCKED', 'reason': 'NVIDIA endpoint/key not in environment'}, open(OUT / 'doc_retrieval.json', 'w'))
    sys.exit('blocker: no inference endpoint')


def post(path, body, tries=4):
    for a in range(tries):
        req = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
        try:
            return json.load(urllib.request.urlopen(req, timeout=180))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            msg = e.read()[:300] if hasattr(e, 'read') else str(e)
            print('retry', a, path, msg, file=sys.stderr)
            time.sleep(2 * (a + 1))
    raise RuntimeError('request failed: ' + path)


def embed(texts, kind):
    # inference-api rejected requests without input_type for this model (HTTP 400, observed 2026 run),
    # so we send both the documented "query: "/"passage: " prefix and input_type.
    out = []
    for i in range(0, len(texts), 64):
        batch = [f'{kind}: ' + t for t in texts[i:i + 64]]
        d = post('/embeddings', {'model': EMBED, 'input': batch, 'input_type': kind, 'encoding_format': 'float'})
        out += [r['embedding'] for r in sorted(d['data'], key=lambda r: r['index'])]
    E = np.asarray(out, dtype=np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


# ---- chunk documents
CH = 1200
chunks, owner = [], []
meta = {}
for p in sorted(DOCS.glob('*.md')):
    txt = p.read_text()
    lines = txt.splitlines()
    head = '\n'.join(lines[:4])
    title = lines[0].lstrip('# ').strip()
    meta[p.stem] = {'title': title, 'chars': len(txt), 'header': head}
    body = txt[len(head):]
    if len(txt) <= CH:
        chunks.append(txt); owner.append(p.stem)
    else:
        for j in range(0, len(body), CH):
            chunks.append(head + '\n' + body[j:j + CH]); owner.append(p.stem)
print(f'{len(meta)} docs -> {len(chunks)} chunks', file=sys.stderr)

cache_f = OUT / 'doc_embed_cache.npz'
hashes = [hashlib.sha1(c.encode()).hexdigest() for c in chunks]
cache = {}
if cache_f.exists():
    z = np.load(cache_f, allow_pickle=False)
    cache = dict(zip(z['h'].tolist(), z['E']))
todo = [i for i, h in enumerate(hashes) if h not in cache]
if todo:
    E_new = embed([chunks[i] for i in todo], 'passage')
    for i, e in zip(todo, E_new):
        cache[hashes[i]] = e
    np.savez(cache_f, h=np.array(list(cache.keys())), E=np.stack(list(cache.values())))
E = np.stack([cache[h] for h in hashes])

QUERIES = {
    'supplier_notice': 'formal supplier notice revising or cutting shipment quantities on advance shipment notices',
    'supplier_correction': 'correction or revision to a supplier shipment notice, partial recovery, updated quantities',
    'informal_supplier': 'informal email from supplier about next week volumes or shipment estimates',
    'data_definitions': 'SOP data definitions: usable stock inventory status, firm demand, which allocation plan is current, case conversion',
    'contract_priority': 'customer contract amendment giving priority allocation or service level during shortage',
    'expedite_quote': 'expedite quotation for air freight units, price per unit, validity date, capacity',
    'carrier_rates': 'carrier fuel surcharge or freight rate update affecting expedite cost',
    'allocation_policy': 'allocation rules policy for sharing constrained supply across sites during a shortage',
}
Q = embed(list(QUERIES.values()), 'query')
results = {}
TOPK, RR = 60, 25
for (name, q), qv in zip(QUERIES.items(), Q):
    s = E @ qv
    best = {}
    for i in np.argsort(-s):
        d = owner[i]
        if d not in best:
            best[d] = (float(s[i]), chunks[i])
        if len(best) >= TOPK:
            break
    cands = list(best.items())
    rr = post('/rerank', {'model': RERANK, 'query': q, 'documents': [c[1][:4000] for _, c in cands]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])[:RR]
    results[name] = {'query': q, 'top': [{'doc': cands[r['index']][0], 'title': meta[cands[r['index']][0]]['title'],
                                          'rerank': round(r['relevance_score'], 4), 'cosine': round(cands[r['index']][1][0], 4)}
                                         for r in ranked]}

# union of docs whose rerank score clears a margin, for reading in full
# Relative rule: routine bulletins form a dense noise floor; keep docs scoring >= 0.5 above the
# median rerank score of that query's kept list (absolute logits are not calibrated across queries).
sel = {}
for name, r in results.items():
    floor = float(np.median([t['rerank'] for t in r['top']]))
    r['noise_floor_median'] = floor
    for t in r['top']:
        if t['rerank'] >= floor + 0.5:
            sel.setdefault(t['doc'], {'title': t['title'], 'queries': []})['queries'].append(name)
res = {'backend': 'NVIDIA hosted embed+rerank (inference-api) with numpy cosine on CPU',
       'embed_model': EMBED, 'rerank_model': RERANK, 'n_docs': len(meta), 'n_chunks': len(chunks),
       'chunk_chars': CH, 'cosine_topk_docs': TOPK, 'rerank_keep': RR, 'selection_rule': 'rerank score >= median(top-25 rerank) + 0.5 per query',
       'selected_docs': dict(sorted(sel.items())), 'per_query': results}
json.dump(res, open(OUT / 'doc_retrieval.json', 'w'), indent=1)
for d, v in sorted(sel.items()):
    print(d, v['title'], v['queries'])
