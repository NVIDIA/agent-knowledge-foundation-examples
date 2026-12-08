# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embed + rerank retrieval over data/docs (NVIDIA hosted models), then parse the retrieved governing documents."""
import json, os, re, time, urllib.request
import numpy as np
from common import DATA, OUT, dump

EP = os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/')
KEY = os.environ['NVIDIA_INFERENCE_API_KEY']
M = json.load(open(DATA.parent / 'models.json'))
EMB, RR = M['embed']['model'], M['rerank']['model']


def post(path, body, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                         headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(req, timeout=180))
        except Exception as e:  # retry transient errors
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def embed(texts, kind):
    # inference-api requires input_type for this model (contrary to models.json note); prefix as well
    out = []
    for i in range(0, len(texts), 128):
        r = post('/embeddings', {'model': EMB, 'input': [f'{kind}: ' + t for t in texts[i:i + 128]], 'input_type': kind})
        out += [d['embedding'] for d in sorted(r['data'], key=lambda d: d['index'])]
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


files = sorted((DATA / 'docs').glob('*.md'))
texts = {f.stem: f.read_text() for f in files}
ids = list(texts)
snips = [texts[i][:1500] for i in ids]
cache = OUT / 'doc_embeddings.npy'
if cache.exists() and json.load(open(OUT / 'doc_embeddings_ids.json')) == ids:
    D = np.load(cache)
else:
    D = embed(snips, 'passage')
    np.save(cache, D)
    json.dump(ids, open(OUT / 'doc_embeddings_ids.json', 'w'))

QUERIES = {
    'supplier_notice': 'formal supplier notice revising advance shipment notice quantities shortage',
    'supplier_correction': 'correction or revision to a supplier shipment notice',
    'informal_supplier': 'email from supplier about being short on next week volumes',
    'data_definitions': 'SOP definitions usable stock inventory status firm demand order status allocation plan version',
    'priority_contracts': 'contract amendment priority-one customer account fill firm orders first',
    'expedite_quotes': 'expedite quotation price per unit delivered before need-by date validity',
    'carrier_notices': 'carrier logistics notice shipment quantities surcharge',
}
res = {}
for name, qtext in QUERIES.items():
    qv = embed([qtext], 'query')[0]
    sims = D @ qv
    top = np.argsort(-sims)[:40]
    docs = [snips[i] for i in top]
    rr = post('/rerank', {'model': RR, 'query': qtext, 'documents': docs})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
    res[name] = [{'doc': ids[top[r['index']]], 'title': snips[top[r['index']]].split('\n')[0].lstrip('# '),
                  'cosine': float(sims[top[r['index']]]), 'rerank': r['relevance_score']} for r in ranked[:12]]

# Keep reranked hits within 1.0 logit of each query's best hit (and above -3.0), excluding boilerplate
selected = sorted({h['doc'] for v in res.values() for h in v
                   if h['rerank'] >= v[0]['rerank'] - 1.0 and h['rerank'] > -3.0
                   and 'No action required' not in texts[h['doc']]})

# ---- deterministic parsing of the retrieved governing documents ----
facts = {'revisions': [], 'corrections': [], 'quotes': [], 'priority': [], 'sop': None, 'other': []}
for d in selected:
    t = texts[d]
    title = t.split('\n')[0].lstrip('# ').strip()
    frm = re.search(r'From: (.*)', t).group(1).strip()
    dt = re.search(r'Date: (.*)', t).group(1).strip()
    meta = {'doc': d, 'title': title, 'from': frm, 'date': dt}
    if title.startswith('Formal notice'):
        for m in re.finditer(r'ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+)', t):
            facts['revisions'].append({'asn_id': int(m[1]), 'hub_cd': m[2], 'item_cd': m[3], 'old': int(m[4]), 'new': int(m[5]), **meta})
    elif title.startswith('Correction'):
        for m in re.finditer(r'ASN (\d+): (\d+) units', t):
            facts['corrections'].append({'asn_id': int(m[1]), 'new': int(m[2]), **meta})
    elif title.startswith('Expedite quotation'):
        m = re.search(r'expedite (\d+) (\w+) units at USD (\d+(?:\.\d+)?) per unit.*valid until (\d{4}-\d\d-\d\d)', t, re.S)
        facts['quotes'].append({'units': int(m[1]), 'family': m[2].upper(), 'usd_per_unit': float(m[3]), 'valid_until': m[4], **meta})
    elif title.startswith('Amendment'):
        m = re.search(r'Effective (\d{4}-\d\d-\d\d), (.+?) (?:is designated|becomes) a priority-one account', t)
        facts['priority'].append({'effective': m[1], 'customer': m[2], 'cust_id': int(m[2].split()[-1]), 'text': t.split('\n', 4)[-1].strip(), **meta})
    elif title.startswith('SOP'):
        facts['sop'] = {**meta, 'text': t.split('\n', 4)[-1].strip()}
    else:
        facts['other'].append({**meta, 'text': t.split('\n', 4)[-1].strip()[:400]})

# completeness check: a keyword scan of the full corpus for the same doc types (retrieval-recall control)
kw = [i for i in ids if re.search(r'^# (Formal notice|Correction|Expedite quotation|Amendment|SOP|Re:|Fuel)', texts[i])]
dump('doc_retrieval.json', {'backend': 'NVIDIA hosted embed+rerank (inference-api); numpy cosine on CPU',
                            'embed_model': EMB, 'rerank_model': RR, 'n_docs': len(ids), 'snippet_chars': 1500, 'selection_rule': 'rerank >= query_top - 1.0 and > -3.0; drop routine No-action docs',
                            'queries': QUERIES, 'results': res, 'selected': selected,
                            'keyword_control_hits': kw, 'recall_vs_keyword_control': len(set(kw) & set(selected)) / len(kw)})
dump('doc_facts.json', {'backend': 'python regex parsing of retrieved docs (CPU)', **facts})
print('selected', selected)
print('recall vs keyword control', len(set(kw) & set(selected)), '/', len(kw), sorted(set(kw) - set(selected)))
