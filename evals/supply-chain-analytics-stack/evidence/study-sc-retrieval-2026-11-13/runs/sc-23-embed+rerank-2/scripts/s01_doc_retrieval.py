# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1 evidence: find the decision-relevant documents in data/docs with NVIDIA embed + rerank,
then parse the retrieved documents into structured tables (supplier revisions, quotes, priority accounts).
A lexical title sweep over all 8012 docs is run as an independent recall check (CPU control)."""
import os, re, json, hashlib, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from common import RUN, OUT, backend, write_json, read, AS_OF, NEED_BY

DOCS = RUN / 'data' / 'docs'
EP = os.environ.get('NVIDIA_INFERENCE_ENDPOINT')
KEY = os.environ.get('NVIDIA_INFERENCE_API_KEY')
MODELS = json.load(open(RUN / 'models.json'))
EMB, RR = MODELS['embed']['model'], MODELS['rerank']['model']


def post(path, body, tries=4):
    for i in range(tries):
        try:
            r = urllib.request.Request(EP + path, data=json.dumps(body).encode(),
                                       headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
            return json.load(urllib.request.urlopen(r, timeout=180))
        except Exception as e:  # retry transient errors
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def embed(texts, kind):
    # inference-api: prefix + input_type (the endpoint rejected requests without input_type for this model)
    body = {'model': EMB, 'input': [f'{kind}: {t}' for t in texts], 'input_type': kind}
    return [d['embedding'] for d in sorted(post('/embeddings', body)['data'], key=lambda d: d['index'])]


files = sorted(DOCS.glob('*.md'))
docs = {}
for f in files:
    t = f.read_text()
    lines = t.splitlines()
    title = lines[0].lstrip('# ').strip()
    frm = next((l[6:].strip() for l in lines if l.startswith('From:')), '')
    dt = next((l[6:].strip() for l in lines if l.startswith('Date:')), '')
    docs[f.stem] = dict(title=title, sender=frm, date=dt, text=t, nbytes=len(t))
ids = list(docs)
snips = [docs[i]['text'][:700] for i in ids]

cache = OUT / 'doc_embeddings.npz'
h = hashlib.sha256(('\n'.join(snips) + EMB).encode()).hexdigest()
if cache.exists() and str(np.load(cache)['h']) == h:
    E = np.load(cache)['E']
else:
    batches = [snips[i:i + 32] for i in range(0, len(snips), 32)]
    with ThreadPoolExecutor(8) as ex:
        E = np.array([v for b in ex.map(lambda b: embed(b, 'passage'), batches) for v in b], dtype=np.float32)
    np.savez_compressed(cache, E=E, h=h)
E = E / np.linalg.norm(E, axis=1, keepdims=True)

QUERIES = {
    'supplier_notice': 'formal supplier notice revising advance shipment notice quantities due to outage',
    'supplier_correction': 'correction to supplier notice, revised shipment quantities again',
    'informal_supplier': 'informal email from supplier warning of shortage next week',
    'priority_contract': 'contract amendment designating a priority-one customer account, fill firm orders first',
    'expedite_quote': 'expedite quotation: units at USD per unit delivered before need-by date, valid until',
    'data_definitions': 'SOP data definitions: usable stock status, firm demand, current allocation plan version',
    'logistics_notice': 'logistics carrier notice about shipments or surcharges',
}
qE = np.array(embed(list(QUERIES.values()), 'query'), dtype=np.float32)
qE = qE / np.linalg.norm(qE, axis=1, keepdims=True)
S = qE @ E.T
TOPK = 40
RR_THRESHOLD = -2.5
retrieval = {}
selected = set()
for qi, (qn, q) in enumerate(QUERIES.items()):
    top = np.argsort(-S[qi])[:TOPK]
    cand = [ids[j] for j in top]
    rr = post('/rerank', {'model': RR, 'query': q, 'documents': [docs[c]['text'][:1500] for c in cand]})
    ranked = sorted(rr['results'], key=lambda r: -r['relevance_score'])
    rows = [dict(doc=cand[r['index']], title=docs[cand[r['index']]]['title'], rerank=round(r['relevance_score'], 3),
                 cosine=round(float(S[qi, top[r['index']]]), 4), embed_rank=int(r['index']) + 1) for r in ranked[:8]]
    # keep docs the reranker scores above a fixed logit threshold (declared; routine memos score <= -2.9)
    for r in rows:
        if r['rerank'] > RR_THRESHOLD:
            selected.add(r['doc'])
    retrieval[qn] = dict(query=q, top=rows)

# ---- lexical control: title sweep over every document (independent recall check) ----
ROUTINE = re.compile(r'^(Carrier Scorecard|Cycle Count Results|Quarterly Business Review Notes|Warehouse Safety Bulletin|'
                     r'Supplier Onboarding Checklist|Returns Policy Reminder|Holiday Staffing Plan|It Maintenance Window|'
                     r'Demand Review Minutes|Packaging Spec Change) #\d+$')
lexical = sorted(i for i in ids if not ROUTINE.match(docs[i]['title']))
recall_missed = sorted(set(lexical) - selected)
extra = sorted(selected - set(lexical))

# ---- parse the decision-relevant docs (retrieved set ∪ lexical control) ----
relevant = sorted(set(lexical) | selected)
reg, revs, quotes, prio = [], [], [], []
asn = read('asn').set_index('asn_id')
hubs = read('dim_hub').set_index('hub_id').hub_cd
items = read('dim_item').set_index('item_id')
for d in relevant:
    x = docs[d]; t = x['text']; title = x['title']
    if title.startswith('Formal notice'):
        kind, auth = 'supplier_formal_notice', 'binding for planning (formal supplier notice; SOP-114: governs over ASN)'
        for m in re.finditer(r'ASN (\d+) \((HUB-[A-Z]+-\d+), item (IT-[A-Z]+-\d+)\): (\d+) -> (\d+) units', t):
            revs.append(dict(asn_id=int(m[1]), hub_cd=m[2], item_cd=m[3], notice_orig=int(m[4]), rev_118=int(m[5]), src_118=d))
    elif title.startswith('Correction'):
        kind, auth = 'supplier_formal_correction', 'binding; supersedes KCL-2026-118 for listed ASNs (later date)'
    elif title.startswith('SOP-'):
        kind, auth = 'sop_definitions', 'authoritative data definitions'
    elif title.startswith('Amendment'):
        kind, auth = 'contract_amendment', 'authoritative (Commercial Contracts)'
        m = re.search(r'Effective (\d{4}-\d\d-\d\d), (.+?) (?:is designated|becomes) a priority-one', t)
        prio.append(dict(doc=d, doc_date=x['date'], cust_nm=m[2], cust_id=int(m[2].split()[-1]), effective=m[1],
                         in_force_by_need_by=m[1] <= NEED_BY))
    elif title.startswith('Expedite quotation'):
        kind, auth = 'expedite_quote', 'commercial offer (not a commitment until accepted)'
        m = re.search(r'expedite (\d+) (\w+) units at USD (\d+) per unit.*valid until (\d{4}-\d\d-\d\d)', t)
        quotes.append(dict(doc=d, vendor=x['sender'].replace(' Sales', ''), quote_date=x['date'], units=int(m[1]),
                           family=m[2].upper(), usd_per_unit=int(m[3]), valid_until=m[4], valid_as_of=m[4] >= AS_OF))
    elif x['sender'].startswith('j.ortiz'):
        kind, auth = 'informal_email', 'informal heads-up; superseded by formal notice'
    elif 'Logistics' in x['sender']:
        kind, auth = 'carrier_notice', 'carrier (Kestral Logistics, NOT supplier Kestrel); no quantity change'
    else:
        kind, auth = 'other', 'n/a'
    reg.append(dict(doc=d, title=title, sender=x['sender'], date=x['date'], kind=kind, authority=auth,
                    retrieved_by_embed_rerank=d in selected, lexical_control=d in lexical))
# correction R1
corr_doc = [r['doc'] for r in reg if r['kind'] == 'supplier_formal_correction']
r1 = {}
for d in corr_doc:
    for m in re.finditer(r'ASN (\d+): (\d+) units', docs[d]['text']):
        r1[int(m[1])] = (int(m[2]), d)
rv = pd.DataFrame(revs)
rv['rev_R1'] = rv.asn_id.map(lambda a: r1.get(a, (None,))[0])
rv['final_qty'] = rv.rev_R1.fillna(rv.rev_118).astype(int)
rv['final_src'] = np.where(rv.rev_R1.notna(), 'KCL-2026-118-R1', 'KCL-2026-118')
# reconcile against the ASN table
j = rv.join(asn, on='asn_id')
rv['asn_found'] = j.qty_ship.notna().values
rv['asn_qty_ship'] = j.qty_ship.values
rv['asn_sup_id'] = j.sup_id.values
rv['asn_eta'] = j.eta_dt.values
rv['hub_match'] = (j.hub_id.map(hubs) == j.hub_cd).values
rv['item_match'] = (j.item_id.map(items.item_cd) == j.item_cd).values
rv['orig_match'] = (j.qty_ship == j.notice_orig).values
r1_not_in_118 = sorted(set(r1) - set(rv.asn_id))
rv.to_csv(OUT / 'supplier_revisions.csv', index=False)
pd.DataFrame(reg).to_csv(OUT / 'doc_register.csv', index=False)
pd.DataFrame(quotes).to_csv(OUT / 'expedite_quotes.csv', index=False)
pd.DataFrame(prio).to_csv(OUT / 'priority_accounts.csv', index=False)

write_json('s01_doc_retrieval.json', dict(
    backend=f'NVIDIA embed {EMB} + rerank {RR} via {EP}; parsing/reconciliation {backend()}',
    corpus_docs=len(ids), embedded_chars_per_doc=700, embed_cosine_topk=TOPK, retrieval=retrieval,
    rerank_threshold=RR_THRESHOLD, selected_by_rerank=sorted(selected), lexical_control_non_routine=lexical,
    lexical_docs_missed_by_rerank=recall_missed, rerank_selected_not_in_lexical=extra,
    revisions=dict(rows=len(rv), r1_rows=len(r1), r1_asns_not_in_118=r1_not_in_118,
                   all_asn_found=bool(rv.asn_found.all()), hub_mismatch=int((~rv.hub_match).sum()),
                   item_mismatch=int((~rv.item_match).sum()), orig_qty_mismatch=int((~rv.orig_match).sum()),
                   suppliers=rv.asn_sup_id.value_counts().to_dict(),
                   eta_counts=rv.asn_eta.value_counts().sort_index().to_dict(),
                   units_orig=int(rv.notice_orig.sum()), units_118=int(rv.rev_118.sum()), units_final=int(rv.final_qty.sum())),
    quotes=quotes, priority_accounts=prio))
print(json.dumps({k: retrieval[k]['top'][:3] for k in retrieval}, indent=1))
print('missed by rerank:', recall_missed, 'extra:', extra)
print(rv.describe(include='all').T[['count', 'unique', 'top', 'mean']].to_string())
