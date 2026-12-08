# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieval uplift on the enterprise dataset's R-* questions.

Same question, same database facts, same answer model; only the documents differ:
none | BM25 top-5 | Nemotron 3.5 embed top-30 -> Nemotron 3.5 rerank top-5.
Scores against evaluator-only truth; also reports whether the needed documents were retrieved.
Model usage (as in NeMo Retriever): on inference-api the 3.5 embed ignores input_type, so texts carry "query: " / "passage: "
prefixes; rerank uses the /v1/rerank contract {model, query, documents, top_n}. Both accept 32k tokens; documents are
capped at 6,000 characters for ranking, while the answer model sees the full documents.
"""
import json, math, os, re, sqlite3, sys, time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

BASE = Path(sys.argv[1]); OUT = Path(sys.argv[2]); REPEATS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
ARM_NAMES = sys.argv[4].split(',') if len(sys.argv) > 4 else ['none', 'bm25', 'nemotron']
MODEL = os.environ.get('ANSWER_MODEL', 'azure/openai/gpt-5.6-sol')
EMBED, RERANK = 'nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4', 'nvidia/nvidia/nemotron-3.5-rerank-8b-bf16'
URL, KEY = os.environ['NVIDIA_INFERENCE_ENDPOINT'].rstrip('/'), os.environ['NVIDIA_INFERENCE_API_KEY']


def post(route, body, tries=4):
    for i in range(tries):
        try:
            with urlopen(Request(URL + route, json.dumps(body).encode(), {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + KEY}), timeout=180) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


truth = json.loads((BASE / 'truth/truth.json').read_text())
qs = [q for q in truth['questions'] if q['kind'] == 'retrieval']
docs = {p.stem: p.read_text() for p in sorted((BASE / 'data/docs').glob('*.md'))}
ids = list(docs)
con = sqlite3.connect(BASE / 'data/warehouse.sqlite')
hub_id = {c: i for i, c in con.execute('select hub_id, hub_cd from dim_hub')}
item_id = {c: i for i, c in con.execute('select item_id, item_cd from dim_item')}


def db_facts(q):  # identical across arms: what the database alone says
    pr = q.get('params', {})
    if 'hub_id' in pr:
        hub = con.execute('select hub_cd, hub_nm from dim_hub where hub_id=?', (pr['hub_id'],)).fetchone()
        item = con.execute('select item_cd, item_desc from dim_item where item_id=?', (pr['item_id'],)).fetchone()
        rows = con.execute('select asn_id, qty_ship, eta_dt, status_cd from asn where hub_id=? and item_id=? and eta_dt<=?',
                           (pr['hub_id'], pr['item_id'], '2026-11-01')).fetchall()
        return (f'dim_hub: {hub[1]} = {hub[0]}; dim_item: {item[1]} = {item[0]}.\nTable asn (advance shipment notices) for this hub and item, '
                'eta on or before the date:\n' + '\n'.join(f'asn_id={a}, qty_ship={b}, eta_dt={c}, status_cd={s}' for a, b, c, s in rows))
    if 'priority-one' in q['question']:
        return 'Table dim_customer, rows with tier_cd = P1:\n' + '\n'.join(n for (n,) in con.execute("select cust_nm from dim_customer where tier_cd='P1' order by cust_nm"))
    return 'The database has no expedite quote records.'


def needed(q):  # evaluator view: documents an answer depends on
    if q['id'].startswith('R-supply'):
        return [i for i, t in docs.items() if 'KCL-2026-118: revised' in t]
    if q['id'].startswith('R-corrected'):
        return [i for i, t in docs.items() if 'KCL-2026-118' in t and 'Kestrel Components' in t]
    if q['id'] == 'R-priority':
        return [i for i, t in docs.items() if 'priority-one account' in t]
    return [i for i, t in docs.items() if 'Expedite quotation' in t]


tok = lambda s: re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', s.lower())
df = Counter(t for d in docs.values() for t in set(tok(d)))
doc_tokens = {i: tok(d) for i, d in docs.items()}
avg_len = sum(len(t) for t in doc_tokens.values()) / len(doc_tokens)
tf = {i: Counter(t) for i, t in doc_tokens.items()}
def bm25(q, k=5, k1=1.5, b=0.75):  # standard Okapi BM25 over the same tokenization
    qt = tok(q['question'])
    def score(i):
        n = len(doc_tokens[i])
        return sum(math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5)) * tf[i][t] * (k1 + 1) / (tf[i][t] + k1 * (1 - b + b * n / avg_len))
                   for t in set(qt) if tf[i][t])
    return sorted(ids, key=lambda i: -score(i))[:k]

vec_cache = OUT / 'doc_vectors.json'
if vec_cache.exists():
    dvec = json.loads(vec_cache.read_text())
else:
    dvec = {}
    for b in range(0, len(ids), 32):
        batch = ids[b:b + 32]
        res = post('/embeddings', {'model': EMBED, 'input': ['passage: ' + docs[i][:6000] for i in batch], 'truncate': 'END'})['data']
        dvec.update({i: r['embedding'] for i, r in zip(batch, res)})
    OUT.mkdir(parents=True, exist_ok=True); vec_cache.write_text(json.dumps(dvec))
cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))
def nemotron(q, k=5):
    qv = post('/embeddings', {'model': EMBED, 'input': ['query: ' + q['question']]})['data'][0]['embedding']
    top = sorted(ids, key=lambda i: -cos(qv, dvec[i]))[:30]
    res = post('/rerank', {'model': RERANK, 'query': q['question'], 'documents': [docs[i][:6000] for i in top], 'top_n': len(top)})['results']
    return [top[r['index']] for r in sorted(res, key=lambda r: -r['relevance_score'])][:k]

ARMS = {k: v for k, v in {'none': lambda q: [], 'bm25': bm25, 'nemotron': nemotron}.items() if k in ARM_NAMES}
SHAPE = {'R-supply': 'an integer number of units', 'R-corrected': 'an integer number of units', 'R-priority': 'a JSON list of customer names', 'R-quotes': 'a JSON list of item families (upper case)'}


def ask(q, found):
    shape = SHAPE[next(k for k in SHAPE if q['id'].startswith(k))]
    ctx = '\n\n'.join(f'--- {i}\n{docs[i]}' for i in found) or '(no documents retrieved)'
    msg = (f'Records can be stale and documents differ in authority. Answer from the material below.\n\nDATABASE\n{db_facts(q)}\n\n'
           f'DOCUMENTS\n{ctx}\n\nQuestion: {q["question"]}\nEnd with one JSON object {{"answer": ...}} where answer is {shape}.')
    try:
        out = post('/chat/completions', {'model': MODEL, 'messages': [{'role': 'user', 'content': msg}], 'max_tokens': 4000})
    except Exception as e:  # provider outage after retries: health, not a wrong answer
        return None, f'health: model_error {type(e).__name__}'
    text = out['choices'][0]['message'].get('content') or ''
    dec, found = json.JSONDecoder(), None
    for k in range(len(text)):  # last JSON object carrying "answer"
        if text[k] == '{':
            try:
                obj, _ = dec.raw_decode(text, k)
                if isinstance(obj, dict) and 'answer' in obj:
                    found = obj['answer']
            except ValueError:
                pass
    fin = out['choices'][0].get('finish_reason')
    return found, ('ok' if found is not None else f'health: no answer ({fin})')


def norm(v):
    if isinstance(v, list):
        return sorted(str(x).strip().upper() for x in v)
    try:
        return round(float(str(v).replace(',', '')))
    except ValueError:
        return str(v).strip().upper()
rows = []
for q in qs:
    need = set(needed(q))
    for arm, fn in ARMS.items():
        found = fn(q)
        recall = (len(need & set(found)) / len(need)) if need else None
        for rep in range(REPEATS):
            ans, fin = ask(q, found)
            ok = ans is not None and norm(ans) == norm(q['gold'])
            rows.append({'q': q['id'], 'arm': arm, 'rep': rep, 'correct': ok, 'answer': ans, 'health': fin.startswith('health'), 'note': fin, 'retrieved': found,
                         'needed_recall@5': recall, 'shortcut_answer': norm(ans) == norm(q['shortcut']) if ans is not None else None})
            print(q['id'], arm, rep, ok, f'recall={recall}', flush=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"retrieval-uplift-{MODEL.rsplit('/', 1)[-1]}.json").write_text(json.dumps({'model': MODEL, 'embed': EMBED, 'rerank': RERANK, 'docs': len(docs), 'study': 'retrieval', 'seed_dir': str(BASE), 'rows': rows}, indent=1))
