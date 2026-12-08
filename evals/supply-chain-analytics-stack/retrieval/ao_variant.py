# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-run: one Auto-Ontology catalog variant on WideWorldImporters, then native data-retriever schema linking.

Usage: ao_variant.py VARIANT {ingest|eval} OUT.json
  VARIANT: old (llama-nemotron-embed-vl-1b-v2), new (nemotron-3.5-embed, as Auto-Ontology sends it),
           new-prefixed (same model; runtime patch adds "query: "/"passage: " from input_type).
Env (.env of the latest-pin worktree) is loaded by the caller; this script only overrides embed/DB settings.
"""
import json
import os
import re
import sys
from pathlib import Path

variant, step, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
RERANK_MODEL = sys.argv[4] if len(sys.argv) > 4 else None  # eval only: rerank the top-40 retriever hits
MODEL = {'old': 'nvidia/nvidia/llama-nemotron-embed-vl-1b-v2', 'new': 'nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4',
         'new-prefixed': 'nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4'}[variant]
os.environ.update({'EMBED_MODEL': MODEL, 'POSTGRES_DATABASE': f"auto_ontology_wwi_{variant.replace('-', '_')}",
                   'CONNECTION_STRINGS': f"postgresql://postgres:{os.environ['POSTGRES_PASSWORD']}@127.0.0.1:55432/wideworldimporters"})

import auto_ontology.utils.embedding as emb  # noqa: E402  (patch before anything imports embed_texts by name)
if variant == 'new-prefixed':
    _orig = emb.embed_texts
    def embed_texts(texts, params, input_type, **kw):
        prefix = {'query': 'query: ', 'passage': 'passage: '}.get(input_type, '')
        return _orig([prefix + t if isinstance(t, str) and t.strip() else t for t in texts], params, input_type, **kw)
    emb.embed_texts = embed_texts

if step == 'ingest':
    import runpy
    sys.argv = ['ingest']
    runpy.run_module('ontology_sql_eval.ingestion.ingest', run_name='__main__')
    sys.exit(0)

from auto_ontology.utils import get_data_objects_retriever  # noqa: E402
WWI = Path(os.environ['OSE']) / 'datasets/wideworldimporters'
names = {n.lower() for n in re.findall(r'CREATE TABLE (\w+\.\w+) \(', (WWI / 'ddl/03_tables.sql').read_text())}
retriever = get_data_objects_retriever()
rows, sample = [], None


def table_of(hit):
    md = hit['metadata']
    for key in ('table_full_name', 'full_name', 'table_name', 'qualified_name', 'name'):
        v = str(md.get(key) or '').lower()
        if v in names:
            return v
        if md.get('schema_name') and f"{md['schema_name']}.{v}".lower() in names:
            return f"{md['schema_name']}.{v}".lower()
    m = re.search(r'\b([a-z_]+\.[a-z_]+)\b', (hit['text'] + ' ' + json.dumps(md)).lower())
    return m.group(1) if m and m.group(1) in names else None


for q in json.loads((WWI / 'evaluation.json').read_text()):
    gold = sorted(set(re.findall(r'(?:from|join)\s+([a-z_]+\.[a-z_]+)', q['SQL'].lower())) & names)
    if not gold:
        continue
    hits = retriever.query(q['question'], top_k=200)
    if RERANK_MODEL:
        from urllib.request import Request, urlopen
        top = hits[:40]
        body = {'model': RERANK_MODEL, 'query': q['question'], 'documents': [h['text'] for h in top]}
        req = Request(os.environ['DEFAULT_MODELS_ENDPOINT'].rstrip('/') + '/rerank', json.dumps(body).encode(),
                      {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['DEFAULT_MODELS_API_KEY']})
        with urlopen(req, timeout=120) as r:
            order = [x['index'] for x in sorted(json.load(r)['results'], key=lambda x: -x['relevance_score'])]
        hits = [top[i] for i in order] + hits[40:]
    sample = sample or hits[:2]
    ranked = []
    for h in hits:
        t = table_of(h)
        if t and t not in ranked:
            ranked.append(t)
    first = next((i for i, t in enumerate(ranked) if t in gold), None)
    rows.append({'id': q['question_id'], 'gold': gold, 'top10': ranked[:10],
                 'recall@5': len(set(ranked[:5]) & set(gold)) / len(gold), 'recall@10': len(set(ranked[:10]) & set(gold)) / len(gold),
                 'all@10': float(set(gold) <= set(ranked[:10])), 'mrr': 0.0 if first is None else 1 / (first + 1)})
summary = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in ('recall@5', 'recall@10', 'all@10', 'mrr')}
out.write_text(json.dumps({'variant': variant, 'rerank_model': RERANK_MODEL, 'embed_model': MODEL, 'questions': len(rows), 'summary': summary,
                           'unmapped_hit_sample': None if all(r['top10'] for r in rows) else sample, 'rows': rows}, indent=1) + '\n')
print(variant, summary)
