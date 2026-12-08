#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieval uplift on the rule questions: the same question and answer model; only the documents differ.

  python3 evals/market-analysis/uplift/retrieval_uplift.py CORPUS_DIR OUT_DIR [--arms none,bm25,nemotron] [--repeats 3]

Arms: none (answer from memory) | BM25 top 5 | Nemotron embed (top 30 by cosine) then Nemotron rerank (top 5).
CORPUS_DIR comes from the example's utilities/build_corpus.py: 725 sections of 17 CFR Parts 229 and 240 plus the Form 8-K Item 1.05 text, in
1,608 chunks. The answer model, embedder and reranker are those in the example's models.json (the embedder can be overridden with
--embed-model), called with NVIDIA_API_KEY.
Each answer must end with {"answer": number}; it is scored against the quoted gold, and a missing answer is wrong. Also
recorded: whether the needed section was among the five passages (recall@5), and transport or provider errors as
'health', apart from accuracy. Document vectors are
cached in OUT_DIR so repeated runs reuse them.
"""
import argparse
import json
import math
import re
import sys
import time
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'examples' / 'market-analysis' / 'utilities'))
from models import MODELS, call  # noqa: E402

QUESTIONS = json.loads((HERE / 'retrieval_questions.json').read_text())['questions']
EMBED = {'model': MODELS['embed']['model'], 'batch': 8}  # set by --embed-model; the hosted 3.5 embedder refused larger batches


def retry(fn, tries=4):
    for i in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code < 500 or i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if i == tries - 1:
                raise
        time.sleep(3 * (i + 1))


class Corpus:
    def __init__(self, root, out):
        self.docs = {p.stem: re.sub(r'\s+', ' ', p.read_text()) for p in sorted((root / 'docs').glob('*.md'))}
        self.ids = list(self.docs)
        for q in QUESTIONS:  # the gold must be in the corpus, in a needed section
            if not any(i.split('#')[0] in q['needed'] and q['evidence'] in self.docs[i] for i in self.ids):
                sys.exit(f"{q['id']}: evidence not found in its needed section")
        tok = lambda s: re.findall(r'[a-z0-9]+', s.lower())
        self.tok = tok
        self.tokens = {i: tok(d) for i, d in self.docs.items()}
        self.tf = {i: Counter(t) for i, t in self.tokens.items()}
        self.df = Counter(t for ts in self.tokens.values() for t in set(ts))
        self.avg = sum(len(t) for t in self.tokens.values()) / len(self.tokens)
        cache = out / f"doc_vectors-{EMBED['model'].rsplit('/', 1)[-1]}.json"
        self.vectors = json.loads(cache.read_text()) if cache.exists() else {}
        missing = [i for i in self.ids if i not in self.vectors]
        out.mkdir(parents=True, exist_ok=True)
        step = EMBED['batch']
        for b in range(0, len(missing), step):
            batch = missing[b:b + step]
            try:
                self.vectors.update(zip(batch, self.embed([self.docs[i][:6000] for i in batch])))
            except urllib.error.HTTPError:  # a batch the service keeps refusing: one passage per request
                self.vectors.update({i: self.embed([self.docs[i][:6000]])[0] for i in batch})
            if b % (step * 25) == 0 or b + step >= len(missing):
                cache.write_text(json.dumps(self.vectors))  # progress survives a failure

    @staticmethod
    def embed(texts):
        res = retry(lambda: call({'model': EMBED['model'], 'input': texts, 'input_type': 'passage',
                                  'encoding_format': 'float', 'truncate': 'END'}, 'embed'))
        return [d['embedding'] for d in sorted(res['response']['data'], key=lambda d: d['index'])]

    def bm25(self, question, k=5, k1=1.5, b=0.75):
        terms, n = set(self.tok(question)), len(self.docs)
        def score(i):
            length = len(self.tokens[i])
            return sum(math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5)) * self.tf[i][t] * (k1 + 1)
                       / (self.tf[i][t] + k1 * (1 - b + b * length / self.avg)) for t in terms if self.tf[i][t])
        return sorted(self.ids, key=lambda i: -score(i))[:k]

    def nemotron(self, question, k=5):
        qv = retry(lambda: call({'model': EMBED['model'], 'input': [question], 'input_type': 'query',
                                 'encoding_format': 'float', 'truncate': 'END'}, 'embed'))['response']['data'][0]['embedding']
        norm = math.sqrt(sum(x * x for x in qv))
        cos = lambda v: sum(x * y for x, y in zip(qv, v)) / (norm * math.sqrt(sum(y * y for y in v)))
        top = sorted(self.ids, key=lambda i: -cos(self.vectors[i]))[:30]
        ranked = retry(lambda: call({'model': MODELS['rerank']['model'], 'query': {'text': question},
                                     'passages': [{'text': self.docs[i][:6000]} for i in top]}, 'rerank'))['response']['rankings']
        return [top[r['index']] for r in sorted(ranked, key=lambda r: -r['logit'])][:k]


def answer(question, passages, docs):
    context = '\n\n'.join(f'--- {i}\n{docs[i]}' for i in passages) or '(no documents)'
    body = {'model': MODELS['chat']['model'], 'max_tokens': 6000, 'messages': [{'role': 'user', 'content':
            f'Answer from the rule text below when it is given.\n\nDOCUMENTS\n{context}\n\nQuestion: {question}\n'
            'End with one JSON object {"answer": <number>} giving the number only (no units, symbols or commas).'}]}
    try:
        res = retry(lambda: call(body, 'chat'))
    except Exception as e:
        return None, f'health: {type(e).__name__}'
    text = res['response']['choices'][0]['message'].get('content') or ''
    found, decoder = None, json.JSONDecoder()
    for k in range(len(text)):
        if text[k] == '{':
            try:
                obj, _ = decoder.raw_decode(text, k)
                if isinstance(obj, dict) and 'answer' in obj:
                    found = obj['answer']
            except ValueError:
                pass
    try:
        return float(str(found).replace(',', '').replace('$', '').replace('%', '')), 'ok'
    except (TypeError, ValueError):
        return None, f"no answer ({res['response']['choices'][0].get('finish_reason')})"  # the model's failure: scored wrong


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('corpus', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--arms', default='none,bm25,nemotron')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--embed-model', help="override the example's embedder (models.json), e.g. one that accepts larger batches")
    ap.add_argument('--embed-batch', type=int, default=8)
    a = ap.parse_args()
    if a.embed_model:
        EMBED['model'] = a.embed_model
    EMBED['batch'] = a.embed_batch
    corpus = Corpus(a.corpus, a.out)
    find = {'none': lambda q: [], 'bm25': corpus.bm25, 'nemotron': corpus.nemotron}
    arms = a.arms.split(',')
    retrieved = {(q['id'], arm): find[arm](q['question']) for q in QUESTIONS for arm in arms}

    def one(job):
        q, arm, rep = job
        passages = retrieved[(q['id'], arm)]
        value, note = answer(q['question'], passages, corpus.docs)
        recall = any(p.split('#')[0] in q['needed'] for p in passages) if arm != 'none' else None
        row = {'q': q['id'], 'arm': arm, 'rep': rep, 'gold': q['gold'], 'value': value,
               'correct': value is not None and abs(value - q['gold']) < 1e-9, 'health': note.startswith('health'),
               'note': note, 'retrieved': passages, 'needed_recall@5': recall}
        print(q['id'], arm, rep, row['correct'], value, f'recall={recall}', flush=True)
        return row

    jobs = [(q, arm, rep) for arm in arms for q in QUESTIONS for rep in range(a.repeats)]
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, jobs))
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"retrieval-uplift-{'-'.join(arms)}.json"
    out.write_text(json.dumps({'study': 'retrieval', 'model': MODELS['chat']['model'], 'embed': EMBED['model'],
                               'rerank': MODELS['rerank']['model'], 'documents': len(corpus.docs), 'questions': len(QUESTIONS),
                               'repeats': a.repeats, 'rows': rows}, indent=1) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
