#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the ontology study's qualified questions from the example's CSVs: gold, the shortcut answer, and why they differ.

  python3 evals/market-analysis/uplift/ontology_questions.py [OUT.json]   -> uplift/ontology_questions.json (evaluator-only)

Each question needs a definition the schema and values do not state: a return over "the N sessions ending D" starts from
the close one session before the window (not the window's first close), daily volatility is the sample standard deviation,
and asset_relationships lists every declared peer pair twice, once per direction. The shortcut is what a reasonable reading
without that definition gives. A question is kept only if gold and shortcut differ under its scoring tolerance. A question
about one issuer's peer count was dropped after review: the natural query (`WHERE source_asset_id = ...`) already gives gold.
"""
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / 'examples' / 'market-analysis' / 'data'
END = '2026-08-31'


def rows(name):
    with open(DATA / name, newline='') as f:
        return list(csv.DictReader(f))


assets = {a['asset_id']: a for a in rows('assets.csv')}
series = {}
for p in rows('daily_prices.csv'):
    series.setdefault(p['asset_id'], []).append((p['trading_date'], float(p['adjusted_close']), float(p['total_return_1d'])))
for s in series.values():
    s.sort()
pairs = {tuple(sorted((r['source_asset_id'], r['target_asset_id']))) for r in rows('asset_relationships.csv')}
links = rows('asset_relationships.csv')
top12 = sorted(assets, key=lambda t: int(assets[t]['liquidity_rank']))[:12]


def window(t, n=20, end=END):
    s = [x for x in series[t] if x[0] <= end]
    return s[-n - 1], s[-n:]


def ret(t, n=20, end=END):  # gold: from the close one session before the window
    before, w = window(t, n, end)
    return w[-1][1] / before[1] - 1


def ret_short(t, n=20, end=END):  # shortcut: from the window's first close
    _, w = window(t, n, end)
    return w[-1][1] / w[0][1] - 1


def vol(t, sample=True):
    _, w = window(t)
    r = [x[2] for x in w]
    return statistics.stdev(r) if sample else statistics.pstdev(r)


manufacturing = [t for t in assets if assets[t]['sector'] == 'Manufacturing']
candidates = [
    ('O-peer-pairs', 'How many declared peer pairs are there?', len(pairs), len(links), 'count'),
    ('O-manufacturing-pairs', 'How many declared peer pairs have both issuers in the Manufacturing sector?',
     sum(all(assets[x]['sector'] == 'Manufacturing' for x in p) for p in pairs),
     sum(assets[r['source_asset_id']]['sector'] == 'Manufacturing' and assets[r['target_asset_id']]['sector'] == 'Manufacturing' for r in links), 'count'),
    ('O-return-stio', 'What was issuer STIO\'s return over the 20 trading sessions ending 2026-08-31?', ret('STIO'), ret_short('STIO'), 'return'),
    ('O-return-clos', 'What was issuer CLOS\'s return over the 5 trading sessions ending 2026-08-24?',
     ret('CLOS', 5, '2026-08-24'), ret_short('CLOS', 5, '2026-08-24'), 'return'),
    ('O-median-manufacturing', 'What is the median, across issuers in the Manufacturing sector, of each issuer\'s return over the 20 trading sessions ending 2026-08-31?',
     statistics.median(ret(t) for t in manufacturing), statistics.median(ret_short(t) for t in manufacturing), 'return'),
    ('O-positive-top12', 'How many of the 12 most liquid issuers had a positive return over the 20 trading sessions ending 2026-08-31?',
     sum(ret(t) > 0 for t in top12), sum(ret_short(t) > 0 for t in top12), 'count'),
    ('O-volatility-peax', 'What was issuer PEAX\'s daily volatility over the 20 trading sessions ending 2026-08-31?', vol('PEAX'), vol('PEAX', False), 'volatility'),
    ('O-volatility-top12', 'What is the average daily volatility of the 12 most liquid issuers over the 20 trading sessions ending 2026-08-31?',
     statistics.fmean(vol(t) for t in top12), statistics.fmean(vol(t, False) for t in top12), 'volatility'),
]
TOLERANCE = {'count': ('abs', 0), 'return': ('abs', 5e-4), 'volatility': ('rel', 5e-3)}


def matches(value, gold, kind):
    mode, tol = TOLERANCE[kind]
    return abs(value - gold) <= (tol if mode == 'abs' else tol * abs(gold))


questions, dropped = [], []
for qid, text, gold, shortcut, kind in candidates:
    entry = {'id': qid, 'question': text, 'gold': gold, 'shortcut': shortcut, 'kind': kind, 'tolerance': TOLERANCE[kind]}
    (questions if not matches(shortcut, gold, kind) else dropped).append(entry)
import sys  # noqa: E402

(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'ontology_questions.json').write_text(json.dumps({'questions': questions, 'dropped_unqualified': dropped}, indent=1) + '\n')
for q in questions:
    print(f"{q['id']:24s} gold {q['gold']:.6g}  shortcut {q['shortcut']:.6g}")
print('dropped (shortcut equals gold):', [q['id'] for q in dropped])
