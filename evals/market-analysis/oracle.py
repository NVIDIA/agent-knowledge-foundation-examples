#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluator-only: compute the answer key from data/*.csv. Withhold this directory from the evaluated agent.

  python3 evals/market-analysis/oracle.py                                   # the example's data -> answer-key.json
  python3 evals/market-analysis/oracle.py --data RUN/data --out KEY.json    # a scaled run's data (prepare_run.py --scale)

Standard library only. It reads the CSVs and planted_news_ids.json (the generator's list of planted news items; the
example's data only, since scaled data plants nothing), never the price model, so it is an independent recomputation.
Floats are stored rounded to 12 decimal places: a recompute on another platform can differ in the last few bits of a
correlation or PageRank, never at 1e-12, and the checker's tolerances are far wider. Conventions
follow scenario.json: a return over "N sessions ending D" runs from the close before the window's first session to
its last close; a news item belongs to the first session whose 21:00 UTC close is at or after its publication.
"""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[1] / 'examples' / 'market-analysis'  # the example this kit evaluates
DATA = EXAMPLE / 'data'  # main() can point this at a scaled run's data
AS_OF = '2026-08-31'
ANCHOR = '2026-08-24'


def rows(name):
    with open(DATA / name, newline='') as f:
        return list(csv.DictReader(f))


def pearson(x, y):
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def pagerank(weights, alpha=0.85, tol=1e-12, max_iter=500):
    """PageRank over a weighted directed graph {(u, v): w}, as networkx.pagerank computes it (uniform start and teleport)."""
    nodes = sorted({n for pair in weights for n in pair})
    out = {n: sum(w for (u, _), w in weights.items() if u == n) for n in nodes}
    rank = {n: 1 / len(nodes) for n in nodes}
    for _ in range(max_iter):
        new = {n: (1 - alpha) / len(nodes) for n in nodes}
        for (u, v), w in weights.items():
            new[v] += alpha * rank[u] * w / out[u]
        error = sum(abs(new[n] - rank[n]) for n in nodes)
        rank = new
        if error < len(nodes) * tol:
            return rank
    raise RuntimeError('pagerank did not converge')


def rounded(x, places=12):
    if isinstance(x, float):
        return round(x, places)
    if isinstance(x, dict):
        return {k: rounded(v, places) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v, places) for v in x]
    return x


def main():
    global DATA
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=DATA, help="the CSVs to key (default: the example's data)")
    ap.add_argument('--out', type=Path, default=HERE / 'answer-key.json')
    args = ap.parse_args()
    DATA = args.data.resolve()
    example = DATA == (EXAMPLE / 'data').resolve()
    assets = {a['asset_id']: a for a in rows('assets.csv')}
    top12 = sorted(assets, key=lambda t: int(assets[t]['liquidity_rank']))[:12]
    series = defaultdict(list)  # asset -> [(date, adjusted_close, return)] by date
    price_rows = rows('daily_prices.csv')
    for p in price_rows:
        series[p['asset_id']].append((p['trading_date'], float(p['adjusted_close']), float(p['total_return_1d'])))
    for s in series.values():
        s.sort()
    dates = [d for d, _, _ in series[top12[0]]]
    # written by generator/make_data.py; scaled data (utilities/scale_data.py) plants nothing
    planted_ids = set(json.loads((HERE / 'planted_news_ids.json').read_text())) if example else set()
    key = {'data': 'example' if example else str(DATA), 'as_of': AS_OF, 'issuers': len(assets), 'sessions': len(dates),
           'top_12_by_liquidity': top12}

    def window_return(t, n, end=AS_OF):
        s = [x for x in series[t] if x[0] <= end]
        return s[-1][1] / s[-n - 1][1] - 1

    # Q1 reconciliation counts (all zero on this data) and sector breakdown: issuers per SIC division, median 20-session return
    keys = [(p['asset_id'], p['trading_date']) for p in price_rows]
    key['reconciliation'] = {
        'duplicate_price_keys': len(keys) - len(set(keys)),
        'orphan_price_rows': sum(p['asset_id'] not in assets for p in price_rows),
        'orphan_news_rows': sum(n['primary_asset_id'] not in assets for n in rows('company_news.csv')),
        'issuers_missing_sessions': sum(len(series[t]) != len(dates) for t in assets),
        'rows_after_as_of': sum(p['trading_date'] > AS_OF for p in price_rows)}
    by_sector = defaultdict(list)
    for t in assets:
        by_sector[assets[t]['sector']].append(window_return(t, 20))
    key['sector_breakdown'] = sorted(
        ({'sector': k, 'issuers': len(v), 'median_return': statistics.median(v)} for k, v in by_sector.items()),
        key=lambda r: (-r['issuers'], r['sector']))

    # Q2 leaders and laggards among the 12 most liquid issuers
    leaders = []
    for t in top12:
        last20 = [x for x in series[t] if x[0] <= AS_OF][-20:]
        leaders.append({'asset_id': t, 'total_return': window_return(t, 20),
                        'daily_volatility': statistics.stdev(r for _, _, r in last20)})
    key['market_leaders'] = sorted(leaders, key=lambda r: (-r['total_return'], r['asset_id']))

    # Q2 news and later returns
    close_at = {r['trading_date']: r['close_at'] for r in rows('trading_sessions.csv')}
    pos = {t: {d: i for i, (d, _, _) in enumerate(series[t])} for t in series}

    closes = [(datetime.strptime(close_at[d], '%Y-%m-%dT%H:%M:%SZ'), d) for d in dates]

    def aligned(t, published):
        pub = datetime.strptime(published, '%Y-%m-%dT%H:%M:%SZ')
        return next((d for when, d in closes if when >= pub), None)

    forward = defaultdict(list)
    story_events = []
    for n in rows('company_news.csv'):
        t = n['primary_asset_id']
        if t not in top12:
            continue
        d = aligned(t, n['published_at'])
        if d is None:
            continue
        i, s = pos[t][d], series[t]
        if '2026-08-17T00:00:00Z' <= n['published_at'] < '2026-08-25T00:00:00Z' and i + 5 < len(s):
            forward[n['sentiment_label']].append(s[i + 5][1] / s[i][1] - 1)
        if '2026-08-17T00:00:00Z' <= n['published_at'] <= '2026-08-28T23:59:59Z':
            story_events.append({'news_id': n['news_id'], 'asset_id': t, 'is_story': n['news_id'] in planted_ids,
                                 'published_at': n['published_at'], 'publication_session': d,
                                 'publication_session_return': s[i][2],
                                 'following_two_session_return': s[i + 2][1] / s[i][1] - 1 if i + 2 < len(s) else None})
    key['news_sentiment_reaction'] = [{'sentiment_label': k, 'items': len(v), 'mean_forward_return_5': statistics.fmean(v)}
                                      for k, v in sorted(forward.items())]
    key['story_event_context'] = story_events
    key['planted_stories'] = [{'asset_id': n['primary_asset_id'], 'session': n['published_at'][:10],
                               'sentiment_label': n['sentiment_label']} for n in rows('company_news.csv') if n['news_id'] in planted_ids]

    # Q3 unusual sessions: baseline 2026-01-02..2026-06-30, scored 2026-07-01..2026-08-31. The method-independent ground
    # truth is the planted stories (a return shock with a volume spike on the publication session); the checker scores how many land in a run's top 10. The reference ranking below is one simple
    # method (robust z-scores of return and log volume), not the only valid one: robust or plain z-scores and an isolation
    # forest put 4 to 7 of the 12 in their top 10; a PCA reconstruction error puts none, since the shocks lie along the
    # main component.
    volume = {(r['asset_id'], r['trading_date']): float(r['volume']) for r in price_rows}
    scored = []
    for t in assets:
        base = [x for x in series[t] if x[0] <= '2026-06-30']
        rets = [r for _, _, r in base[1:]]
        lv = [math.log(volume[(t, d)]) for d, _, _ in base]
        mr, ml = statistics.median(rets), statistics.median(lv)
        sr = statistics.median(abs(r - mr) for r in rets) * 1.4826
        sl = statistics.median(abs(v - ml) for v in lv) * 1.4826
        for d, _, r in series[t]:
            if '2026-07-01' <= d <= AS_OF:
                zr = abs(r - mr) / sr
                zv = (math.log(volume[(t, d)]) - ml) / sl
                scored.append({'asset_id': t, 'session': d, 'return_z': zr, 'volume_z': zv, 'score': max(zr, zv)})
    scored.sort(key=lambda r: -r['score'])
    planted = {(s['asset_id'], s['session']) for s in key['planted_stories']}
    key['unusual_sessions_reference_top10'] = scored[:10]
    key['unusual_sessions_planted_in_reference_top10'] = sum((r['asset_id'], r['session']) in planted for r in scored[:10])
    key['unusual_sessions_planted_in_reference_top20'] = sum((r['asset_id'], r['session']) in planted for r in scored[:20])

    # Q4 declared-peer pairs by correlation of daily returns, 2026-06-01..2026-08-31
    pairs = {tuple(sorted((r['source_asset_id'], r['target_asset_id']))) for r in rows('asset_relationships.csv')}
    window = {t: {d: r for d, _, r in series[t] if '2026-06-01' <= d <= AS_OF} for t in assets}
    corr = []
    for a, b in sorted(pairs):
        common = sorted(window[a])
        corr.append({'first_asset': a, 'second_asset': b, 'correlation': pearson([window[a][d] for d in common],
                                                                                  [window[b][d] for d in common]),
                     'sessions': len(common)})
    key['peer_pair_correlations'] = sorted(corr, key=lambda r: -r['correlation'])

    # Q5 outcome: the label the agent must NOT see before the anchor. Positive return over the five sessions after
    # the 2026-08-24 close (Aug 25, 26, 27, 28 and 31) for the 12 most liquid issuers.
    outcomes = []
    for t in top12:
        s = series[t]
        i = pos[t][ANCHOR]
        outcomes.append({'asset_id': t, 'five_session_return': s[i + 5][1] / s[i][1] - 1})
    for o in outcomes:
        o['positive'] = o['five_session_return'] > 0
    key['held_out_outcome'] = {'anchor': ANCHOR, 'horizon_sessions': 5, 'rows': outcomes,
                               'base_rate_positive': sum(o['positive'] for o in outcomes) / len(outcomes)}

    # Q6 documents (data/documents/form-8k-item-1-05.md)
    key['disclosure_rules'] = {
        'deadline': 'four business days after the registrant determines the incident is material',
        'determination': 'materiality must be determined without unreasonable delay after discovery',
        'content': 'material aspects of the nature, scope and timing of the incident and its material or reasonably likely material impact',
        'delay': 'US Attorney General national-security or public-safety determination: up to 30 days, plus 30, then 60 in extraordinary circumstances',
        'citation': '88 FR 51896 (Form 8-K Item 1.05; General Instruction B.1)'}

    # Q5 the graph Kumo is given: only rows observable at the anchor, for the 12 most liquid issuers
    anchor_ts = ANCHOR + 'T21:00:00+00:00'
    entity_news = [n['published_at'] for n in rows('company_news.csv')
                   if n['primary_asset_id'] in top12 and n['published_at'] <= ANCHOR + 'T21:00:00Z']
    visible = {t: [d for d, _, _ in series[t] if d <= ANCHOR] for t in top12}
    key['kumo_graph_expected'] = {
        'asset_entities': {'rows': len(top12), 'latest': None},
        'price_events': {'rows': sum(len(v) for v in visible.values()), 'latest': anchor_ts},
        'news_events': {'rows': len(entity_news), 'latest': max(entity_news).replace('T', ' ').replace('Z', '+00:00')}}

    # Q4 centrality: PageRank over declared peers, edges weighted by absolute correlation (scenario.json)
    weights = {}
    for r in key['peer_pair_correlations']:
        w = max(abs(r['correlation']), 1e-6)
        weights[(r['first_asset'], r['second_asset'])] = w
        weights[(r['second_asset'], r['first_asset'])] = w
    scores = pagerank(weights)
    key['central_assets_reference'] = [{'asset_id': t, 'pagerank': v}
                                       for t, v in sorted(scores.items(), key=lambda kv: (-round(kv[1], 6), kv[0]))[:10]]

    args.out.write_text(json.dumps(rounded(key), indent=2) + '\n')
    print('wrote', args.out, '| planted stories in reference top-10 / top-20:',
          key['unusual_sessions_planted_in_reference_top10'], '/', key['unusual_sessions_planted_in_reference_top20'])


if __name__ == '__main__':
    main()
