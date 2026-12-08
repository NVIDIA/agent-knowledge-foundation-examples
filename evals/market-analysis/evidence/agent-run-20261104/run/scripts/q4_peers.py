# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4: declared-peer return-correlation network 2026-06-01..2026-08-31; PageRank (0.85) weighted by |corr|."""
import json, os
import pandas as pd
import networkx as nx

W = ('2026-06-01', '2026-08-31')
prices = pd.read_csv('data/daily_prices.csv')
rels = pd.read_csv('data/asset_relationships.csv')
win = prices[(prices['trading_date'] >= W[0]) & (prices['trading_date'] <= W[1])]
r = win.pivot(index='trading_date', columns='asset_id', values='total_return_1d')
pairs = sorted({tuple(sorted(x)) for x in zip(rels['source_asset_id'], rels['target_asset_id'])})
rows = []
for a, b in pairs:
    both = r[[a, b]].dropna()
    rows.append({'first_asset': a, 'second_asset': b, 'correlation': round(float(both[a].corr(both[b])), 6),
                 'sessions': int(len(both))})
rows.sort(key=lambda x: -x['correlation'])
G = nx.Graph()
for x in rows:
    G.add_edge(x['first_asset'], x['second_asset'], weight=abs(x['correlation']))
pr = nx.pagerank(G, alpha=0.85, weight='weight')
central = sorted(pr.items(), key=lambda kv: -kv[1])
out = {'window': list(W), 'declared_pairs': len(pairs), 'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(),
       'all_pairs': rows, 'top_pairs': rows[:10],
       'pagerank': [{'asset_id': k, 'pagerank': round(float(v), 6), 'degree': int(G.degree(k))} for k, v in central],
       'central_assets': [k for k, _ in central[:8]],
       'centrality_method': 'PageRank, damping 0.85, over the undirected declared-peer graph (27 pairs from asset_relationships.csv only), edge weight = |Pearson correlation of total_return_1d| on shared sessions 2026-06-01..2026-08-31',
       'engine': json.loads(os.environ.get('ACCELERATE_ENGINE', '{}'))}
json.dump(out, open('outputs/q4.json', 'w'), indent=2)
print(json.dumps({k: out[k] for k in ('top_pairs', 'pagerank')}, indent=1))
