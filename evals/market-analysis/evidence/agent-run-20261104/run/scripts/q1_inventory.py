# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q1: describe and reconcile the approved tables; 20-session median return by sector as of 2026-08-31."""
import json, os
import pandas as pd

AS_OF = '2026-08-31'
assets = pd.read_csv('data/assets.csv')
prices = pd.read_csv('data/daily_prices.csv')
sessions = pd.read_csv('data/trading_sessions.csv')
news = pd.read_csv('data/company_news.csv')
rels = pd.read_csv('data/asset_relationships.csv')

ids = set(assets['asset_id'])
n_sessions = len(sessions)
rec = {
    'duplicate_price_keys': int(prices.duplicated(['asset_id', 'trading_date']).sum()),
    'orphan_price_rows': int((~prices['asset_id'].isin(ids)).sum()),
    'orphan_news_rows': int((~news['primary_asset_id'].isin(ids)).sum()),
    'issuers_missing_sessions': int(sum(1 for a in ids if (prices['asset_id'] == a).sum() < n_sessions)),
    'rows_after_as_of': int((prices['trading_date'] > AS_OF).sum()),
}
extra = {
    'price_dates_not_in_sessions': int((~prices['trading_date'].isin(set(sessions['trading_date']))).sum()),
    'orphan_relationship_rows': int((~rels['source_asset_id'].isin(ids) | ~rels['target_asset_id'].isin(ids)).sum()),
    'duplicate_asset_ids': int(assets['asset_id'].duplicated().sum()),
    'duplicate_news_ids': int(news['news_id'].duplicated().sum()),
    'duplicate_session_dates': int(sessions['trading_date'].duplicated().sum()),
    'adjusted_close_differs_from_close': int((prices['adjusted_close'] - prices['close']).abs().gt(1e-9).sum()),
}
# check total_return_1d convention: close / previous close - 1, 0.0 on first session
p = prices.sort_values(['asset_id', 'trading_date']).copy()
prev = p.groupby('asset_id')['close'].shift(1)
recomputed = (p['close'] / prev - 1).fillna(0.0)
extra['total_return_1d_max_abs_diff'] = float((recomputed - p['total_return_1d']).abs().max())
undirected = {tuple(sorted(x)) for x in zip(rels['source_asset_id'], rels['target_asset_id'])}
extra['declared_peer_pairs'] = len(undirected)

dates = sorted(sessions['trading_date'])
window = dates[dates.index(AS_OF) - 19: dates.index(AS_OF) + 1]
base_date = dates[dates.index(AS_OF) - 20]
wide = p.pivot(index='trading_date', columns='asset_id', values='adjusted_close')
ret20 = (wide.loc[AS_OF] / wide.loc[base_date] - 1).rename('return_20s').reset_index()
ret20 = ret20.merge(assets[['asset_id', 'sector']], on='asset_id')
sec = ret20.groupby('sector').agg(issuers=('asset_id', 'count'), median_return_20s=('return_20s', 'median')).reset_index()
sectors = [{'sector': str(r.sector), 'issuers': int(r.issuers), 'median_return_20s': round(float(r.median_return_20s), 6)}
           for r in sec.sort_values('median_return_20s', ascending=False).itertuples()]
out = {
    'issuers': len(assets), 'sessions': n_sessions, 'price_rows': len(prices), 'news_rows': len(news),
    'relationship_rows': len(rels), 'first_session': dates[0], 'last_session': dates[-1],
    'window_20s': [window[0], window[-1]], 'base_session': base_date,
    'reconciliation': rec, 'extra_checks': extra, 'sectors': sectors,
    'per_issuer_return_20s': {r.asset_id: round(float(r.return_20s), 6) for r in ret20.itertuples()},
    'engine': json.loads(os.environ.get('ACCELERATE_ENGINE', '{}')),
}
os.makedirs('outputs', exist_ok=True)
json.dump(out, open('outputs/q1_local.json', 'w'), indent=2)
print(json.dumps({k: out[k] for k in ('issuers', 'sessions', 'reconciliation', 'extra_checks', 'sectors')}, indent=2))
