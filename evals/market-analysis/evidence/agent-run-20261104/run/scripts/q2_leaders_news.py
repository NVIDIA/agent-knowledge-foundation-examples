# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q2: top-12 liquidity universe; 20-session return and daily volatility ending 2026-08-31; news sentiment vs 5-session forward return."""
import json, os
import pandas as pd

AS_OF = '2026-08-31'
assets = pd.read_csv('data/assets.csv')
prices = pd.read_csv('data/daily_prices.csv')
sessions = pd.read_csv('data/trading_sessions.csv')
news = pd.read_csv('data/company_news.csv')

top12 = assets[assets['liquidity_rank'] <= 12].sort_values('liquidity_rank')['asset_id'].tolist()
dates = sorted(sessions['trading_date'])
i = dates.index(AS_OF)
window, base = dates[i - 19: i + 1], dates[i - 20]
adj = prices.pivot(index='trading_date', columns='asset_id', values='adjusted_close').sort_index()
r1d = prices.pivot(index='trading_date', columns='asset_id', values='total_return_1d').sort_index()
leaders = []
for a in top12:
    leaders.append({'asset_id': a, 'total_return': round(float(adj.loc[AS_OF, a] / adj.loc[base, a] - 1), 6),
                    'daily_volatility': round(float(r1d.loc[window, a].std(ddof=1)), 6)})
leaders.sort(key=lambda x: -x['total_return'])

# news alignment
sess = sessions[['trading_date', 'close_at']].copy()
sess['close_at'] = pd.to_datetime(sess['close_at'], utc=True)
sess = sess.sort_values('close_at').reset_index(drop=True)
nw = news[news['primary_asset_id'].isin(top12)].copy()
nw['published_at'] = pd.to_datetime(nw['published_at'], utc=True)
lo, hi = pd.Timestamp('2026-08-17T00:00:00Z'), pd.Timestamp('2026-08-25T00:00:00Z')
nw = nw[(nw['published_at'] >= lo) & (nw['published_at'] < hi)].sort_values('published_at')
close_list = list(sess['close_at'])
items = []
for r in nw.itertuples():
    idx = next((k for k, c in enumerate(close_list) if c >= r.published_at), None)
    aligned = sess['trading_date'][idx] if idx is not None else None
    fwd = None
    if idx is not None and idx + 5 < len(sess):
        later = sess['trading_date'][idx + 5]
        fwd = float(adj.loc[later, r.primary_asset_id] / adj.loc[aligned, r.primary_asset_id] - 1)
    items.append({'news_id': r.news_id, 'asset_id': r.primary_asset_id, 'published_at': r.published_at.isoformat(),
                  'aligned_session': aligned, 'sentiment_label': r.sentiment_label, 'event_type': r.event_type,
                  'headline': r.headline, 'forward_return_5': None if fwd is None else round(fwd, 6)})
reaction = []
for label in ['positive', 'neutral', 'negative']:
    sub = [x for x in items if x['sentiment_label'] == label]
    have = [x['forward_return_5'] for x in sub if x['forward_return_5'] is not None]
    reaction.append({'sentiment_label': label, 'items': len(have), 'items_listed': len(sub),
                     'excluded_no_5_later_sessions': len(sub) - len(have),
                     'mean_forward_return_5': round(sum(have) / len(have), 6) if have else None,
                     'median_forward_return_5': round(float(pd.Series(have).median()), 6) if have else None,
                     'share_positive': round(sum(v > 0 for v in have) / len(have), 3) if have else None})
out = {'universe_top12': top12, 'window': [window[0], window[-1]], 'base_session': base, 'leaders': leaders,
       'news_window_utc': [lo.isoformat(), '2026-08-24T23:59:59Z'], 'news_items': items, 'news_reaction': reaction,
       'causal_claim': False, 'engine': json.loads(os.environ.get('ACCELERATE_ENGINE', '{}'))}
json.dump(out, open('outputs/q2.json', 'w'), indent=2)
print(json.dumps({k: out[k] for k in ('leaders', 'news_reaction')}, indent=2))
print(len(items), 'items')
