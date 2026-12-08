# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q3: per-issuer z-scores vs a 2026-01-02..2026-06-30 baseline on return, intraday range and log volume; score 2026-07-01..2026-08-31."""
import json, os
import numpy as np
import pandas as pd

BASE = ('2026-01-02', '2026-06-30'); SCORE = ('2026-07-01', '2026-08-31'); NAME_Z = 2.5
prices = pd.read_csv('data/daily_prices.csv')
sessions = pd.read_csv('data/trading_sessions.csv')
news = pd.read_csv('data/company_news.csv')
p = prices.copy()
p['return'] = p['total_return_1d']
p['intraday_range'] = (p['high'] - p['low']) / p['open']
p['log_volume'] = np.log(p['volume'])
feats = ['return', 'intraday_range', 'log_volume']
base = p[(p['trading_date'] >= BASE[0]) & (p['trading_date'] <= BASE[1]) & (p['trading_date'] > '2026-01-02')]  # first-session return is 0 by convention
stats = base.groupby('asset_id')[feats].agg(['mean', 'std'])
sc = p[(p['trading_date'] >= SCORE[0]) & (p['trading_date'] <= SCORE[1])].copy()
for f in feats:
    mu = sc['asset_id'].map(stats[(f, 'mean')]); sd = sc['asset_id'].map(stats[(f, 'std')])
    sc['z_' + f] = (sc[f] - mu) / sd
zc = ['z_' + f for f in feats]
sc['score'] = np.sqrt((sc[zc] ** 2).sum(axis=1))
sc = sc.sort_values('score', ascending=False)
# news association (aligned session = first close at/after published_at)
sess = sessions[['trading_date', 'close_at']].copy(); sess['close_at'] = pd.to_datetime(sess['close_at'], utc=True)
sess = sess.sort_values('close_at')
nw = news.copy(); nw['published_at'] = pd.to_datetime(nw['published_at'], utc=True)
nw = pd.merge_asof(nw.sort_values('published_at'), sess.rename(columns={'close_at': 'published_at_close'}),
                   left_on='published_at', right_on='published_at_close', direction='forward')
top = []
for r in sc.head(10).itertuples():
    named = [f for f in feats if abs(getattr(r, 'z_' + f)) >= NAME_Z]
    if not named:
        named = [max(feats, key=lambda f: abs(getattr(r, 'z_' + f)))]
    m = nw[(nw['primary_asset_id'] == r.asset_id) & (nw['trading_date'] == r.trading_date)]
    top.append({'asset_id': r.asset_id, 'session': r.trading_date, 'score': round(float(r.score), 3),
                'features': named, 'z': {f: round(float(getattr(r, 'z_' + f)), 2) for f in feats},
                'values': {'return': round(float(r.total_return_1d), 6),
                           'intraday_range': round(float(r.intraday_range), 6), 'volume': int(r.volume)},
                'news_same_session': [{'news_id': x.news_id, 'sentiment_label': x.sentiment_label, 'event_type': x.event_type,
                                       'headline': x.headline} for x in m.itertuples()]})
out = {'baseline': list(BASE), 'scored': list(SCORE),
       'method': ('Per-issuer z-scores against each issuer\'s own baseline (2026-01-05..2026-06-30 sessions; the 2026-01-02 '
                  'return is 0 by convention and excluded) for total_return_1d, intraday_range=(high-low)/open and '
                  'log(volume); score = Euclidean norm of the three z-scores; a feature is named when |z| >= %.1f '
                  '(else the largest |z|). Scores are neither forecasts nor explanations.' % NAME_Z),
       'feature_threshold_abs_z': NAME_Z, 'top': top, 'scored_rows': int(len(sc)),
       'not_a_forecast_or_explanation': True, 'engine': json.loads(os.environ.get('ACCELERATE_ENGINE', '{}'))}
json.dump(out, open('outputs/q3.json', 'w'), indent=2)
print(json.dumps(top, indent=1))
