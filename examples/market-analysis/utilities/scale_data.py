#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a scaled copy of the example's tables for the GPU study: same schema and sessions, more issuers.

  python3.12 utilities/scale_data.py OUT_DIR --issuers 5000 [--peers 8] [--seed 7] [--source data]

The scale switch (prepare_run.py --scale N uses it): writes assets, daily_prices, trading_sessions, company_news and
asset_relationships CSVs in the example's schema, so the same questions and scripts run at a size where the GPU pays off.
Sessions and industries come from --source (default: this folder's data/). Prices follow a market +
industry + issuer factor model with Student-t shocks; each issuer declares up to --peers same-industry peers; news arrives
about once a month per issuer. The data only has to be realistic enough to load the analyses the way the questions do; it
carries no scripted events, so the eval kit has no ground truth for Question 3 at scale. NumPy and pandas only.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SOURCE = Path(__file__).resolve().parents[1] / 'data'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', type=Path)
    ap.add_argument('--issuers', type=int, required=True)
    ap.add_argument('--peers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--source', type=Path, default=DEFAULT_SOURCE, help='data/ to take sessions and industries from')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    sessions = pd.read_csv(a.source / 'trading_sessions.csv')
    days = pd.to_datetime(sessions['trading_date'])
    industries = pd.read_csv(a.source / 'assets.csv')[['sic_code', 'sector', 'industry', 'exchange']].drop_duplicates('sic_code')
    n, t = a.issuers, len(days)
    ind = rng.integers(0, len(industries), n)
    ids = np.array([f'S{i:06d}' for i in range(n)])

    student = lambda shape: rng.standard_t(4, shape) / np.sqrt(2.0)  # unit variance
    market = student(t) * 0.010
    industry = student((len(industries), t)) * 0.008
    beta, gamma = rng.uniform(0.6, 1.4, n), rng.uniform(0.5, 1.2, n)
    vol = rng.uniform(0.010, 0.030, n)
    ret = beta[:, None] * market + gamma[:, None] * industry[ind] + vol[:, None] * student((n, t))
    ret[:, 0] = 0.0
    close = np.round(rng.uniform(10, 200, n)[:, None] * np.cumprod(1 + ret, axis=1), 4)
    total = np.zeros_like(close)
    total[:, 1:] = close[:, 1:] / close[:, :-1] - 1
    base_dv = np.exp(rng.uniform(np.log(2e6), np.log(5e9), n))
    dollar = base_dv[:, None] * np.exp(0.25 * rng.standard_normal((n, t)) + 0.35 * np.abs(total) / vol[:, None])
    volume = np.maximum(1, np.round(dollar / close)).astype(np.int64)
    open_ = np.round(close * (1 + 0.3 * vol[:, None] * rng.standard_normal((n, t))), 4)
    high = np.round(np.maximum(open_, close) * (1 + 0.6 * vol[:, None] * np.abs(rng.standard_normal((n, t)))), 4)
    low = np.round(np.minimum(open_, close) * (1 - 0.6 * vol[:, None] * np.abs(rng.standard_normal((n, t)))), 4)

    dates = np.tile(sessions['trading_date'].to_numpy(), n)
    asset_col = np.repeat(ids, t)
    pd.DataFrame({'price_id': np.char.add(np.char.add(asset_col.astype(str), '-'), dates.astype(str)), 'asset_id': asset_col,
                  'trading_date': dates, 'open': open_.ravel(), 'high': high.ravel(), 'low': low.ravel(), 'close': close.ravel(),
                  'adjusted_close': close.ravel(), 'volume': volume.ravel(), 'dollar_volume': np.round(volume * close, 2).ravel(),
                  'total_return_1d': np.round(total, 8).ravel()}).to_csv(a.out / 'daily_prices.csv', index=False)

    median_dv = np.median(volume * close, axis=1)
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(-median_dv, kind='stable')] = np.arange(1, n + 1)
    meta = industries.iloc[ind].reset_index(drop=True)
    pd.DataFrame({'asset_id': ids, 'company_name': [f'Scaled Issuer {i}' for i in range(n)], 'sic_code': meta['sic_code'],
                  'sector': meta['sector'], 'industry': meta['industry'], 'exchange': meta['exchange'], 'profile': '',
                  'first_session': sessions['trading_date'].iloc[0], 'last_session': sessions['trading_date'].iloc[-1],
                  'sessions': t, 'median_dollar_volume': np.round(median_dv, 2), 'liquidity_rank': rank,
                  'is_synthetic': 'true'}).to_csv(a.out / 'assets.csv', index=False)
    sessions.assign(symbols=n).to_csv(a.out / 'trading_sessions.csv', index=False)

    pairs = []
    for k in range(len(industries)):  # a ring of declared peers inside each industry, both directions
        members = ids[ind == k]
        for step in range(1, min(a.peers // 2, len(members) - 1) + 1):
            pairs += list(zip(members, np.roll(members, -step)))
    edges = pd.DataFrame(pairs, columns=['source_asset_id', 'target_asset_id']).drop_duplicates()
    edges = pd.concat([edges, edges.rename(columns={'source_asset_id': 'target_asset_id', 'target_asset_id': 'source_asset_id'})]).drop_duplicates()
    edges.insert(0, 'relationship_id', [f'R{i:08d}' for i in range(len(edges))])
    edges.assign(relationship_type='declared_peer', peer_rank=1).to_csv(a.out / 'asset_relationships.csv', index=False)

    count = rng.poisson(t / 21, n)  # about one item per issuer-month
    who = np.repeat(np.arange(n), count)
    day = rng.integers(0, t, len(who))
    minute = rng.integers(11 * 60, 20 * 60 + 31, len(who))
    stamp = days.to_numpy()[day] + pd.to_timedelta(minute, unit='m').to_numpy()
    labels = rng.choice(['positive', 'neutral', 'negative'], len(who), p=[0.4, 0.3, 0.3])
    pd.DataFrame({'news_id': [f'N{i:08d}' for i in range(len(who))], 'primary_asset_id': ids[who],
                  'published_at': pd.to_datetime(stamp).strftime('%Y-%m-%dT%H:%M:%SZ'), 'source_name': 'Synthetic Newswire',
                  'headline': '', 'event_type': 'update', 'sentiment_label': labels}).to_csv(a.out / 'company_news.csv', index=False)
    print(f'{n} issuers, {t} sessions, {n * t:,} price rows, {len(who):,} news items, {len(edges):,} peer links -> {a.out}')


if __name__ == '__main__':
    main()
