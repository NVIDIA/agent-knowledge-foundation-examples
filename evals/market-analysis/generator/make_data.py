#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the synthetic market tables in ../../data/ from the roster, stories and headline templates beside this file.

Evaluator-only: this folder holds the planted-story inputs and the price model, so keep it from the evaluated agent.
It also writes ../planted_news_ids.json, the answer-side record of which news items are planted stories.

Standard library only and fully seeded: the same inputs always give byte-identical CSVs.
Every issuer, price and news item is fictional; none of it is investment advice.

Price model (daily): r = drift + beta*market + gamma*industry + vol*noise + news, with Student-t (4 df) factors
scaled to unit variance. Twelve "story" issuers each get one planted news event whose shock lands on the
publication session and drifts a further 30% over the next five sessions. Background news tilts the *next*
session's return by 0.3 issuer volatilities, with its sentiment.
"""
import csv
import json
import math
import random
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / 'examples' / 'market-analysis' / 'data'  # the example's tables; argv[1] overrides (tests)
KEY_DIR = HERE.parent
SEED = 20260929
START, END = date(2026, 1, 2), date(2026, 8, 31)
# NYSE holidays in the window (Independence Day falls on a Saturday, so it is observed on Friday July 3).
HOLIDAYS = {date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25), date(2026, 6, 19),
            date(2026, 7, 3)}
CLOSE_UTC = time(21, 0)  # sessions close at 21:00 UTC in the data; a news item belongs to the first close at/after it
# SIC code -> (daily-volatility multiplier, typical share price).
INDUSTRY = {3674: (1.4, 90), 7372: (1.3, 70), 7370: (1.1, 55), 3576: (1.1, 45), 2834: (1.5, 40), 2836: (1.8, 25),
            3841: (1.0, 60), 6022: (0.8, 35), 6211: (1.1, 50), 6331: (0.7, 65), 6798: (0.8, 30), 4911: (0.6, 55),
            4813: (0.8, 25), 4512: (1.3, 30), 4213: (1.0, 45), 1311: (1.3, 35), 1040: (1.5, 20), 3711: (1.6, 40),
            3714: (1.0, 40), 3560: (0.9, 60), 3812: (0.9, 80), 5961: (1.3, 50), 5812: (0.9, 45), 2080: (0.6, 50),
            1531: (1.1, 55), 7011: (1.0, 40)}
STORY_SHOCK = [0.09, -0.08, 0.12, -0.07, 0.06, -0.06, 0.07, -0.09, 0.10, -0.08, 0.06, -0.07]  # by roster slot
EVENT_WEIGHTS = {'earnings': 4, 'guidance': 2, 'product': 3, 'contract': 2, 'partnership': 2, 'regulatory': 2,
                 'legal': 1, 'management': 1, 'operations': 2, 'capital': 1}
SENTIMENT_WEIGHTS = {'positive': 0.4, 'neutral': 0.3, 'negative': 0.3}
TILT = {'positive': 1, 'neutral': 0, 'negative': -1}


def rng(*key):
    return random.Random(':'.join(str(k) for k in (SEED, *key)))


def student_t(r, df=4):
    """Student-t scaled to unit variance."""
    chi2 = sum(r.gauss(0, 1) ** 2 for _ in range(df))
    return r.gauss(0, 1) / math.sqrt(chi2 / df) / math.sqrt(df / (df - 2))


def jsonl(name):
    return [json.loads(line) for line in (HERE / name).read_text().splitlines() if line.strip()]


def write_csv(name, header, rows):
    with open(DATA / name, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def sessions():
    day, out = START, []
    while day <= END:
        if day.weekday() < 5 and day not in HOLIDAYS:
            out.append(day)
        day += timedelta(days=1)
    return out


def background_news(roster, days, templates):
    """Seeded background items: ~1 per issuer-month (3 for story issuers), at a uniform time in 11:00-20:30 UTC."""
    by_key = {}
    for t in templates:
        by_key.setdefault((t['event_type'], t['sentiment_label']), []).append(t['template'])
    items = []
    for a in roster:
        r = rng('news', a['slot'])
        p = (3.0 if a['is_story'] else 1.0) / 21
        for d in days:
            if r.random() < p:
                event = r.choices(list(EVENT_WEIGHTS), list(EVENT_WEIGHTS.values()))[0]
                sentiment = r.choices(list(SENTIMENT_WEIGHTS), list(SENTIMENT_WEIGHTS.values()))[0]
                minute = r.randrange(11 * 60, 20 * 60 + 31)
                template = r.choice(by_key[(event, sentiment)])
                items.append({'slot': a['slot'], 'date': d, 'at': datetime.combine(d, time(minute // 60, minute % 60), timezone.utc),
                              'event_type': event, 'sentiment_label': sentiment, 'is_story': False,
                              'headline': template.format(company=a['company_name']), 'summary': ''})
    return items


def main():
    roster, stories, templates = jsonl('roster.jsonl'), jsonl('stories.jsonl'), jsonl('news_templates.jsonl')
    days = sessions()
    index = {d: i for i, d in enumerate(days)}
    by_slot = {a['slot']: a for a in roster}

    news = background_news(roster, days, templates)
    for s in stories:
        assert by_slot[s['slot']]['ticker'] == s['ticker']
        shock = STORY_SHOCK[s['slot']]
        assert (shock > 0) == (s['sentiment_label'] == 'positive'), s['ticker']
        d = date.fromisoformat(s['date'])
        minute = rng('story_time', s['slot']).randrange(11 * 60, 20 * 60 + 31)  # same window as background news
        news.append({'slot': s['slot'], 'date': d, 'at': datetime.combine(d, time(minute // 60, minute % 60), timezone.utc),
                     'event_type': s['event_type'], 'sentiment_label': s['sentiment_label'], 'is_story': True,
                     'headline': s['headline'], 'summary': s['summary'], 'shock': shock})
    news.sort(key=lambda n: (n['at'], n['slot'], not n['is_story']))
    for i, n in enumerate(news, 1):
        n['news_id'] = f'N{i:05d}'

    market_rng = rng('market')
    market = [student_t(market_rng) * 0.010 for _ in days]
    industry = {}
    for sic in sorted({a['sic_code'] for a in roster}):
        r = rng('industry', sic)
        industry[sic] = [student_t(r) * 0.008 for _ in days]

    asset_rows, price_rows = [], []
    medians = {}
    for a in roster:
        r = rng('issuer', a['slot'])
        mult, price0 = INDUSTRY[a['sic_code']]
        vol = r.uniform(0.010, 0.022) * mult
        beta, gamma = r.uniform(0.6, 1.4), r.uniform(0.5, 1.2)
        drift = r.uniform(-0.05, 0.15) / 252
        total_vol = math.sqrt((beta * 0.010) ** 2 + (gamma * 0.008) ** 2 + vol ** 2)
        base_dv = math.exp(r.uniform(math.log(2e9), math.log(6e9))) if a['is_story'] else math.exp(r.uniform(math.log(2e6), math.log(4e8)))
        price = price0 * r.uniform(0.3, 3.0)

        news_ret, news_vol = [0.0] * len(days), [1.0] * len(days)
        for n in (n for n in news if n['slot'] == a['slot']):
            i = index[n['date']]  # published before the close, so its session is its own date
            news_vol[i] = max(news_vol[i], r.uniform(2.0, 4.0))
            if n['is_story']:
                news_ret[i] += n['shock']
                for k in range(1, 6):
                    if i + k < len(days):
                        news_ret[i + k] += 0.3 * n['shock'] / 5
            elif i + 1 < len(days):
                news_ret[i + 1] += 0.3 * vol * TILT[n['sentiment_label']]

        prev, dvs = None, []
        for i, d in enumerate(days):
            ret = drift + beta * market[i] + gamma * industry[a['sic_code']][i] + vol * student_t(r) + news_ret[i]
            close = round((prev if prev else price) * (1 + ret), 4) if prev else round(price, 4)
            tr = round(close / prev - 1, 8) if prev else 0.0
            open_ = round((prev or close) * (1 + 0.3 * vol * r.gauss(0, 1)), 4)
            high = round(max(open_, close) * (1 + 0.6 * vol * abs(r.gauss(0, 1))), 4)
            low = round(min(open_, close) * (1 - 0.6 * vol * abs(r.gauss(0, 1))), 4)
            dv = base_dv * math.exp(0.25 * r.gauss(0, 1) + 0.35 * abs(tr) / total_vol) * news_vol[i]
            volume = max(1, round(dv / close))
            dvs.append(volume * close)
            price_rows.append([f"{a['ticker']}-{d.isoformat()}", a['ticker'], d.isoformat(), open_, high, low, close, close,
                               volume, round(volume * close, 2), tr])
            prev = close
        dvs.sort()
        medians[a['ticker']] = round(dvs[len(dvs) // 2], 2)

    ranks = {t: i for i, t in enumerate(sorted(medians, key=lambda t: -medians[t]), 1)}
    for a in roster:
        asset_rows.append([a['ticker'], a['company_name'], a['sic_code'], a['sector'], a['industry'], a['exchange'],
                           a['profile'], days[0].isoformat(), days[-1].isoformat(), len(days), medians[a['ticker']],
                           ranks[a['ticker']], 'true'])
    pairs = []
    for x in roster:
        for y in roster:
            if x['ticker'] != y['ticker'] and x['sic_code'] == y['sic_code']:
                pairs.append([f"{x['ticker']}>{y['ticker']}", x['ticker'], y['ticker'], 'declared_peer', ranks[y['ticker']]])

    write_csv('assets.csv', ['asset_id', 'company_name', 'sic_code', 'sector', 'industry', 'exchange', 'profile',
                             'first_session', 'last_session', 'sessions', 'median_dollar_volume', 'liquidity_rank',
                             'is_synthetic'], asset_rows)
    write_csv('daily_prices.csv', ['price_id', 'asset_id', 'trading_date', 'open', 'high', 'low', 'close',
                                   'adjusted_close', 'volume', 'dollar_volume', 'total_return_1d'], price_rows)
    write_csv('asset_relationships.csv', ['relationship_id', 'source_asset_id', 'target_asset_id', 'relationship_type',
                                          'peer_rank'], pairs)
    write_csv('company_news.csv', ['news_id', 'primary_asset_id', 'published_at', 'source_name', 'headline',
                                   'event_type', 'sentiment_label'],
              [[n['news_id'], by_slot[n['slot']]['ticker'], n['at'].strftime('%Y-%m-%dT%H:%M:%SZ'), 'Synthetic Newswire',
                n['headline'], n['event_type'], n['sentiment_label']] for n in news])
    (KEY_DIR / 'planted_news_ids.json').write_text(json.dumps([n['news_id'] for n in news if n['is_story']]) + '\n')
    write_csv('trading_sessions.csv', ['session_id', 'trading_date', 'close_at', 'symbols'],
              [[f'S{d.isoformat()}', d.isoformat(), f'{d.isoformat()}T{CLOSE_UTC:%H:%M:%S}Z', len(roster)] for d in days])
    print(f'{len(roster)} issuers, {len(days)} sessions, {len(price_rows)} price rows, {len(news)} news items, {len(pairs)} peer links')


if __name__ == '__main__':
    if len(sys.argv) > 1:  # write tables and planted ids to another directory instead
        DATA = KEY_DIR = Path(sys.argv[1])
    main()
