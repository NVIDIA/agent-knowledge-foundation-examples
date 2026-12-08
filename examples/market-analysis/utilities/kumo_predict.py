#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank the 12 most liquid issuers by the probability of a positive five-session return, with NVIDIA Kumo (Question 5).

  python3 utilities/kumo_predict.py --output receipts/q5-kumo.json

Builds Kumo's relational graph from data/*.csv as it stood at the 2026-08-24 close (nothing later enters any table), then
asks Kumo Relational whether each issuer's return over the next five sessions is positive (PQL below) through the official `kumo-relational-client` package. The service is
the hosted NVIDIA API Catalog model `nvidia/kumo-relational` (see `kumo` in models.json), authenticated with the same
NVIDIA_API_KEY as every other call. The hosted route differs from the path the client expects, so a loopback adapter on
127.0.0.1 translates `/v1/predictions` to the hosted path and adds the key. Requires Python 3.12, pandas and
`kumo-relational-client[relational]` (never the [explain] extra, which sends cell values to a third-party LLM).
The receipt lists the tables' row counts and latest dates, the PQL, the package version and the probabilities. A failed
call is reported and nothing is faked: answer Question 5 as blocked. The graph holds the issuers, their prices (with a
daily log return) and their news, each only up to the anchor; Kumo learns the target from the price history itself.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
MODELS = json.loads((HERE.parent / 'models.json').read_text())
ANCHOR = '2026-08-24T21:00:00+00:00'
ANCHOR_DATE = '2026-08-24'
HORIZON_SESSIONS = 5
# Positive return over the five sessions after the anchor close: the sum of daily log returns over the next 7 calendar days
# (from the Monday 2026-08-24 close: the closes of 08-25 to 08-31, five sessions) is above zero, which is the same as a
# positive compound return. Training windows near a market holiday hold four sessions instead.
PQL = 'PREDICT SUM(price_events.log_return_1d, 0, 7, days) > 0 FOR EACH asset_entities.asset_id'
TABLES = {'asset_entities': {'primary_key': 'asset_id'},
          'price_events': {'primary_key': 'price_id', 'time_column': 'observed_at', 'links_to_entity': 'asset_id'},
          'news_events': {'primary_key': 'news_id', 'time_column': 'published_at', 'links_to_entity': 'asset_id'}}


def build_frames():
    """The three tables Kumo sees, as of the anchor (nothing later enters any of them)."""
    import numpy as np
    import pandas as pd

    assets = pd.read_csv(DATA / 'assets.csv')
    prices = pd.read_csv(DATA / 'daily_prices.csv', parse_dates=['trading_date'])
    news = pd.read_csv(DATA / 'company_news.csv', parse_dates=['published_at'])
    anchor = pd.Timestamp(ANCHOR)
    entities = assets[(assets['liquidity_rank'] <= 12) & (assets['first_session'] <= ANCHOR_DATE)
                      & (assets['last_session'] >= ANCHOR_DATE)][['asset_id', 'company_name', 'sector', 'industry', 'exchange']]
    prices = prices[prices['asset_id'].isin(entities['asset_id'])].sort_values(['asset_id', 'trading_date'], ignore_index=True)
    close = pd.Timedelta(hours=21)
    previous = prices.groupby('asset_id')['adjusted_close'].shift(1)
    prices['log_return_1d'] = np.log(prices['adjusted_close'] / previous).fillna(0.0)  # from the previous close only
    price_events = prices[prices['trading_date'] <= ANCHOR_DATE].assign(
        observed_at=lambda f: (f['trading_date'] + close).dt.tz_localize('UTC'))[
        ['price_id', 'asset_id', 'observed_at', 'adjusted_close', 'volume', 'total_return_1d', 'log_return_1d']]
    news = news[news['primary_asset_id'].isin(entities['asset_id']) & (news['published_at'] <= anchor)]
    news_events = news.rename(columns={'primary_asset_id': 'asset_id'})[
        ['news_id', 'asset_id', 'published_at', 'event_type', 'sentiment_label']]
    return {'asset_entities': entities.reset_index(drop=True), 'price_events': price_events.reset_index(drop=True),
            'news_events': news_events.reset_index(drop=True)}


def fingerprint(frames):
    digest = hashlib.sha256()
    for name in sorted(frames):
        digest.update(name.encode() + frames[name].to_csv(index=False).encode())
    return digest.hexdigest()


class _Handler(BaseHTTPRequestHandler):
    """Translate the client's deployment-local Universal TFM routes to the API Catalog route."""

    def log_message(self, *args):
        return

    def _send(self, status, body, content_type='application/json'):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/v1/health/ready':
            self._send(200, b'{"status": "ready"}')  # synthetic: not evidence that the hosted service is ready
        elif self.path == '/v1/models':
            self._send(200, b'{"data": [{"id": "kumo-relational"}]}')
        else:
            self._send(404, b'{"detail": "unsupported loopback route"}')

    def do_POST(self):
        length = int(self.headers.get('Content-Length', '0'))
        if self.path != '/v1/predictions' or not 0 < length <= self.server.max_bytes:
            self._send(404 if self.path != '/v1/predictions' else 413, b'{"detail": "unsupported or oversized request"}')
            return
        try:  # kumo-relational-client 1.0.2 fills inference.inference_config, which the hosted model rejects (HTTP 400)
            body = json.loads(self.rfile.read(length))
            body.get('inference', {}).pop('inference_config', None)
        except (ValueError, AttributeError):
            self._send(400, b'{"detail": "the request body is not a JSON object"}')
            return
        request = urllib.request.Request(self.server.hosted_url + '/predictions', json.dumps(body).encode(), method='POST',
                                         headers={'Authorization': f'Bearer {self.server.api_key}', 'Accept': 'application/json',
                                                  'Content-Type': 'application/json'})
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.server.timeout) as response:
                body, status, kind = response.read(), response.status, response.headers.get('Content-Type', 'application/json')
        except urllib.error.HTTPError as error:
            body, status, kind = error.read(), error.code, error.headers.get('Content-Type', 'application/json')
        except (urllib.error.URLError, OSError):
            self.server.calls.append({'status': 502})
            self._send(502, b'{"detail": "hosted Kumo transport failure"}')
            return
        self.server.calls.append({'status': status, 'seconds': round(time.monotonic() - started, 3)})
        self._send(status, body, kind)


class HostedRouteAdapter:
    """Loopback adapter for the API Catalog path and Bearer authentication; the key never leaves this process."""

    def __init__(self, api_key, hosted_url, timeout=300, max_bytes=64 * 1024 * 1024):
        parsed = urlparse(hosted_url)
        if parsed.scheme not in ('https', 'http') or not parsed.hostname:
            raise ValueError('The hosted Kumo URL must be absolute')
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
        self.server.daemon_threads = True
        self.server.api_key, self.server.hosted_url = api_key, hosted_url.rstrip('/')
        self.server.timeout, self.server.max_bytes, self.server.calls = timeout, max_bytes, []

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server.server_port}'

    @property
    def calls(self):
        return self.server.calls

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def predict(frames):
    import importlib.metadata

    import pandas as pd
    from kumo_relational_client import RelationalClient, relational

    graph = relational.Graph.from_data(frames, edges=[], verbose=False)
    for name, table in TABLES.items():
        graph[name].primary_key = table['primary_key']
        if 'time_column' in table:
            graph[name].time_column = table['time_column']
        if 'links_to_entity' in table:
            graph.link(name, table['links_to_entity'], 'asset_entities')
    ids = sorted(frames['asset_entities']['asset_id'])
    kumo = MODELS['kumo']
    started = time.monotonic()
    key = os.environ.get('NVIDIA_API_KEY')
    if not key:
        raise RuntimeError('Set NVIDIA_API_KEY (a build.nvidia.com key)')
    os.environ['KUMO_RELATIONAL_DISABLE_SESSIONS'] = '1'  # the API Catalog serves one-shot predictions only
    service, endpoint = 'nvidia-api-catalog', kumo['endpoint']
    adapter = HostedRouteAdapter(key, kumo['endpoint'])
    client_args = {'url': None}
    with adapter as route:
        client_args['url'] = route.url
        with RelationalClient(timeout=kumo.get('timeout_seconds', 300), max_retries=0, **client_args) as client:
            frame = client.relational(graph).predict(PQL, ids, anchor_time=pd.Timestamp(ANCHOR), run_mode='fast',
                                                     num_retries=0, verbose=False)
        calls = list(route.calls)
    rows = [{'asset_id': str(a), 'probability': float(p)} for a, p in zip(frame['ENTITY'], frame['TRUE_PROB'], strict=True)]
    return {'tool': 'kumo_relational', 'service': service, 'endpoint': endpoint, 'model': kumo['model'],
            'package_version': importlib.metadata.version('kumo-relational-client'), 'pql': PQL, 'anchor': ANCHOR,
            'horizon_sessions': HORIZON_SESSIONS, 'population': ids,
            'graph': {name: {'rows': len(f), 'latest': str(max(f[TABLES[name].get('time_column', 'asset_id')]))
                             if 'time_column' in TABLES[name] else None} for name, f in frames.items()},
            'graph_fingerprint': fingerprint(frames), 'http_calls': calls, 'elapsed_seconds': round(time.monotonic() - started, 2),
            'predictions': sorted(rows, key=lambda r: -r['probability'])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--frames-only', action='store_true', help='build the graph tables and print their sizes; no network')
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Use a fresh output path')
    frames = build_frames()
    if args.frames_only:
        print(json.dumps({name: len(f) for name, f in frames.items()}))
        return 0
    try:
        result = predict(frames)
    except Exception as exc:
        ap.exit(1, f'Kumo prediction not recorded: {type(exc).__name__}: {exc}; no fallback. Report Question 5 as blocked.\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
