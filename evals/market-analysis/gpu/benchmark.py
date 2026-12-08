#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time the market analytics tools on one engine, warm and in-process, the way an agent session would reuse them.

  python3.12 evals/market-analysis/gpu/benchmark.py DATA_DIR OUT.json --engine cpu|gpu [--repeats 5]

Loads the tables once (timed), then runs four fixed analysis tools (market_analytics/, adapted from the Knowledge Foundation
market demo: a market scan, news-versus-returns, a PCA anomaly scan and PageRank, the analyses Questions 2 to 4 ask for)
over every issuer, `--repeats` times each.
The first call is reported apart (it carries GPU kernel compilation); the rest give the warm median. Each tool's last
payload is saved so compare.py can check the two engines agree. On the GPU the RAPIDS accelerators are installed before
pandas is imported, as the example's utilities/accelerate.py does.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # market_analytics/: the fixed workload this study times

CALLS = {
    'market_scan': {'universe_id': 'all', 'end': '2026-08-31T21:00:00Z', 'sessions': 20, 'metrics': ['return', 'volatility'], 'limit': 50},
    'analyze_news_price_relationship': {'published_from': '2026-08-17T00:00:00Z', 'published_to': '2026-08-24T23:59:59Z',
                                        'universe_id': 'all', 'return_horizon_sessions': 5},
    'market_anomaly_scan': {'universe_id': 'all', 'training_start': '2026-01-02T00:00:00Z', 'training_end': '2026-06-30T21:00:00Z',
                            'scoring_start': '2026-07-01T00:00:00Z', 'scoring_end': '2026-08-31T21:00:00Z', 'limit': 10},
    'analyze_market_relationships': {'top_k': 10},
}
DATES = {'end', 'published_from', 'published_to', 'training_start', 'training_end', 'scoring_start', 'scoring_end'}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('data', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--engine', choices=['cpu', 'gpu'], required=True)
    ap.add_argument('--repeats', type=int, default=5)
    a = ap.parse_args()

    from market_analytics.engine import gpu_status, install_gpu_accelerators

    status = gpu_status()
    if a.engine == 'gpu':
        if not status['gpu_usable']:
            sys.exit('no usable GPU stack: ' + json.dumps(status))
        install_gpu_accelerators()
    os.environ['MARKET_ANALYTICS_ENGINE'] = a.engine

    from datetime import datetime

    from market_analytics.data import MarketData, Pack
    from market_analytics.tools import run

    started = time.perf_counter()
    data = MarketData.load(Pack.load(a.data))
    load_s = time.perf_counter() - started
    rows = len(data.prices)
    results = {}
    for name, arguments in CALLS.items():
        args = {k: (datetime.fromisoformat(v) if k in DATES else v) for k, v in arguments.items()}
        times, last = [], None
        for _ in range(a.repeats):
            t = time.perf_counter()
            last = run(data, name, dict(args))
            times.append((time.perf_counter() - t) * 1000)
            if last['status'] == 'failed':
                break
        results[name] = {'status': last['status'], 'engine': last.get('engine'), 'error': last.get('error'),
                         'first_ms': round(times[0], 2), 'warm_median_ms': round(statistics.median(times[1:]), 2) if len(times) > 1 else None,
                         'warm_ms': [round(x, 2) for x in times[1:]], 'payload': last.get('payload')}
        print(f"{a.engine} {name}: {last['status']} first {times[0]:.1f} ms, warm median {results[name]['warm_median_ms']} ms", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({'engine': a.engine, 'data': str(a.data), 'price_rows': rows, 'issuers': len(data.universes['all']),
                                 'load_s': round(load_s, 2), 'repeats': a.repeats, 'environment': status, 'tools': results},
                                indent=1, default=str) + '\n')


if __name__ == '__main__':
    main()
