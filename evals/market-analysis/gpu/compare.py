#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Combine CPU and GPU benchmark files into one result: timings, speedups, and whether the two engines agree.

  python3 evals/market-analysis/gpu/compare.py OUT.json CPU.json GPU.json [CPU.json GPU.json ...]

Pairs are given per scale. A speedup counts only when the payloads agree within tolerance: market_scan's ranking (its top
50) with values within a relative 1e-6, the same news summaries, the anomaly top ten with at most one row different and
scores within 1e-3, and the same top five central issuers and strongest pairs.
"""
import json
import re
import sys
from pathlib import Path


def close(a, b, rel=1e-6, floor=1e-9):
    return a is None and b is None or (isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= max(rel * abs(b), floor))


def agree(name, cpu, gpu):
    if name == 'market_scan':
        c, g = cpu['observations'], gpu['observations']
        return [o['asset_id'] for o in c] == [o['asset_id'] for o in g] and all(
            close(x['values'][m], y['values'][m]) for x, y in zip(c, g) for m in x['values'])
    if name == 'analyze_news_price_relationship':
        c, g = cpu['summaries'], gpu['summaries']
        return [(s['sentiment_label'], s['event_count']) for s in c] == [(s['sentiment_label'], s['event_count']) for s in g] and all(
            close(x['mean_forward_return'], y['mean_forward_return']) for x, y in zip(c, g))
    if name == 'market_anomaly_scan':
        key = lambda o: (o['asset_id'], o['timestamp'])
        c, g = {key(o): o['anomaly_score'] for o in cpu['observations']}, {key(o): o['anomaly_score'] for o in gpu['observations']}
        return len(set(c) & set(g)) >= len(c) - 1 and all(close(c[k], g[k], rel=1e-3) for k in set(c) & set(g))
    if name == 'analyze_market_relationships':
        pair = lambda e: tuple(sorted((e['source_asset_id'], e['target_asset_id'])))
        return ([a['asset_id'] for a in cpu['central_assets'][:5]] == [a['asset_id'] for a in gpu['central_assets'][:5]]
                and {pair(e) for e in cpu['strongest_edges']} == {pair(e) for e in gpu['strongest_edges']})
    return False


def main():
    out, files = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    scales = []
    for cpu_file, gpu_file in zip(files[::2], files[1::2]):
        cpu, gpu = json.loads(cpu_file.read_text()), json.loads(gpu_file.read_text())
        tools = {}
        for name, c in cpu['tools'].items():
            g = gpu['tools'][name]
            ok = c['status'] == g['status'] == 'succeeded' and agree(name, c['payload'], g['payload'])
            tools[name] = {'cpu_warm_ms': c['warm_median_ms'], 'gpu_warm_ms': g['warm_median_ms'],
                           'gpu_first_ms': g['first_ms'], 'cpu_first_ms': c['first_ms'], 'results_agree': ok,
                           'warm_speedup': round(c['warm_median_ms'] / g['warm_median_ms'], 2) if ok and g['warm_median_ms'] else None,
                           'gpu_engine': g['engine']}
        scales.append({'issuers': cpu['issuers'], 'price_rows': cpu['price_rows'], 'repeats': cpu['repeats'],
                       'load_s': {'cpu': cpu['load_s'], 'gpu': gpu['load_s']}, 'tools': tools})
        print(f"{cpu['issuers']:>7} issuers, {cpu['price_rows']:>10,} rows | load cpu {cpu['load_s']}s gpu {gpu['load_s']}s")
        for name, t in tools.items():
            print(f"    {name:34s} cpu {t['cpu_warm_ms']:>9} ms  gpu {t['gpu_warm_ms']:>9} ms  speedup {t['warm_speedup']}  agree {t['results_agree']}")
    gpu_name = re.sub(r'\s*\(UUID: [^)]*\)', '', json.loads(files[1].read_text())['environment'].get('gpu_detail') or '')
    out.write_text(json.dumps({'study': 'gpu acceleration', 'gpu': gpu_name, 'scales': scales}, indent=1) + '\n')


if __name__ == '__main__':
    main()
