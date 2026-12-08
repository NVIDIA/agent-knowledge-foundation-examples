#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turn the market-analysis and provider-billing GPU benchmark outputs into rows for uplift_stats.py.

  python3 evals/shared/benchmark_rows.py market CPU.json GPU.json --seed 7 >> rows.jsonl
  python3 evals/shared/benchmark_rows.py provider RUN1.json [RUN2.json ...] --seed 7 >> rows.jsonl

market: evals/market-analysis/gpu/benchmark.py writes one file per engine; each warm repeat becomes one run, with one
row per tool (metric "<tool>_ms@<issuers>") and their sum ("pipeline_ms@<issuers>").
provider: evals/provider-billing-integrity/gpu_benchmark.py times each size once on both engines; give one file per
invocation and each becomes one run (metrics "scan_s@<providers>" and "related_s@<providers>").
The supply-chain benchmark writes its rows itself (--rows). Standard library only.
"""
import argparse
import json
import sys
from pathlib import Path


def market(paths, seed):
    for path in paths:
        r = json.loads(Path(path).read_text())
        scale = r['issuers']
        tools = {name: t['warm_ms'] for name, t in r['tools'].items() if t.get('status') != 'failed'}
        for i in range(min((len(v) for v in tools.values()), default=0)):
            base = {'arm': r['engine'], 'seed': seed, 'run': i}
            for name, warm in tools.items():
                yield {**base, 'metric': f'{name}_ms@{scale}', 'value': warm[i]}
            yield {**base, 'metric': f'pipeline_ms@{scale}', 'value': round(sum(w[i] for w in tools.values()), 2)}


def provider(paths, seed):
    for run, path in enumerate(paths):
        for size in json.loads(Path(path).read_text())['runs']:
            for stage in ('scan', 'related'):
                for engine in ('cpu', 'gpu'):
                    yield {'arm': engine, 'seed': seed, 'run': run, 'metric': f"{stage}_s@{size['providers']}",
                           'value': size[stage][f'{engine}_seconds']}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=['market', 'provider'])
    ap.add_argument('files', nargs='+', type=Path)
    ap.add_argument('--seed', required=True, help='the seed of the data the benchmark ran on')
    a = ap.parse_args()
    for row in (market if a.kind == 'market' else provider)(a.files, a.seed):
        sys.stdout.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
