#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time the example's CPU tools against its GPU tools on scaled synthetic data, with a result-equality check.

  python3 evals/provider-billing-integrity/gpu_benchmark.py --providers 10000 100000 --output receipt.json

Needs an environment with pandas and the GPU stack (utilities/requirements-gpu.txt). Builds providers and claims (seed 7; one six-provider
ring per 500 providers) in a temporary directory, points both tools at it, and reports warm in-process seconds for the rule scan and the
related-entity expansion, whether per-provider scores and the cluster agree, and the speedup. The GPU is slower on the committed
80-provider data; this shows where it stops being slower. With no GPU stack it exits 1: no CPU numbers are passed off as GPU ones.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

UTIL = Path(__file__).resolve().parents[2] / 'examples' / 'provider-billing-integrity' / 'utilities'
sys.path.insert(0, str(UTIL))
AS_OF = '2026-06-30'


def make(n, folder, claims_per=10, seed=7):
    rng = np.random.default_rng(seed)
    ids = np.array([f'P{i:07d}' for i in range(n)])
    group = np.arange(n) // 500 * 500  # first provider of each block of 500 anchors a ring of six
    ring = (np.arange(n) % 500) < 6
    shared = np.where(ring, group, np.arange(n))
    providers = pd.DataFrame({'provider_id': ids, 'specialty': rng.choice(['internal_medicine', 'cardiology', 'family_medicine', 'dermatology'], n),
                              'state': 'CA', 'enrolled_date': '2025-01-01', 'address_id': [f'A{i}' for i in np.arange(n)],
                              'bank_account_id': [f'B{i}' for i in shared], 'owner_id': [f'O{i}' for i in shared]})
    k = n * claims_per
    owner = np.repeat(np.arange(n), claims_per)
    top = np.where(ring[owner], 0.8, 0.09)
    code = np.where(rng.random(k) < top, '99215', rng.choice(['99213', '99214', '99212'], k))
    claims = pd.DataFrame({'claim_id': [f'C{i}' for i in range(k)], 'provider_id': ids[owner], 'beneficiary_id': 'M1',
                           'claim_date': pd.to_datetime('2026-01-01') + pd.to_timedelta(rng.integers(0, 180, k), unit='D'),
                           'procedure_code': code, 'paid_usd': rng.uniform(50, 200, k).round(2)})
    claims['claim_date'] = claims['claim_date'].dt.strftime('%Y-%m-%d')
    providers.to_csv(folder / 'providers.csv', index=False)
    claims.to_csv(folder / 'claims.csv', index=False)


def timed(fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    return out, round(time.perf_counter() - start, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--providers', type=int, nargs='+', default=[10000, 100000])
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        ap.error(f'{a.output} exists; choose a fresh path')
    import integrity_gpu as gpu
    import integrity_tool as cpu
    gpu.preload_rapids()
    try:
        import cudf
    except ImportError as exc:
        sys.exit(f'GPU path unavailable: {exc}. No CPU numbers are reported as GPU.')
    rows = []
    for n in a.providers:
        with tempfile.TemporaryDirectory() as tmp:
            make(n, Path(tmp))
            cpu.DATA = gpu.DATA = Path(tmp)
            gpu.scan_gpu(AS_OF, 1)  # warm CUDA and the kernels
            gpu.related_gpu('P0000000', AS_OF)
            c_scan, c_s = timed(cpu.scan, AS_OF, n)
            g_scan, g_s = timed(gpu.scan_gpu, AS_OF, n)
            c_rel, c_rs = timed(cpu.related, 'P0000000', AS_OF)
            g_rel, g_rs = timed(gpu.related_gpu, 'P0000000', AS_OF)
        cs, gs = {r['provider_id']: r['score'] for r in c_scan}, {r['provider_id']: r['score'] for r in g_scan}
        rows.append({'providers': n, 'claims': n * 10,
                     'scan': {'cpu_seconds': c_s, 'gpu_seconds': g_s, 'speedup': round(c_s / g_s, 2) if g_s else None,
                              'scores_match': cs.keys() == gs.keys() and all(abs(cs[k] - gs[k]) < 1e-3 for k in cs)},
                     'related': {'cpu_seconds': c_rs, 'gpu_seconds': g_rs, 'speedup': round(c_rs / g_rs, 2) if g_rs else None,
                                 'cluster_match': c_rel['cluster'] == g_rel['cluster']}})
        print(json.dumps(rows[-1]))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    gpu_name = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True).stdout.splitlines()[:1]
    a.output.write_text(json.dumps({'as_of': AS_OF, 'gpu': gpu_name[0] if gpu_name else None, 'cudf': cudf.__version__, 'runs': rows}, indent=2) + '\n')
    return 0 if all(r['scan']['scores_match'] and r['related']['cluster_match'] for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
