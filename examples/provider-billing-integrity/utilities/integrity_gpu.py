#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional GPU path: cuDF prep and cuGraph entity links, checked against the CPU tools.

  python3 utilities/integrity_gpu.py scan [--as-of 2026-06-30] [--top 10]
  python3 utilities/integrity_gpu.py related P001 [--as-of 2026-06-30]
  python3 utilities/integrity_gpu.py parity --output receipts/gpu-parity.json [--as-of 2026-06-30]

scan     the rule baseline of integrity_tool.py computed with cuDF (filter, groupby, peer medians on the device).
related  the related-entity cluster as connected components of the provider-to-attribute graph (provider nodes joined to
         address, bank-account and owner nodes) with cuGraph through the nx-cugraph backend, plus the attribute nodes
         with the highest betweenness centrality in the cluster: the hub entities that hold it together.
parity   runs both paths and the CPU path, checks that the rankings, scores and clusters agree, and records timings.
Needs Python 3.12, an NVIDIA GPU and RAPIDS 26.06 (utilities/requirements-gpu.txt). There is no fallback: without a GPU or
RAPIDS the command fails, and integrity_tool.py remains the CPU path. At 80 providers and 5,800 claims the GPU is not
faster; this proves the same answers on the device and shows the code that scales to millions of claims.
"""
import argparse
import ctypes
import glob
import json
import os
import site
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / 'data'
VISITS = ['99213', '99214', '99215']
LINKS = ['address_id', 'bank_account_id', 'owner_id']


def preload_rapids():
    """Load the RAPIDS and CUDA runtime libraries from pip wheels so cuGraph can find them. A no-op for conda installs."""
    roots = [p for p in site.getsitepackages() if os.path.isdir(os.path.join(p, 'nvidia'))]
    for root in roots:
        for pattern in ('nvidia/*/lib/libnvJitLink.so*', 'nvidia/*/lib/libnvrtc.so*', 'nvidia/*/lib/libcublas*.so*',
                        'nvidia/*/lib/libcusparse.so*', 'nvidia/*/lib/libcusolver.so*', 'nvidia/*/lib/libcurand.so*',
                        'nvidia/*/lib/libcufft.so*'):
            for path in sorted(glob.glob(os.path.join(root, pattern))):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
        for name in ('rapids_logger/lib64/librapids_logger.so', 'librmm/lib64/librmm.so', 'libraft/lib64/libraft.so',
                     'libcuvs/lib64/libcuvs.so', 'libcugraph/lib64/libcugraph_common.so', 'libcugraph/lib64/libcugraph.so'):
            path = os.path.join(root, name)
            if os.path.exists(path):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def scan_gpu(as_of, top):
    import cudf

    providers = cudf.read_csv(DATA / 'providers.csv')
    claims = cudf.read_csv(DATA / 'claims.csv', dtype={'procedure_code': 'str'})
    claims = claims[claims['claim_date'] <= as_of]
    visits = claims[claims['procedure_code'].isin(VISITS)]
    visits['top'] = (visits['procedure_code'] == '99215').astype('float64')
    share = visits.groupby('provider_id')['top'].mean().rename('top_level_share').reset_index()
    volume = claims.groupby('provider_id').size().rename('claims').reset_index()
    frame = providers[['provider_id', 'specialty']].merge(share, how='left', on='provider_id').merge(volume, how='left', on='provider_id')
    frame['top_level_share'] = frame['top_level_share'].fillna(0.0)
    frame['claims'] = frame['claims'].fillna(0).astype('float64')
    frame['peer_volume_ratio'] = frame['claims'] / frame.groupby('specialty')['claims'].transform('median')
    frame['score'] = frame['top_level_share'] * 0.7 + (frame['peer_volume_ratio'].clip(upper=5) / 5) * 0.3
    rows = frame.sort_values(['score', 'provider_id'], ascending=[False, True]).head(top).to_pandas()
    return [{'provider_id': r.provider_id, 'specialty': r.specialty, 'claims': int(r.claims),
             'top_level_share': round(r.top_level_share, 3), 'peer_volume_ratio': round(r.peer_volume_ratio, 2),
             'score': round(r.score, 4)} for r in rows.itertuples()]


def related_gpu(provider, as_of, hubs=3):
    import cudf
    import networkx as nx

    providers = cudf.read_csv(DATA / 'providers.csv')
    providers = providers[providers['enrolled_date'] <= as_of].to_pandas()
    edges = [(row.provider_id, f'{column}:{getattr(row, column)}') for row in providers.itertuples() for column in LINKS]
    graph = nx.Graph(edges)
    comps = [c for c in nx.connected_components(graph, backend='cugraph') if provider in c]
    if not comps:
        raise SystemExit(f'unknown provider {provider}')
    component = comps[0]
    cluster = sorted(n for n in component if not any(n.startswith(f'{c}:') for c in LINKS))
    sub = graph.subgraph(component)
    centrality = nx.betweenness_centrality(sub, backend='cugraph') if len(component) > 2 else {}
    shared = sorted(n for n in component if any(n.startswith(f'{c}:') for c in LINKS) and graph.degree(n) > 1)
    ranked = sorted(((n, c) for n, c in centrality.items() if n in shared), key=lambda x: (-x[1], x[0]))[:hubs]
    return {'provider': provider, 'cluster': cluster, 'size': len(cluster), 'shared_entities': shared,
            'hub_entities': [{'entity': n, 'betweenness': round(float(c), 4)} for n, c in ranked]}


def timed(fn, *args):
    started = time.perf_counter()
    out = fn(*args)
    return out, round(time.perf_counter() - started, 3)


def parity(as_of, output):
    import integrity_tool as cpu

    top = 80
    cpu_scan, cpu_scan_s = timed(cpu.scan, as_of, top)
    gpu_scan_, _ = timed(scan_gpu, as_of, 1)  # warm up CUDA context and kernels
    gpu_scan, gpu_scan_s = timed(scan_gpu, as_of, top)
    cpu_scores, gpu_scores = {r['provider_id']: r['score'] for r in cpu_scan}, {r['provider_id']: r['score'] for r in gpu_scan}
    # Scores must agree for every provider and the top ten must come in the same order; ties further down may order differently.
    scores_match = (cpu_scores.keys() == gpu_scores.keys() and all(abs(cpu_scores[k] - gpu_scores[k]) < 1e-3 for k in cpu_scores)
                    and [r['provider_id'] for r in cpu_scan[:10]] == [r['provider_id'] for r in gpu_scan[:10]])
    cluster_checks = {}
    for pid in ['P001', 'P010', 'P020', 'P030']:
        c, c_s = timed(cpu.related, pid, as_of)
        related_gpu(pid, as_of)  # warm
        g, g_s = timed(related_gpu, pid, as_of)
        cluster_checks[pid] = {'cpu_cluster': c['cluster'], 'gpu_cluster': g['cluster'], 'match': c['cluster'] == g['cluster'],
                               'hub_entities': g['hub_entities'], 'cpu_seconds': c_s, 'gpu_seconds': g_s}
    import cudf
    import networkx
    try:
        import nx_cugraph
        nxc = nx_cugraph.__version__
    except Exception:
        nxc = None
    result = {'as_of': as_of, 'cudf': cudf.__version__, 'nx_cugraph': nxc, 'networkx': networkx.__version__,
              'scan': {'rankings_and_scores_match': scores_match, 'cpu_seconds': cpu_scan_s, 'gpu_seconds': gpu_scan_s,
                       'top_six': [r['provider_id'] for r in gpu_scan[:6]]},
              'clusters': cluster_checks,
              'all_match': scores_match and all(v['match'] for v in cluster_checks.values())}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['scan', 'related', 'parity'])
    ap.add_argument('provider', nargs='?')
    ap.add_argument('--as-of', default='2026-06-30')
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    if a.command == 'related' and not a.provider:
        ap.error('related needs a provider id')
    if a.command == 'parity' and (not a.output or a.output.exists()):
        ap.error('parity needs a fresh --output path')
    preload_rapids()
    try:
        if a.command == 'scan':
            out = scan_gpu(a.as_of, a.top)
        elif a.command == 'related':
            out = related_gpu(a.provider, a.as_of)
        else:
            out = parity(a.as_of, a.output)
    except ImportError as exc:
        ap.exit(1, f'GPU path unavailable: {exc}; use integrity_tool.py for the CPU path. No fallback is applied.\n')
    json.dump(out, sys.stdout, indent=2)
    print()
    return 0 if a.command != 'parity' or out['all_match'] else 1


if __name__ == '__main__':
    sys.exit(main())
