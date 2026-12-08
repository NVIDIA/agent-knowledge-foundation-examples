# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cyber exposure triage, GPU benchmark slice: the CPU stages against the truth, the CLI in CPU-only mode, the refusals."""
import importlib.util
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples/cyber-exposure-triage'
BENCHMARK = ROOT / 'evals/cyber-exposure-triage/gpu_benchmark.py'
PROBE = EXAMPLE / 'utilities/gpu_probe.py'
HAS_GPU_STACK = all(importlib.util.find_spec(m) is not None for m in ('cudf', 'nx_cugraph'))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='session')
def small(tmp_path_factory):
    root = tmp_path_factory.mktemp('bench')
    out = root / 'cy-7'
    result = subprocess.run([sys.executable, str(EXAMPLE / 'generate_data.py'), '--preset', 'small', '--seed', '7', '--out', str(out)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return out, json.loads((root / 'cy-7-truth' / 'truth.json').read_text())


@pytest.fixture(scope='session')
def bench():
    return load_module('cyber_gpu_benchmark', BENCHMARK)


@pytest.fixture(scope='session')
def cpu_pass(bench, small):
    out, _ = small
    libs = bench.load_libs('pandas')
    ctx = bench.prepare(out)
    results, seconds, obs = bench.run_pass(libs, ctx)
    return ctx, results, seconds, obs


def test_cpu_stages_match_truth(cpu_pass, small):
    _, truth = small
    ctx, results, seconds, obs = cpu_pass
    derived = truth['derived']
    assert results['exploit_attempt_assets'] == derived['exploit-attempts']
    assert results['hvas_reachable'] == derived['hvas_reachable_from_internet']
    assert results['chokepoint'] == derived['chokepoint']
    assert [r for _, r in results['chokepoint_scores']] == [r for _, r in derived['chokepoint_scores']]
    assert results['hva_count'] == len(derived['hva_assets'])
    assert ctx.scanner_ips == sorted(truth['roles']['decoys']['authorized_scanner_ips'])
    assert set(seconds) == set(bench_stages()) and all(v >= 0 for v in seconds.values())
    assert len(ctx.days) == 30 and obs['string_dtype'] == 'category'


def bench_stages():
    return ('read', 'attribute', 'match', 'aggregate', 'graph')


def test_scanner_traffic_is_excluded(bench, cpu_pass, small):
    """With the scanner IPs not excluded the sweeps add every web host with an open web CVE finding: a superset."""
    out, truth = small
    ctx, results, _, _ = cpu_pass
    libs = bench.load_libs('pandas')
    unguarded = bench.prepare(out, scanner_ips=['0.0.0.0'])
    naive, _, _ = bench.run_pass(libs, unguarded)
    naive_set, gold = set(naive['exploit_attempt_assets']), set(results['exploit_attempt_assets'])
    assert naive_set > gold  # the only difference between the runs is the scanner exclusion, so every extra is swept traffic
    assert gold == set(truth['derived']['exploit-attempts'])


def test_case_insensitive_rewrite_matches_like_the_flag(bench, small):
    out, _ = small
    catalog = json.loads((out / 'data/public/cve-catalog.json').read_text())
    rng = random.Random(7)
    seen = 0
    for cve in catalog['cves']:
        for ind in cve['indicators']:
            if ind['kind'] not in ('url_path', 'query', 'user_agent', 'header'):
                continue
            rewritten = bench.case_insensitive(ind['regex'])
            assert '(?i)' not in rewritten
            for sample in ind['samples']:
                shuffled = ''.join(c.upper() if rng.random() < 0.5 else c.lower() for c in sample)
                for text in (sample, shuffled):
                    assert bool(re.search(rewritten, text)) == bool(re.search(ind['regex'], text)), (ind['regex'], text)
                seen += 1
    assert seen >= 10
    assert bench.case_insensitive(r'(?i)a\x2eb[cd]') == r'[aA]\x2e[bB][cCdD]'
    assert bench.case_insensitive(r'/plain/\.\./') == r'/plain/\.\./'


def test_cli_cpu_only_writes_result_and_rows(small, tmp_path):
    out, truth = small
    result_path, rows_path = tmp_path / 'result.json', tmp_path / 'rows.jsonl'
    proc = subprocess.run([sys.executable, str(BENCHMARK), str(out), '--cpu-only', '--repeats', '2', '--days', '3',
                           '--output', str(result_path), '--rows', str(rows_path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads(result_path.read_text())
    assert result['note'] == 'cpu sizing, not a GPU result'
    assert result['preset'] == 'small' and result['seed'] == 7 and result['days'] == 3 and result['repeats'] == 2
    assert result['engines']['gpu'] is None and result['parity']['equal'] is None
    backend = result['engines']['pandas']['backend']
    assert any(b.startswith('pandas ') and b.endswith('CPU control for cuDF') for b in backend)
    assert any(b.startswith('networkx ') and b.endswith('CPU control for nx-cugraph') for b in backend)
    for name in (*bench_stages(), 'pipeline'):
        stage = result['stages'][name]
        assert len(stage['cpu_s']) == 2 and stage['gpu_s'] is None and stage['speedup'] is None and stage['median_cpu_s'] >= 0
    assert result['results']['hvas_reachable'] == truth['derived']['hvas_reachable_from_internet']
    assert result['results']['chokepoint'] == truth['derived']['chokepoint']
    assert set(result['results']['exploit_attempt_assets']) <= set(truth['derived']['exploit-attempts'])
    stats = load_module('uplift_stats', ROOT / 'evals/shared/uplift_stats.py')
    rows = stats.load_rows([rows_path])
    assert {r['arm'] for r in rows} == {'cpu'}
    assert {r['seed'] for r in rows} == {7} and {r['run'] for r in rows} == {0, 1}
    assert {r['metric'] for r in rows} == {f'{s}_s' for s in bench_stages()} | {'pipeline_s'}
    assert len(rows) == 2 * (len(bench_stages()) + 1)
    assert all(isinstance(r['value'], float) and r['value'] >= 0 for r in rows)


@pytest.mark.skipif(HAS_GPU_STACK, reason='a GPU stack is installed; the refusal path does not apply')
def test_cli_without_gpu_stack_exits_1(small, tmp_path):
    out, _ = small
    result_path = tmp_path / 'result.json'
    proc = subprocess.run([sys.executable, str(BENCHMARK), str(out), '--repeats', '1', '--days', '1', '--output', str(result_path)],
                          capture_output=True, text=True)
    assert proc.returncode == 1
    assert 'No CPU numbers are reported as GPU' in proc.stderr
    assert not result_path.exists()


@pytest.mark.skipif(importlib.util.find_spec('cudf') is not None, reason='cudf is installed; the blocked path does not apply')
def test_gpu_probe_without_cudf_is_blocked(tmp_path):
    receipt = tmp_path / 'gpu-probe.json'
    proc = subprocess.run([sys.executable, str(PROBE), '--output', str(receipt)], capture_output=True, text=True)
    assert proc.returncode == 1
    assert 'blocked' in proc.stderr
    assert not receipt.exists()


SAMPLE = ROOT / 'evals/cyber-exposure-triage/spike/gpu_sample.py'


def test_gpu_sample_script_agrees_with_benchmark_stages(small, bench):
    """The agent-style sample the probe profiles (I-RT-3) computes, in plain pandas, what the benchmark's read, attribute,
    match and aggregate stages compute for one day: attributed rows, hits per CVE without scanner traffic, assets hit."""
    out, _ = small
    day = 'day=2026-10-27'
    proc = subprocess.run([sys.executable, str(SAMPLE), str(out), '--day', day], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    L = bench.load_libs('cpu')
    ctx = bench.prepare(out)
    leases = bench.load_leases(L, ctx)
    http, _auth = bench.read_day(L, ctx, day)
    http = bench.attribute(L, http, leases, 'dst_endpoint_ip')
    hits = bench.match(L, http, ctx.indicators)
    parts, _counts = bench.aggregate_day(L, http, http, hits, ctx.scanner_ips)  # auth only feeds the event counts, unused here
    agg = L.pd.concat(parts).groupby('cve_id')['hits'].sum()
    assert summary['day'] == day and summary['http_rows'] > 0
    assert summary['attributed_rows'] == len(http)
    assert summary['scanner_ips'] == ctx.scanner_ips
    assert summary['hits_per_cve'] == {k: int(v) for k, v in agg.items()}
    assert summary['assets_with_hits'] == L.pd.concat(parts)['asset_id'].nunique()
    assert summary['cves_with_hits'] >= 1  # the day was chosen because the planted traffic lands on it
    assert summary['pandas_module'].startswith('pandas')  # no cudf on this machine: the plain engine ran


def test_parity_tolerates_single_precision_betweenness(bench):
    base = {'exploit_attempt_assets': ['AS-1'], 'hvas_reachable': 3, 'chokepoint': 'FW-0001', 'hit_pairs': 2, 'hit_rows': 9,
            'open_pairs': 5, 'http_events_attributed': 100, 'auth_events_attributed': 10, 'betweenness': {'A': 1 / 24, 'B': 0.0}}
    cpu = {'results': base}
    f32 = {**base, 'betweenness': {'A': float(__import__('numpy').float32(1 / 24)), 'B': 0.0}}
    par = bench.parity(cpu, {'results': f32})
    assert par['equal'] and 0 < par['betweenness_max_abs_diff'] < 1e-8
    par = bench.parity(cpu, {'results': {**base, 'betweenness': {'A': 1 / 24 + 1e-4, 'B': 0.0}}})
    assert not par['equal'] and par['checks']['betweenness_within_1e-06'] is False
    par = bench.parity(cpu, {'results': {**base, 'betweenness': {'A': 1 / 24}}})
    assert not par['equal'] and par['betweenness_max_abs_diff'] is None
