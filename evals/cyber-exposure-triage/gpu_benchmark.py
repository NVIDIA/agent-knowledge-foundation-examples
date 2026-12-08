#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time a fixed exposure-triage workload on pandas/NetworkX and on cudf.pandas/nx-cugraph over generate_data.py output.

  python3.12 evals/cyber-exposure-triage/gpu_benchmark.py OUT --repeats 5 --output result.json [--rows rows.jsonl] [--cpu-only] [--days N]

OUT is a generated directory of any preset (the PRD's `--preset` is the preset OUT was generated with; it is read from
OUT/manifest.json). The workload is independent of any agent and written once in plain pandas and NetworkX, so the same
functions run on both engines:

  read       one day partition of http_activity and authentication at a time (Parquet, dictionary-encoded strings)
  attribute  a time-aware lease join with the semantics of evals/cyber-exposure-triage/reference.py: each event goes to
             the asset whose lease on that IP covers the event time (open end = far future), else to the last holder
             whose lease started before it (retired hosts keep being addressed after their lease ends). It is an
             equi-join on the IP, a range filter and one sort per event id, which runs on the device unchanged.
             pd.merge_asof is not implemented by cuDF and would fall back to the CPU, so it is not used.
  match      every catalog indicator regex (public/cve-catalog.json) with str.contains(regex=True): url_path and query
             indicators against the URL path, user_agent and header indicators against the user agent. A leading (?i)
             is rewritten as letter classes ([aA]) because libcudf's regex engine has no case-insensitive flag and an
             unsupported flag would make the whole call fall back to the CPU.
  aggregate  matches per asset and CVE with the authorized scanners' source IPs (SOP-SEC-017) excluded; event counts
             per asset; then the open findings (state O or F) resolved to assets through hostname, sensor label, cloud
             tag or a time-aware lease join on the IP target at last_seen; the result is the assets that received an
             indicator-matching request for a CVE they have an open finding for.
  graph      the in-force segment graph (first match by ascending priority per segment pair as of the manifest as_of,
             allow gives a directed edge, intra-segment traffic is free, SEG-EXT-1 is the internet) plus segment-to-asset
             membership edges; HVAs (tier T0, status A) reachable from the internet; the chokepoint (the in-force allow
             rule whose removal, with first-match recomputed, leaves the fewest HVAs reachable); betweenness centrality
             of the segment graph.

Engines: `pandas` is the CPU control, labelled "pandas <ver>, CPU control for cuDF" and "networkx <ver>, CPU control
for nx-cugraph". `gpu` runs the same functions in a subprocess of this script that calls cudf.pandas.install() before
pandas is imported, with NX_CUGRAPH_AUTOCONFIG=True in its environment, which is the cudf skill's in-process form of
`python -m cudf.pandas script.py` (chosen over the -m form so the CUDA libraries can be preloaded first, as the
supply-chain benchmark does, and so the parent stays a clean pandas process). pandas reads the Parquet dictionaries as
categoricals and matches on the categories; cuDF reads them as strings and matches every row on the device. The dtype
each engine saw is recorded. One warm-up pass, then --repeats timed passes per engine; the stage seconds of a pass are
summed over the days. Results must agree across engines (asset set, reachable count, chokepoint, aggregate counts, and
betweenness within 1e-6: cuGraph accumulates betweenness in single precision, so a value such as 1/24 differs from
NetworkX's double by about 2e-9, far below the smallest gap between two segments' scores; the largest difference is
recorded) or the exit code is 1. Both engines' results are written so a disagreement can be read from the file. --rows appends {"arm": "cpu"|"gpu", "seed", "run", "metric": "<stage>_s", "value"} and
"pipeline_s" lines for evals/shared/uplift_stats.py. Without the GPU stack the script exits 1 and reports nothing as
GPU, unless --cpu-only, which records the CPU timings alone and labels the file "cpu sizing, not a GPU result".
One day is in memory at a time and only per-asset aggregates are kept, so the large preset fits.
"""
import argparse
import importlib.util
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

STAGES = ('read', 'attribute', 'match', 'aggregate', 'graph')
INTERNET = 'SEG-EXT-1'
OPEN_END = '2200-01-01'
IPV4 = re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b')
SCANNER_SOP = 'SOP-SEC-017'
HTTP_COLUMNS = ['time', 'src_endpoint_ip', 'dst_endpoint_ip', 'http_request_url_path', 'http_request_user_agent']
AUTH_COLUMNS = ['time', 'src_endpoint_ip', 'dst_endpoint_ip']


# ----------------------------------------------------------------------------------------------------------- engines
def install_gpu():
    """cudf.pandas and nx-cugraph; must run before pandas or NetworkX is imported."""
    os.environ.setdefault('NX_CUGRAPH_AUTOCONFIG', 'True')
    try:
        from cuda.pathfinder import load_nvidia_dynamic_lib
        load_nvidia_dynamic_lib('nvrtc')
    except Exception:  # noqa: BLE001  the wheels may already resolve it; cudf reports the real error if not
        pass
    import cudf.pandas
    cudf.pandas.install()


def load_libs(engine):
    """Import the libraries after the engine is settled; stage functions receive them as L.pd, L.np, L.nx."""
    if engine == 'gpu':
        install_gpu()
    import networkx as nx
    import numpy as np
    import pandas as pd
    return SimpleNamespace(pd=pd, np=np, nx=nx, engine=engine)


def nvidia_smi(fields):
    try:
        out = subprocess.run(['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
        line = out.stdout.strip().splitlines()[:1]
        return [x.strip() for x in line[0].split(',')] if line else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def engine_info(L):
    import networkx
    import pandas
    info = {'host': {'python': sys.version.split()[0], 'platform': platform.platform(), 'cpus': os.cpu_count()}}
    if L.engine == 'gpu':
        import cudf
        import cudf.pandas
        try:
            from importlib.metadata import version
            nxcg = version('nx-cugraph-cu12')
        except Exception:  # noqa: BLE001
            try:
                import nx_cugraph
                nxcg = getattr(nx_cugraph, '__version__', 'installed')
            except ImportError:
                nxcg = None
        smi = nvidia_smi('name,driver_version,memory.total')
        priority = getattr(getattr(networkx, 'config', None), 'backend_priority', None)
        info.update({
            'backend': [f'cudf.pandas {cudf.__version__}', f'nx-cugraph {nxcg}' if nxcg else 'nx-cugraph not importable'],
            'versions': {'cudf': cudf.__version__, 'nx_cugraph': nxcg, 'pandas': pandas.__version__, 'networkx': networkx.__version__},
            'device': smi[0] if smi else None, 'driver': smi[1] if smi and len(smi) > 1 else None,
            'gpu_memory': smi[2] if smi and len(smi) > 2 else None,
            'cudf_pandas_loaded': bool(getattr(cudf.pandas, 'LOADED', False)),
            'nx_cugraph_autoconfig': os.environ.get('NX_CUGRAPH_AUTOCONFIG'),
            'nx_backend_priority': str(priority) if priority is not None else None,
            'mechanism': 'subprocess of this script; cudf.pandas.install() before pandas is imported (the in-process form of '
                         'python -m cudf.pandas) with NX_CUGRAPH_AUTOCONFIG=True; nvrtc preloaded through cuda.pathfinder'})
    else:
        info.update({
            'backend': [f'pandas {pandas.__version__}, CPU control for cuDF', f'networkx {networkx.__version__}, CPU control for nx-cugraph'],
            'versions': {'pandas': pandas.__version__, 'networkx': networkx.__version__, 'numpy': L.np.__version__},
            'device': f'CPU {platform.machine()} ({os.cpu_count()} cores)', 'mechanism': 'in-process pandas and NetworkX'})
    return info


# ------------------------------------------------------------------------------------------------------------ inputs
def case_insensitive(pattern):
    """Rewrite a (?i)-prefixed regex into one without flags: every literal letter becomes a two-letter class.
    Escapes are kept whole (\\x.. with its two hex digits), letters inside a class get both cases."""
    if not pattern.startswith('(?i)'):
        return pattern
    body, out, i, in_class = pattern[4:], [], 0, False
    while i < len(body):
        ch = body[i]
        if ch == '\\':
            take = 4 if body[i + 1:i + 2] == 'x' else 2
            out.append(body[i:i + take])
            i += take
            continue
        if in_class:
            if ch == ']':
                in_class = False
                out.append(ch)
            elif ch.isalpha():
                out.append(ch.lower() + ch.upper())
            else:
                out.append(ch)
        elif ch == '[':
            in_class = True
            out.append(ch)
        elif ch.isalpha():
            out.append(f'[{ch.lower()}{ch.upper()}]')
        else:
            out.append(ch)
        i += 1
    return ''.join(out)


def indicators(out):
    """(cve_id, field, pattern) for every HTTP indicator in the catalog; query goes with the path, header with the agent."""
    catalog = json.loads((out / 'data' / 'public' / 'cve-catalog.json').read_text())
    field_of = {'url_path': 'path', 'query': 'path', 'user_agent': 'agent', 'header': 'agent'}
    rows = []
    for cve in catalog['cves']:
        for ind in cve.get('indicators', []):
            if ind['kind'] in field_of:
                rows.append((cve['cve_id'], field_of[ind['kind']], case_insensitive(ind['regex'])))
    return rows


def scanner_ips_from_sop(out):
    """The authorized scanner addresses, parsed from the SOP that defines them (the only place they are stated)."""
    for path in sorted((out / 'data' / 'documents').glob('*.md')):
        text = path.read_text()
        if SCANNER_SOP in text.splitlines()[0]:
            return sorted(set(IPV4.findall(text)))
    raise SystemExit(f'{SCANNER_SOP} not found under {out}/data/documents')


def day_partitions(out, days):
    parts = sorted(p.name for p in (out / 'data' / 'telemetry' / 'http_activity').glob('day=*'))
    return parts[:days] if days else parts


def prepare(out, days=None, scanner_ips=None):
    """Everything the passes share and that is not timed: paths, as_of, the indicator list, the scanner IPs."""
    out = Path(out)
    manifest = json.loads((out / 'manifest.json').read_text())
    return SimpleNamespace(out=out, manifest=manifest, as_of_day=manifest['as_of'][:10], days=day_partitions(out, days),
                           indicators=indicators(out), scanner_ips=list(scanner_ips or scanner_ips_from_sop(out)))


# ------------------------------------------------------------------------------------------------------------ stages
def parse_times(L, s):
    """ISO text (dates or UTC timestamps with Z) to naive UTC datetime64[us], with string ops that run on either engine."""
    s = s.str.rstrip('Z')
    short = s.str.len() == 10
    s = s.where(~short, s + 'T00:00:00')
    return L.pd.to_datetime(s, format='%Y-%m-%dT%H:%M:%S').astype('datetime64[us]')


def read_csv(L, ctx, table):
    return L.pd.read_csv(ctx.out / 'data' / 'csv' / f'{table}.csv', keep_default_na=False)


def load_leases(L, ctx):
    leases = read_csv(L, ctx, 'ip_leases')
    end = leases['lease_end'].where(leases['lease_end'] != '', OPEN_END)
    return L.pd.DataFrame({'ip': leases['ip'], 'asset_id': leases['asset_id'],
                           'lease_start': parse_times(L, leases['lease_start']), 'lease_end': parse_times(L, end)})


def naive_utc(L, t):
    if getattr(getattr(t, 'dt', None), 'tz', None) is not None:
        t = t.dt.tz_convert(None)
    return t.astype('datetime64[us]')


def read_day(L, ctx, day):
    base = ctx.out / 'data' / 'telemetry'
    http = L.pd.read_parquet(base / 'http_activity' / day / 'part-0.parquet', columns=HTTP_COLUMNS)
    auth = L.pd.read_parquet(base / 'authentication' / day / 'part-0.parquet', columns=AUTH_COLUMNS)
    return http, auth


def attribute(L, events, leases, ip_col, time_col='time'):
    """Time-aware lease join, the semantics of evals/cyber-exposure-triage/reference.py asset_at: the asset whose lease on
    the IP covers the event time; when none does (a retired host's lease ends at retirement while attackers and the
    scanner keep addressing its IP) the last holder whose lease started before the event. Events on an IP never
    leased before their time drop. Equi-join on the IP, then a range filter and one sort per event id."""
    events = events.reset_index(drop=True)
    events['rid'] = L.np.arange(len(events))
    events[time_col] = naive_utc(L, events[time_col])
    key = events[['rid', time_col, ip_col]].rename(columns={ip_col: 'ip'})
    key['ip'] = key['ip'].astype(str)
    joined = key.merge(leases, on='ip', how='inner')
    joined = joined[joined['lease_start'] <= joined[time_col]]
    joined['covers'] = joined[time_col] < joined['lease_end']
    joined = joined.sort_values(['rid', 'covers', 'lease_start']).drop_duplicates('rid', keep='last')
    return events.merge(joined[['rid', 'asset_id']], on='rid', how='inner')


def match(L, http, inds):
    """One boolean mask per CVE: any of its indicators matched the path or the user agent."""
    cols = {'path': http['http_request_url_path'], 'agent': http['http_request_user_agent']}
    hits = {}
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='This pattern is interpreted as a regular expression')  # alternations are groups
        for cve, field, pattern in inds:
            m = cols[field].str.contains(pattern, regex=True) == True  # noqa: E712  NaN becomes False on both engines
            hits[cve] = m if cve not in hits else (hits[cve] | m)
    return hits


def aggregate_day(L, http, auth, hits, scanner_ips):
    """Per-asset aggregates for one day: indicator hits per (asset, CVE) without scanner traffic, event counts."""
    parts = []
    for cve, m in hits.items():
        if bool(m.any()):
            sub = http.loc[m, ['asset_id', 'src_endpoint_ip']]
            sub = sub[~sub['src_endpoint_ip'].astype(str).isin(scanner_ips)]
            if len(sub):
                parts.append(sub.assign(cve_id=cve).groupby(['asset_id', 'cve_id']).size().rename('hits').reset_index())
    counts = L.pd.concat([http.groupby('asset_id').size().rename('http_events'),
                          auth.groupby('asset_id').size().rename('auth_events')], axis=1).fillna(0).reset_index()
    return parts, counts


def resolve_open_findings(L, ctx, leases):
    """Open findings (O or F) as (asset_id, cve_id) pairs: hostname, sensor label or cloud tag by name, IPs by lease at last_seen."""
    findings = read_csv(L, ctx, 'scanner_findings')
    findings = findings[findings['state_code'].isin(['O', 'F'])][['target', 'cve_id', 'last_seen']].reset_index(drop=True)
    assets = read_csv(L, ctx, 'cmdb_assets')[['asset_id', 'hostname']]
    assets = L.pd.DataFrame({'asset_id': assets['asset_id'], 'key': assets['hostname'].str.lower()})
    target = findings['target'].str.lower()
    is_ip = target.str.match(r'^\d+\.\d+\.\d+\.\d+$') == True  # noqa: E712
    named = findings[~is_ip].assign(key=target[~is_ip])
    by_name = named.merge(assets, on='key', how='inner')
    rest = named[~named['key'].isin(assets['key'])]
    rest = rest.assign(key=rest['key'].str.replace(r'-i$', '', regex=True))
    by_tag = rest.merge(assets, on='key', how='inner')
    by_ip = findings[is_ip].assign(ip=target[is_ip], time=parse_times(L, findings['last_seen'][is_ip]))
    by_ip = attribute(L, by_ip, leases, 'ip')
    pairs = L.pd.concat([f[['asset_id', 'cve_id']] for f in (by_name, by_tag, by_ip)]).drop_duplicates()
    return pairs.reset_index(drop=True)


def finish_aggregates(L, ctx, parts, counts, leases):
    hits = (L.pd.concat(parts).groupby(['asset_id', 'cve_id'])['hits'].sum().reset_index() if parts
            else L.pd.DataFrame({'asset_id': [], 'cve_id': [], 'hits': []}))
    open_pairs = resolve_open_findings(L, ctx, leases)
    exploit = hits.merge(open_pairs, on=['asset_id', 'cve_id'], how='inner')
    totals = L.pd.concat(counts).groupby('asset_id')[['http_events', 'auth_events']].sum()
    return {'exploit_attempt_assets': sorted(set(exploit['asset_id'].astype(str).to_numpy().tolist())),
            'assets_with_hits': int(hits['asset_id'].nunique()), 'hit_pairs': int(len(hits)), 'hit_rows': int(hits['hits'].sum()),
            'open_pairs': int(len(open_pairs)), 'assets_with_events': int(len(totals)),
            'http_events_attributed': int(totals['http_events'].sum()), 'auth_events_attributed': int(totals['auth_events'].sum())}


def graph_stage(L, ctx):
    """Segment graph in force as of as_of, asset membership, HVA reachability, chokepoint by removal, betweenness."""
    nx = L.nx
    rules = read_csv(L, ctx, 'firewall_rules')
    day = ctx.as_of_day
    rules = rules[(rules['enabled_from'] <= day) & ((rules['enabled_to'] == '') | (rules['enabled_to'] > day))]
    rules = rules.sort_values(['priority', 'rule_id']).reset_index(drop=True)
    segments = read_csv(L, ctx, 'segments')['segment_id'].to_numpy().tolist()
    interfaces = read_csv(L, ctx, 'interfaces')[['segment_id', 'asset_id']].drop_duplicates()
    membership = list(zip(interfaces['segment_id'].to_numpy().tolist(), interfaces['asset_id'].to_numpy().tolist()))
    assets = read_csv(L, ctx, 'cmdb_assets')
    hvas = set(assets[(assets['tier_code'] == 'T0') & (assets['status_code'] == 'A')]['asset_id'].to_numpy().tolist())

    def allow_edges(exclude=None):
        r = rules if exclude is None else rules[rules['rule_id'] != exclude]
        first = r.drop_duplicates(['src_segment', 'dst_segment'], keep='first')
        first = first[first['action'] == 'allow']
        return list(zip(first['src_segment'].to_numpy().tolist(), first['dst_segment'].to_numpy().tolist()))

    def hvas_reachable(edges):
        g = nx.DiGraph()
        g.add_nodes_from(segments)
        g.add_edges_from(edges)
        g.add_edges_from(membership)
        reached = nx.single_source_shortest_path_length(g, INTERNET)
        return len(hvas & set(reached))

    base_edges = allow_edges()
    reachable = hvas_reachable(base_edges)
    allow_ids = rules[rules['action'] == 'allow']['rule_id'].to_numpy().tolist()
    scores = sorted((hvas_reachable(allow_edges(exclude=rid)), rid) for rid in allow_ids)
    seg_graph = nx.DiGraph()
    seg_graph.add_nodes_from(segments)
    seg_graph.add_edges_from(base_edges)
    betweenness = nx.betweenness_centrality(seg_graph)
    return {'hvas_reachable': reachable, 'hva_count': len(hvas), 'chokepoint': scores[0][1],
            'chokepoint_scores': [[int(n), r] for n, r in scores[:5]], 'segment_edges_in_force': len(base_edges),
            'betweenness': {k: float(v) for k, v in sorted(betweenness.items())}}


def run_pass(L, ctx, record=None):
    """One full pass over the days; returns (results, seconds per stage summed over the days, observations)."""
    seconds = dict.fromkeys(STAGES, 0.0)
    obs = {}
    t = time.perf_counter()
    leases = load_leases(L, ctx)
    seconds['read'] += time.perf_counter() - t
    parts, counts, unattributed = [], [], 0
    for day in ctx.days:
        t = time.perf_counter()
        http, auth = read_day(L, ctx, day)
        seconds['read'] += time.perf_counter() - t
        if 'string_dtype' not in obs:
            obs['string_dtype'] = str(http['http_request_url_path'].dtype)
        n_http, n_auth = len(http), len(auth)
        t = time.perf_counter()
        http = attribute(L, http, leases, 'dst_endpoint_ip')
        auth = attribute(L, auth, leases, 'dst_endpoint_ip')
        seconds['attribute'] += time.perf_counter() - t
        unattributed += (n_http - len(http)) + (n_auth - len(auth))
        t = time.perf_counter()
        hits = match(L, http, ctx.indicators)
        seconds['match'] += time.perf_counter() - t
        t = time.perf_counter()
        day_parts, day_counts = aggregate_day(L, http, auth, hits, ctx.scanner_ips)
        parts += day_parts
        counts.append(day_counts)
        seconds['aggregate'] += time.perf_counter() - t
        del http, auth, hits
    t = time.perf_counter()
    results = finish_aggregates(L, ctx, parts, counts, leases)
    seconds['aggregate'] += time.perf_counter() - t
    t = time.perf_counter()
    results.update(graph_stage(L, ctx))
    seconds['graph'] += time.perf_counter() - t
    obs['events_unattributed'] = int(unattributed)
    return results, {k: round(v, 4) for k, v in seconds.items()}, obs


def run_engine(L, ctx, repeats, log=print):
    """Warm-up pass, then `repeats` timed passes. Returns the engine report."""
    results, _, obs = run_pass(L, ctx)
    log(f'{L.engine}: warm-up done, {len(ctx.days)} day(s), {results["exploit_attempt_assets"].__len__()} exploit-attempt assets, '
        f'{results["hvas_reachable"]} HVAs reachable, chokepoint {results["chokepoint"]}')
    passes = []
    for i in range(repeats):
        r, seconds, _ = run_pass(L, ctx)
        if r != results:
            raise SystemExit(f'{L.engine}: pass {i} disagrees with the warm-up pass')
        passes.append(seconds)
        log(f'{L.engine} pass {i}: ' + ', '.join(f'{k} {v:.3f}s' for k, v in seconds.items()) + f', pipeline {sum(seconds.values()):.3f}s')
    stages = {name: [p[name] for p in passes] for name in STAGES}
    info = engine_info(L)
    info.update(obs)
    return {'engine': L.engine, 'info': info, 'stages': stages, 'results': results}


# ------------------------------------------------------------------------------------------------------------- parity
BETWEENNESS_TOL = 1e-6  # cuGraph's single-precision accumulation vs NetworkX's doubles; segment scores differ by far more


def parity(cpu, gpu):
    c, g = cpu['results'], gpu['results']
    bet_c, bet_g = c['betweenness'], g['betweenness']
    same_keys = bet_c.keys() == bet_g.keys()
    max_diff = max((abs(bet_c[k] - bet_g[k]) for k in bet_c), default=0.0) if same_keys else None
    bet_ok = same_keys and max_diff <= BETWEENNESS_TOL
    checks = {'exploit_attempt_assets': c['exploit_attempt_assets'] == g['exploit_attempt_assets'],
              'hvas_reachable': c['hvas_reachable'] == g['hvas_reachable'], 'chokepoint': c['chokepoint'] == g['chokepoint'],
              f'betweenness_within_{BETWEENNESS_TOL:g}': bet_ok,
              'aggregates': all(c[k] == g[k] for k in ('hit_pairs', 'hit_rows', 'open_pairs', 'http_events_attributed', 'auth_events_attributed'))}
    return {'equal': all(checks.values()), 'checks': checks, 'betweenness_max_abs_diff': max_diff}


def median(xs):
    return round(statistics.median(xs), 4) if xs else None


def write_rows(path, seed, reports):
    with open(path, 'a') as f:
        for arm, report in reports.items():
            stages = report['stages']
            for i in range(len(stages[STAGES[0]])):
                base = {'arm': arm, 'seed': seed, 'run': i}
                for name in STAGES:
                    f.write(json.dumps({**base, 'metric': f'{name}_s', 'value': stages[name][i]}) + '\n')
                f.write(json.dumps({**base, 'metric': 'pipeline_s', 'value': round(sum(stages[n][i] for n in STAGES), 4)}) + '\n')


def gpu_worker(a):
    ctx = prepare(a.out, a.days, a.scanner_ips)
    L = load_libs('gpu')
    report = run_engine(L, ctx, a.repeats, log=lambda s: print(s, file=sys.stderr, flush=True))
    a.worker_output.write_text(json.dumps(report) + '\n')


def run_gpu_subprocess(a):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'gpu.json'
        cmd = [sys.executable, str(Path(__file__).resolve()), str(a.out), '--repeats', str(a.repeats), '--engine-worker', 'gpu',
               '--worker-output', str(out)]
        if a.days:
            cmd += ['--days', str(a.days)]
        if a.scanner_ips:
            cmd += ['--scanner-ips', *a.scanner_ips]
        env = {**os.environ, 'NX_CUGRAPH_AUTOCONFIG': 'True'}
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        sys.stderr.write(proc.stderr)
        if proc.returncode != 0 or not out.exists():
            sys.exit(f'GPU engine failed (exit {proc.returncode}). No CPU numbers are reported as GPU.')
        return json.loads(out.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, help='a generate_data.py output directory')
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--rows', type=Path, help='append uplift_stats.py rows here')
    ap.add_argument('--cpu-only', action='store_true', help='record the CPU timings alone, labelled as a sizing')
    ap.add_argument('--days', type=int, help='only the first N day partitions')
    ap.add_argument('--scanner-ips', nargs='+', help='override the scanner IPs parsed from the SOP')
    ap.add_argument('--engine-worker', choices=['gpu'], help=argparse.SUPPRESS)
    ap.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.engine_worker:
        gpu_worker(a)
        return 0
    if not a.output:
        ap.error('--output is required')
    if a.output.exists():
        ap.error(f'{a.output} exists; choose a fresh path')
    if not a.cpu_only:
        missing = [m for m in ('cudf', 'nx_cugraph') if importlib.util.find_spec(m) is None]
        if missing:
            sys.exit(f"GPU stack unavailable ({', '.join(missing)} not importable). No CPU numbers are reported as GPU; "
                     'pass --cpu-only to record a CPU sizing.')
    ctx = prepare(a.out, a.days, a.scanner_ips)
    cpu = run_engine(load_libs('pandas'), ctx, a.repeats)
    gpu = None if a.cpu_only else run_gpu_subprocess(a)
    stages = {}
    for name in STAGES:
        c, g = cpu['stages'][name], (gpu['stages'][name] if gpu else None)
        stages[name] = {'cpu_s': c, 'gpu_s': g, 'median_cpu_s': median(c), 'median_gpu_s': median(g) if g else None,
                        'speedup': round(median(c) / median(g), 2) if g and median(g) else None}
    pipeline_c = [round(sum(cpu['stages'][n][i] for n in STAGES), 4) for i in range(a.repeats)]
    pipeline_g = [round(sum(gpu['stages'][n][i] for n in STAGES), 4) for i in range(a.repeats)] if gpu else None
    stages['pipeline'] = {'cpu_s': pipeline_c, 'gpu_s': pipeline_g, 'median_cpu_s': median(pipeline_c),
                          'median_gpu_s': median(pipeline_g) if pipeline_g else None,
                          'speedup': round(median(pipeline_c) / median(pipeline_g), 2) if pipeline_g and median(pipeline_g) else None}
    par = parity(cpu, gpu) if gpu else {'equal': None, 'checks': None, 'note': 'single engine, nothing to compare'}
    m = ctx.manifest
    result = {'out': str(ctx.out), 'preset': m.get('preset'), 'seed': m.get('seed'), 'as_of': m.get('as_of'), 'days': len(ctx.days),
              'repeats': a.repeats, 'scanner_ips': ctx.scanner_ips, 'indicators': len(ctx.indicators),
              'note': 'cpu sizing, not a GPU result' if a.cpu_only else 'CPU control (pandas, NetworkX) and cudf.pandas/nx-cugraph on the same host',
              'engines': {'pandas': cpu['info'], 'gpu': gpu['info'] if gpu else None}, 'stages': stages, 'parity': par,
              'results': {k: cpu['results'][k] for k in ('exploit_attempt_assets', 'hvas_reachable', 'chokepoint')},
              'details': {k: v for k, v in cpu['results'].items() if k not in ('exploit_attempt_assets', 'hvas_reachable', 'chokepoint')},
              'gpu_results': gpu['results'] if gpu else None}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=1) + '\n')
    if a.rows:
        write_rows(a.rows, m.get('seed'), {'cpu': cpu, **({'gpu': gpu} if gpu else {})})
    print(json.dumps({k: stages[k]['median_cpu_s'] for k in stages} | {'parity': par['equal'], 'note': result['note']}))
    return 0 if par['equal'] in (True, None) else 1


if __name__ == '__main__':
    sys.exit(main())
