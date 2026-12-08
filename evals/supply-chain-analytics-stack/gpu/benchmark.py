#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time a fixed supply-chain analysis on one engine, over generate_data.py output, so CPU and GPU can be compared.

  python3.12 evals/supply-chain-analytics-stack/gpu/benchmark.py OUT RESULT.json --engine cpu|gpu [--repeats 5] [--rows FILE]
  python3.12 evals/supply-chain-analytics-stack/gpu/benchmark.py --compare CPU.json GPU.json

OUT is a generate_data.py output (use --preset large for GPU scale). The workload is what the example's analysis does,
written once in plain pandas, scikit-learn and NetworkX: load the tables; usable stock (status, cases, aliases); firm
demand; the current approved plan; exposure by site, hub and family; a forecast (per-series rolling features over the
sales history and a Ridge model); the supply network (PageRank and the sites that depend on the cut supplier); and the
allocation LP (every arriving unit
of each hub and item to the hub's sites, at the highest equal forecast cover). With --engine gpu the RAPIDS accelerators
(cudf.pandas, cuml.accel, nx-cugraph) are installed before pandas is imported, as market-analysis's accelerate.py does,
so the same code runs on cuDF, cuML and nx-cugraph. The LP is solved by HiGHS on both engines and its arrays are saved
beside RESULT for a cuOpt run.

Each stage runs once cold and --repeats times warm on the same loaded tables. RESULT holds the timings and a digest of
each stage's output; --compare checks that two engines' digests agree and prints the speedups. --rows appends JSON
lines (arm = engine, seed = the data's seed, one run per warm repeat) for evals/shared/uplift_stats.py.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

NEED_BY, ARRIVE_BY = '2026-11-02', '2026-11-01'
TABLES = ('inv_snapshot', 'site_alias', 'dim_item', 'dim_site', 'dim_customer', 'so_hdr', 'so_line', 'alloc_plan',
          'alloc_line', 'asn', 'sourcing', 'sales_hist_wk')


def install_gpu():
    """cudf.pandas, cuml.accel and nx-cugraph; must run before pandas, scikit-learn or NetworkX is imported."""
    os.environ.setdefault('NX_CUGRAPH_AUTOCONFIG', 'True')
    from cuda.pathfinder import load_nvidia_dynamic_lib
    load_nvidia_dynamic_lib('nvrtc')
    import cudf.pandas
    cudf.pandas.install()
    import cuml.accel
    cuml.accel.install()


def stages(pd, np):
    """The workload, one function per stage. Each returns (result for later stages, digest for the engine check)."""
    def usable_stock(d, prev):
        opaque = (d['alloc_plan']['status_cd'] == 'REL').any()
        inv = d['inv_snapshot'].merge(d['site_alias'], left_on='loc_cd', right_on='alias_cd') \
            .merge(d['dim_item'][['item_id', 'item_cd', 'case_qty']], on='item_cd')
        inv = inv[inv['inv_stat_cd'].astype(str) == ('10' if opaque else 'AV')]
        units = inv['qty'] * inv['case_qty'].where(inv['uom_cd'] == 'CS', 1)
        out = inv.assign(units=units).groupby(['site_id', 'item_id'], as_index=False)['units'].sum()
        return out, {'rows': int(len(out)), 'units': int(out['units'].sum())}

    def firm_demand(d, prev):
        opaque = (d['alloc_plan']['status_cd'] == 'REL').any()
        hdr = d['so_hdr']
        keep = hdr['status_cd'] == ('R' if opaque else 'F')
        if 'ord_type_cd' in hdr.columns:
            keep &= hdr['ord_type_cd'] == 'STD'
        lines = d['so_line'].merge(hdr[keep][['so_id', 'site_id', 'cust_id']], on='so_id')
        lines = lines[lines['req_dt'] <= NEED_BY]
        out = lines.groupby(['site_id', 'item_id'], as_index=False)['qty_ord'].sum().rename(columns={'qty_ord': 'firm'})
        return out, {'rows': int(len(out)), 'units': int(out['firm'].sum())}

    def current_plan(d, prev):
        plans = d['alloc_plan']
        approved = plans[plans['status_cd'].isin(['REL', 'APPROVED'])]
        plan_id = approved.sort_values('version')['plan_id'].iloc[-1]
        out = d['alloc_line'][d['alloc_line']['plan_id'] == plan_id][['site_id', 'item_id', 'qty_alloc']]
        return out, {'rows': int(len(out)), 'units': int(out['qty_alloc'].sum())}

    def exposure(d, prev):
        x = prev['firm_demand'].merge(prev['usable_stock'], on=['site_id', 'item_id'], how='left') \
            .merge(prev['current_plan'], on=['site_id', 'item_id'], how='left').fillna({'units': 0, 'qty_alloc': 0})
        x['gap'] = (x['firm'] - x['units'] - x['qty_alloc']).clip(lower=0)
        x = x.merge(d['dim_site'][['site_id', 'hub_id']], on='site_id').merge(d['dim_item'][['item_id', 'family_cd']], on='item_id')
        by_hub_family = x.groupby(['hub_id', 'family_cd'], as_index=False)['gap'].sum()
        return x, {'short_site_items': int((x['gap'] > 0).sum()), 'gap_units': int(x['gap'].sum()),
                   'hub_family_cells': int(len(by_hub_family))}

    def forecast(d, prev):
        from sklearn.linear_model import Ridge
        h = d['sales_hist_wk'].sort_values(['site_id', 'item_id', 'wk_start'])
        h['roll4'] = h.groupby(['site_id', 'item_id'])['qty_sold'].rolling(4, min_periods=1).mean() \
            .reset_index(level=[0, 1], drop=True)
        wide = h.pivot_table(index=['site_id', 'item_id'], columns='wk_start', values='qty_sold', aggfunc='sum').fillna(0)
        m = np.asarray(wide.values, dtype='float64')
        target = m[:, -4:].mean(axis=1)
        lags = m[:, -12:-4]
        feats = np.column_stack([lags, m[:, :-4].mean(axis=1), m[:, -8:-4].mean(axis=1) - m[:, -12:-8].mean(axis=1)])
        n = len(target)
        cut = int(0.8 * n)
        model = Ridge(alpha=1.0).fit(feats[:cut], target[:cut])
        pred = model.predict(feats[cut:])
        ss_res = float(((target[cut:] - pred) ** 2).sum())
        ss_tot = float(((target[cut:] - target[cut:].mean()) ** 2).sum()) or 1.0
        fc = wide.index.to_frame(index=False).assign(fc=target)  # next-period demand proxy: the last four weeks' mean
        return fc, {'series': int(n), 'r2': round(1 - ss_res / ss_tot, 4), 'roll4_mean': round(float(h['roll4'].mean()), 4)}

    def network(d, prev):
        import networkx as nx
        g = nx.Graph()
        g.add_edges_from((f"sup{r.sup_id}", f"hub{r.hub_id}") for r in d['sourcing'].itertuples())
        g.add_edges_from((f"hub{r.hub_id}", f"site{r.site_id}") for r in d['dim_site'].itertuples())
        g.add_edges_from((f"site{r.site_id}", f"cust{r.cust_id}") for r in d['so_hdr'][['site_id', 'cust_id']].drop_duplicates().itertuples())
        rank = nx.pagerank(g)
        top = sorted(rank, key=lambda k: (-round(rank[k], 6), k))[:10]
        kestrel_hubs = {f"hub{h}" for h in d['sourcing'][d['sourcing']['sup_id'] == 1]['hub_id']}
        exposed = sum(1 for n in g if n.startswith('site') and any(nb in kestrel_hubs for nb in g[n]))
        return None, {'nodes': g.number_of_nodes(), 'edges': g.number_of_edges(), 'top10': top, 'sites_on_cut_supplier_hubs': exposed}

    def allocation_lp(d, prev):
        """Allocate every arriving unit of each hub and item across the hub's sites that stock it, maximizing the equal
        forecast cover each hub-item can give: max sum t_hi s.t. sum_s x_si = S_hi and stock_si + x_si >= t_hi * fc_si."""
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
        asn = d['asn'][d['asn']['eta_dt'] <= ARRIVE_BY]
        supply = asn.groupby(['hub_id', 'item_id'], as_index=False)['qty_ship'].sum()
        elig = prev['forecast'].merge(d['dim_site'][['site_id', 'hub_id']], on='site_id').merge(supply, on=['hub_id', 'item_id'])
        elig = elig.merge(prev['usable_stock'], on=['site_id', 'item_id'], how='left').fillna({'units': 0})
        elig = elig.sort_values(['hub_id', 'item_id', 'site_id']).reset_index(drop=True)
        hub, item = elig['hub_id'].to_numpy(), elig['item_id'].to_numpy()
        fc, stock = elig['fc'].to_numpy(dtype='float64'), elig['units'].to_numpy(dtype='float64')
        keys = list(zip(hub.tolist(), item.tolist()))
        order = {key: j for j, key in enumerate(dict.fromkeys(keys))}
        row = np.array([order[key] for key in keys])
        k, h = len(keys), len(order)
        if not k:
            return None, {'variables': 0}
        total = elig.drop_duplicates(['hub_id', 'item_id'])['qty_ship'].to_numpy(dtype='float64')
        # variables: x (k units to each site-item), t (h cover levels)
        a_eq = coo_matrix((np.ones(k), (row, np.arange(k))), shape=(h, k + h))
        a_ub = coo_matrix((np.r_[-np.ones(k), fc], (np.r_[np.arange(k), np.arange(k)], np.r_[np.arange(k), k + row])), shape=(k, k + h))
        c = np.r_[np.zeros(k), -np.ones(h)]
        lb, ub = np.zeros(k + h), np.r_[np.full(k, np.inf), np.full(h, 1e3)]
        res = linprog(c, A_ub=a_ub.tocsr(), b_ub=stock, A_eq=a_eq.tocsr(), b_eq=total, bounds=np.column_stack([lb, ub]), method='highs')
        prev['_lp_arrays'] = {'c': c, 'A_ub_row': a_ub.row, 'A_ub_col': a_ub.col, 'A_ub_val': a_ub.data, 'b_ub': stock,
                              'A_eq_row': a_eq.row, 'A_eq_col': a_eq.col, 'A_eq_val': a_eq.data, 'b_eq': total,
                              'lb': lb, 'ub': ub, 'shape': np.array([k + h])}
        return None, {'variables': int(k + h), 'rows': int(k + h), 'status': int(res.status),
                      'objective': round(float(res.fun), 6) if res.status == 0 else None}

    return [('usable_stock', usable_stock), ('firm_demand', firm_demand), ('current_plan', current_plan),
            ('exposure', exposure), ('forecast', forecast), ('network', network), ('allocation_lp', allocation_lp)]


def run(a):
    if a.engine == 'gpu':
        install_gpu()
    import numpy as np
    import pandas as pd
    t = time.perf_counter()
    d = {name: pd.read_csv(a.out / 'data' / 'csv' / f'{name}.csv') for name in TABLES}
    load_s = time.perf_counter() - t
    seed = json.loads((a.out / 'truth' / 'truth.json').read_text())['seed'] if (a.out / 'truth' / 'truth.json').exists() else None
    prev, report = {}, {}
    for name, fn in stages(pd, np):
        times = []
        for i in range(a.repeats + 1):
            t = time.perf_counter()
            result, digest = fn(d, prev)
            times.append(time.perf_counter() - t)
        prev[name] = result
        report[name] = {'first_s': round(times[0], 4), 'warm_s': [round(x, 4) for x in times[1:]],
                        'warm_median_s': round(statistics.median(times[1:]), 4) if a.repeats else None, 'digest': digest}
        print(f"{a.engine} {name}: first {times[0]:.3f} s, warm median {report[name]['warm_median_s']} s", file=sys.stderr, flush=True)
    accelerated = sorted(m for m in ('cudf.pandas', 'cuml.accel', 'nx_cugraph') if m in sys.modules)
    result = {'engine': a.engine, 'accelerators_loaded': accelerated, 'data': str(a.out), 'seed': seed,
              'rows': {name: int(len(df)) for name, df in d.items()}, 'load_s': round(load_s, 3), 'repeats': a.repeats,
              'stages': report, 'host': {'python': sys.version.split()[0], 'platform': platform.platform(), 'cpus': os.cpu_count()},
              'solver': 'HiGHS (scipy.optimize.linprog) on both engines; arrays saved for cuOpt'}
    a.result.write_text(json.dumps(result, indent=1) + '\n')
    if '_lp_arrays' in prev:
        np.savez_compressed(a.result.with_suffix('.lp.npz'), **{k: np.asarray(v) for k, v in prev['_lp_arrays'].items()})
    if a.rows:
        with open(a.rows, 'a') as f:
            for i in range(a.repeats):
                base = {'arm': a.engine, 'seed': seed, 'run': i}
                for name, r in report.items():
                    f.write(json.dumps({**base, 'metric': f'{name}_s', 'value': r['warm_s'][i]}) + '\n')
                f.write(json.dumps({**base, 'metric': 'pipeline_s', 'value': round(sum(r['warm_s'][i] for r in report.values()), 4)}) + '\n')
            f.write(json.dumps({'arm': a.engine, 'seed': seed, 'run': 'load', 'metric': 'load_s', 'value': result['load_s']}) + '\n')


def compare(cpu_path, gpu_path):
    cpu, gpu = json.loads(Path(cpu_path).read_text()), json.loads(Path(gpu_path).read_text())
    out = {'rows_equal': cpu['rows'] == gpu['rows'], 'load_speedup': round(cpu['load_s'] / gpu['load_s'], 2), 'stages': {}}
    for name, c in cpu['stages'].items():
        g = gpu['stages'].get(name, {})
        agree = c['digest'] == g.get('digest')
        if not agree and name == 'forecast':  # floating point: R^2 and the rolling mean within 1e-3
            agree = all(abs(c['digest'][k] - g['digest'][k]) <= 1e-3 for k in ('r2', 'roll4_mean')) and c['digest']['series'] == g['digest']['series']
        if not agree and name == 'allocation_lp' and c['digest'].get('objective') is not None and g.get('digest', {}).get('objective') is not None:
            agree = abs(c['digest']['objective'] - g['digest']['objective']) <= 1e-6 * max(1, abs(c['digest']['objective']))
        out['stages'][name] = {'agree': agree, 'speedup': round(c['warm_median_s'] / g['warm_median_s'], 2) if g.get('warm_median_s') else None}
    print(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path, nargs='?')
    ap.add_argument('result', type=Path, nargs='?')
    ap.add_argument('--engine', choices=['cpu', 'gpu'])
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--rows', type=Path)
    ap.add_argument('--compare', nargs=2, type=Path, metavar=('CPU', 'GPU'))
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    elif a.out and a.result and a.engine:
        run(a)
    else:
        ap.error('give OUT RESULT --engine, or --compare CPU GPU')


if __name__ == '__main__':
    main()
