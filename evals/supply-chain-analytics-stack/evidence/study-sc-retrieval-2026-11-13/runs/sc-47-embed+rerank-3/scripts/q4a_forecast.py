# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for the need-by week (wk_start 2026-11-02) at site x item, from sales_hist_wk.

Origin: last observed week 2026-10-19 (as-of 2026-10-26); target 2026-11-02 = horizon h=2 weeks.
Candidates (all strictly point-in-time: only weeks <= origin are used):
  naive_last      y[origin]
  snaive13        y[target-13]           (history shows a 13-week saw-tooth cycle)
  snaive13_drift  y[target-13] + (mean last 13 wks - mean prior 13 wks)
  ridge           sklearn Ridge on lag features (CPU control for cuML), trained on earlier origins at the
                  same 13-week cycle position (origin-13k), targets all <= origin
  vendor BASE     fcst_weekly model_cd BASE (advisory; no history to backtest it)
Backtest: rolling origins whose target sits at the same cycle position as 2026-11-02 (2nd week of a cycle)
and two mid-cycle targets; metric WAPE over all site x items, plus aggregate bias.
Outputs: outputs/q4_forecast.csv, outputs/q4_forecast_backtest.json
"""
import numpy as np
from sklearn.linear_model import Ridge
from common import *
import sklearn

sh = pd.read_csv(DATA / 'csv' / 'sales_hist_wk.csv', dtype={'site_id': 'int32', 'item_id': 'int32', 'qty_sold': 'float32'})
weeks = np.sort(sh.wk_start.unique())
keys = sh[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
sh['t'] = np.searchsorted(weeks, sh.wk_start.values)
sh = sh.merge(keys.reset_index().rename(columns={'index': 'k'}), on=['site_id', 'item_id'])
T, N = len(weeks), len(keys)
Y = np.full((N, T), np.nan, dtype=np.float32)
Y[sh.k.values, sh.t.values] = sh.qty_sold.values
missing_cells = int(np.isnan(Y).sum())
Y = np.nan_to_num(Y)
del sh
agg = Y.sum(0)
# detect cycle period from aggregate autocorrelation of first differences
d = np.diff(agg)
ac = {p: float(np.corrcoef(d[:-p], d[p:])[0, 1]) for p in range(2, 30)}
period = max(ac, key=ac.get)


def feats(o, h):
    tgt = o + h
    return np.column_stack([Y[:, o], Y[:, o - 1], Y[:, tgt - 13], Y[:, tgt - 26], Y[:, o - 12:o + 1].mean(1),
                            Y[:, o - 25:o - 12].mean(1)])


def predict(o, h, method, model=None):
    tgt = o + h
    if method == 'naive_last':
        return Y[:, o]
    if method == 'snaive13':
        return Y[:, tgt - 13]
    if method == 'snaive13_drift':
        return Y[:, tgt - 13] + (Y[:, o - 12:o + 1].mean(1) - Y[:, o - 25:o - 12].mean(1))
    if method == 'ridge':
        return model.predict(feats(o, h))


def fit_ridge(origin, h, n_origins=4, sample=60000, seed=0):
    # cycle-position-matched training: origins origin-13k, so each training target sits at the same
    # position in the 13-week cycle as the forecast target; every training target is <= origin
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for o in [origin - 13 * k for k in range(1, n_origins + 1) if origin - 13 * k - 25 >= 0]:
        idx = rng.choice(N, sample, replace=False)
        Xs.append(feats(o, h)[idx]); ys.append(Y[idx, o + h])
    return Ridge(alpha=1.0).fit(np.vstack(Xs), np.concatenate(ys))


H = 2
methods = ['naive_last', 'snaive13', 'snaive13_drift', 'ridge']
tests = {}
cycle_starts = [t for t in range(1, T) if agg[t] < agg[t - 1]]
# targets: 2nd week of each cycle (same position as 2026-11-02) with >= 26+ weeks history, plus mid-cycle checks
targets = [c + 1 for c in cycle_starts if c + 1 - H >= 40] + [T - 1, T - 6]
for tgt in targets:
    o = tgt - H
    model = fit_ridge(o, H)
    actual = Y[:, tgt]
    res = {}
    for m in methods:
        p = np.clip(predict(o, H, m, model), 0, None)
        res[m] = {'wape': round(float(np.abs(p - actual).sum() / actual.sum()), 4),
                  'agg_bias': round(float(p.sum() / actual.sum() - 1), 4)}
    tests[str(weeks[tgt])] = {'origin': str(weeks[o]), 'cycle_position': 'week2_of_cycle' if (tgt - 1) in cycle_starts else 'mid_cycle', **res}
same_pos = [k for k, v in tests.items() if v['cycle_position'] == 'week2_of_cycle']
mean_wape = {m: round(float(np.mean([tests[k][m]['wape'] for k in same_pos])), 4) for m in methods}
mean_wape_all = {m: round(float(np.mean([tests[k][m]['wape'] for k in tests])), 4) for m in methods}
best = min(methods[1:], key=lambda m: mean_wape[m])  # naive_last is the baseline

# final forecast for 2026-11-02 (index T+1 from origin T-1)
o = T - 1
model = fit_ridge(o, H)
tgt_idx = o + H  # = T+1, beyond history; lags used are inside history
fc = np.clip(predict(o, H, best, model), 0, None)
# 80% empirical interval from same-position backtest residual ratios of the chosen method (descriptive)
res_ratios = []
for k in same_pos:
    tg = int(np.searchsorted(weeks, k)); oo = tg - H
    p = np.clip(predict(oo, H, best, fit_ridge(oo, H) if best == 'ridge' else None), 0, None)
    res_ratios.append((Y[:, tg] - p))
res = np.concatenate(res_ratios)
lo_q, hi_q = np.quantile(res, [0.1, 0.9])
out = keys.copy()
out['wk_start'] = '2026-11-02'
out['fcst'] = fc.round(2)
out['p10'] = np.clip(fc + lo_q, 0, None).round(2)
out['p90'] = (fc + hi_q).round(2)
out['method'] = best
out['origin'] = str(weeks[o])
vb = table('fcst_weekly')
vb = vb[vb.wk_start == '2026-11-02'][['site_id', 'item_id', 'qty_fcst']].rename(columns={'qty_fcst': 'vendor_base'})
out = out.merge(vb, on=['site_id', 'item_id'], how='outer', indicator=True)
key_check = out._merge.value_counts().to_dict()
out = out.drop(columns='_merge')
out.to_csv(OUT / 'q4_forecast.csv', index=False)

# rolling-origin vendor-style check: BASE looks like 'continue the ramp'; compare its total to our forecast and last-cycle analog
summary = {
    'backend': f'numpy/pandas {pd.__version__} + scikit-learn {sklearn.__version__} Ridge, CPU control for cuDF/cuML',
    'series': N, 'weeks': T, 'history': [str(weeks[0]), str(weeks[-1])], 'missing_cells_filled_zero': missing_cells,
    'diff_autocorr_lag13': round(ac[13], 3), 'diff_autocorr_lag26': round(ac[26], 3), 'cycle_length_from_drops_weeks': sorted(set(np.diff(cycle_starts).tolist())),
    'cycle_start_weeks': [str(weeks[c]) for c in cycle_starts],
    'backtests': tests, 'mean_wape_week2_of_cycle': mean_wape, 'mean_wape_all_tests': mean_wape_all,
    'chosen_method': best, 'baseline': 'naive_last',
    'forecast_wk_2026-11-02_total': round(float(fc.sum())),
    'vendor_BASE_wk_2026-11-02_total': int(vb.vendor_base.sum()),
    'vendor_BASE_vs_ours': round(float(vb.vendor_base.sum() / fc.sum() - 1), 4),
    'actual_2025-11-03_same_cycle_position_last_year': round(float(agg[np.searchsorted(weeks, '2025-11-03')])),
    'interval': {'p10_shift': round(float(lo_q), 2), 'p90_shift': round(float(hi_q), 2),
                 'note': 'empirical additive residual quantiles from same-position backtests; row-level, aggregate coverage not established'},
    'key_check_forecast_vs_vendor': {str(k): int(v) for k, v in key_check.items()},
    'evidence_class': 'model estimate (advisory), not firm demand',
}
write_json('q4_forecast_backtest.json', summary)
print(json.dumps(summary, indent=1))
