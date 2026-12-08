# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for the week of 2026-11-02 (site x item), backtested against history.
scikit-learn Ridge is the CPU control for cuML; per-series OLS is numpy. The supplied BASE forecast is advisory and
has no past vintages, so it cannot be backtested; it is compared, not used."""
import numpy as np
import pandas as pd
from sklearn import __version__ as skv
from sklearn.linear_model import Ridge

from common import CSV, OUT, backend, write_json

H = 2            # last observed week 2026-10-19 -> target 2026-11-02 is two steps ahead
CYCLE = 13       # 13-week sawtooth, resets in weeks starting 2025-01-27, -04-28, -07-28, -10-27, 2026-01-26, -04-27, -07-27


def load():
    h = pd.read_csv(CSV / 'sales_hist_wk.csv', engine='pyarrow',
                    dtype={'site_id': 'int32', 'item_id': 'int32', 'qty_sold': 'int32'})
    h['wk_start'] = h.wk_start.astype(str)
    h = h.sort_values(['site_id', 'item_id', 'wk_start'], kind='stable')
    weeks = np.sort(h.wk_start.unique())
    keys = h[['site_id', 'item_id']].drop_duplicates().reset_index(drop=True)
    assert len(h) == len(keys) * len(weeks), 'ragged history'
    Y = h.qty_sold.to_numpy().reshape(len(keys), len(weeks)).astype('float64')
    return keys, weeks, Y


def cycle_pos(t_index, weeks):
    # position 0 = reset week; reset weeks are 13 apart starting at '2025-01-27'
    first = int(np.where(weeks == '2025-01-27')[0][0])
    return (np.asarray(t_index) - first) % CYCLE


def predict(method, Y, o, weeks, ridge=None):
    """Forecast y[o+H] using data up to and including column o."""
    t = o + H
    if method == 'naive_last':
        return Y[:, o]
    if method == 'mean_last4':
        return Y[:, o - 3:o + 1].mean(1)
    if method == 'seasonal_naive_13':
        return Y[:, t - CYCLE]
    if method == 'seasonal_naive_13_drift':
        return Y[:, t - CYCLE] + (Y[:, o - 12:o + 1].mean(1) - Y[:, o - 25:o - 12].mean(1))
    if method == 'ols_trend_cycle_52w':
        idx = np.arange(o - 51, o + 1)
        A = np.column_stack([np.ones(52), idx, cycle_pos(idx, weeks)])
        beta = np.linalg.pinv(A) @ Y[:, idx].T
        return np.array([1.0, t, cycle_pos([t], weeks)[0]]) @ beta
    if method == 'ridge_global_lags':
        return ridge.predict(features(Y, o, weeks))
    raise ValueError(method)


def features(Y, o, weeks):
    t = o + H
    return np.column_stack([Y[:, o], Y[:, o - 1], Y[:, o - 2], Y[:, o - 3], Y[:, t - CYCLE], Y[:, t - 2 * CYCLE],
                            Y[:, t - 4 * CYCLE] if t - 4 * CYCLE >= 0 else Y[:, t - 2 * CYCLE],
                            np.full(len(Y), cycle_pos([t], weeks)[0])])


def fit_ridge(Y, origins, weeks, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for o in origins:
        rows = rng.choice(len(Y), 40000, replace=False)
        Xs.append(features(Y[rows], o, weeks)); ys.append(Y[rows, o + H])
    return Ridge(alpha=1.0).fit(np.vstack(Xs), np.concatenate(ys))


def wape(y, p):
    return float(np.abs(y - p).sum() / y.sum())


def main():
    keys, weeks, Y = load()
    wi = {w: i for i, w in enumerate(weeks)}
    # backtest origins whose H-step target is cycle position 1, as is 2026-11-02 (reset week 2026-10-26)
    folds = {'2026-07-20': '2026-08-03', '2026-04-20': '2026-05-04', '2026-01-19': '2026-02-02'}
    assert cycle_pos([wi['2026-10-19'] + H], weeks)[0] == 1
    methods = ['naive_last', 'mean_last4', 'seasonal_naive_13', 'seasonal_naive_13_drift', 'ols_trend_cycle_52w',
               'ridge_global_lags']
    def cohort_at(o):  # defined from history up to the origin only
        recent = Y[:, o - 3:o + 1].sum(1)
        slope = np.polyfit(np.arange(26), Y[:, o - 25:o + 1].T, 1)[0] / np.maximum(Y[:, o - 25:o + 1].mean(1), 1)
        return np.where(recent == 0, 'zero_last_4w', np.where(slope < -0.02, 'declining', 'active'))
    bt, err_series = [], {m: np.zeros(len(Y)) for m in methods}
    denom_series = np.zeros(len(Y))
    for o_w, t_w in folds.items():
        o = wi[o_w]
        assert weeks[o + H] == t_w
        train_origins = [x for x in range(4 * CYCLE, o - H + 1) if x + H <= o]  # targets strictly before/at origin
        ridge = fit_ridge(Y, train_origins[-40:], weeks)
        y = Y[:, o + H]
        cohort = cohort_at(o)
        denom_series += y
        for m in methods:
            p = np.clip(predict(m, Y, o, weeks, ridge), 0, None)
            err_series[m] += np.abs(y - p)
            row = {'origin': o_w, 'target': t_w, 'method': m, 'wape': round(wape(y, p), 4),
                   'bias_pct': round(100 * float((p - y).sum() / y.sum()), 3)}
            for c in ['active', 'declining', 'zero_last_4w']:
                msk = cohort == c
                row[f'wape_{c}'] = round(wape(y[msk], p[msk]), 4) if y[msk].sum() > 0 else None
            bt.append(row)
    bt = pd.DataFrame(bt)
    summary = bt.groupby('method')[['wape', 'bias_pct']].mean().sort_values('wape')
    best = summary.index[0]
    base_line = 'seasonal_naive_13'

    # final forecast at origin 2026-10-19 (cohort uses the same history)
    o = wi['2026-10-19']
    cohort = cohort_at(o)
    ridge = fit_ridge(Y, list(range(4 * CYCLE, o - H + 1)), weeks) if best == 'ridge_global_lags' else None
    p_best = np.clip(predict(best, Y, o, weeks, ridge), 0, None)
    p_fb = Y[:, o - 3:o + 1].mean(1)
    s_wape = np.where(denom_series > 0, err_series[best] / np.maximum(denom_series, 1), np.inf)
    supported = (s_wape <= 0.5) | ((denom_series == 0) & (p_best < 1))
    fc = keys.copy()
    fc['wk_start'] = '2026-11-02'
    fc['fcst_model'] = np.round(p_best, 3)
    fc['backtest_series_wape'] = np.round(np.where(np.isfinite(s_wape), s_wape, np.nan), 4)
    fc['history_supported'] = supported
    fc['fcst_used'] = np.where(supported, fc.fcst_model, np.round(p_fb, 3))
    fc['method'] = np.where(supported, best, 'fallback_mean_last4 (series backtest WAPE > 0.5)')
    fc['cohort'] = cohort
    fc['prediction_origin'] = '2026-10-19'
    fc['unit'] = 'EA per week'
    base = pd.read_csv(CSV / 'fcst_weekly.csv', engine='pyarrow')
    base = base[base.wk_start.astype(str) == '2026-11-02'][['site_id', 'item_id', 'qty_fcst']].rename(columns={'qty_fcst': 'fcst_base_advisory'})
    fc = fc.merge(base, on=['site_id', 'item_id'], how='left', validate='one_to_one')
    assert fc.fcst_used.notna().all() and np.isfinite(fc.fcst_used).all() and (fc.fcst_used >= 0).all()
    assert not fc.duplicated(['site_id', 'item_id']).any()
    fc.to_parquet(OUT / 'q4_forecast.parquet', index=False)
    last_obs = Y[:, o]
    write_json('q4_forecast.json', {
        'backend': f'{backend()}; scikit-learn {skv} Ridge, CPU control for cuML; numpy OLS',
        'task': {'grain': 'site_id x item_id', 'target_week': '2026-11-02', 'origin': '2026-10-19 (last observed week)',
                 'horizon_weeks': H, 'history': f'{weeks[0]}..{weeks[-1]}, {len(weeks)} weeks x {len(keys)} series, complete',
                 'seasonality': '13-week sawtooth; 2026-10-26 is a reset week so 2026-11-02 is cycle position 1',
                 'split': 'rolling origin; 3 folds with same horizon and cycle position; ridge trained only on targets <= origin'},
        'backtest': bt.to_dict('records'), 'backtest_mean': summary.reset_index().to_dict('records'),
        'selected_method': best, 'baseline_method': base_line,
        'lift_vs_seasonal_naive_wape_pts': round(float(summary.loc[base_line, 'wape'] - summary.loc[best, 'wape']), 4),
        'history_supported_series': int(supported.sum()), 'fallback_series': int((~supported).sum()),
        'cohorts': pd.Series(cohort).value_counts().to_dict(),
        'totals_week_2026_11_02': {'fcst_used': round(float(fc.fcst_used.sum())), 'fcst_model': round(float(fc.fcst_model.sum())),
                                   'base_advisory': int(fc.fcst_base_advisory.sum()), 'last_observed_week_2026_10_19': int(last_obs.sum())},
        'base_vs_model': {'wape_base_vs_model': round(wape(fc.fcst_used.values, fc.fcst_base_advisory.values), 4),
                          'corr': round(float(np.corrcoef(fc.fcst_used, fc.fcst_base_advisory)[0, 1]), 4),
                          'base_positive_where_zero_last_4w': int(((cohort == 'zero_last_4w') & (fc.fcst_base_advisory > 0)).sum()),
                          'base_on_zero_last_4w_units': int(fc.fcst_base_advisory[cohort == 'zero_last_4w'].sum())},
        'file': 'outputs/q4_forecast.parquet'})
    print(summary); print(bt.to_string())
    print(best, supported.sum(), fc[['fcst_used', 'fcst_model', 'fcst_base_advisory']].sum())


if __name__ == '__main__':
    main()
