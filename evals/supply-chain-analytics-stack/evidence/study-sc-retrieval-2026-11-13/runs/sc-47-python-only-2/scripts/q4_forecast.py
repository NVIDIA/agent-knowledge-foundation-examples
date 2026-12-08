# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for the need-by week (wk_start 2026-11-02) per site-item, with leakage-safe backtest.

History: sales_hist_wk, 104 weekly obs per site-item (2024-10-28 .. 2026-10-19). Last observed week is 2026-10-19,
so the target week 2026-11-02 is horizon 2. Aggregate history shows a 13-week cycle with a step down in the first
week of each cycle (2025-01-27, 2025-04-28, 2025-07-28, 2025-10-27, 2026-01-26, 2026-04-27, 2026-07-27) and
growth; 2026-11-02 is cycle-week 2 (the 2026-10-26 step is expected).
Backtests use analog targets (cycle-week 2, horizon 2), each with features cut at its own origin.
Estimator: sklearn Ridge (CPU control for cuML Ridge). fcst_weekly BASE is advisory and has no history to backtest.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from common import DATA, OUT, backend, sql, write_json

res = {'backend': backend('cuDF') + '; sklearn Ridge, CPU control for cuML', 'target_week': '2026-11-02',
       'origin_last_observed_week': '2026-10-19', 'horizon_weeks': 2}
s = pd.read_csv(DATA / 'csv' / 'sales_hist_wk.csv', dtype={'site_id': 'int32', 'item_id': 'int32', 'qty_sold': 'int32'})
weeks = np.sort(s['wk_start'].unique())
s = s.sort_values(['site_id', 'item_id', 'wk_start'])
keys = s[['site_id', 'item_id']].drop_duplicates().reset_index(drop=True)
nW = len(weeks)
assert len(s) == len(keys) * nW, 'history not rectangular'
Y = s['qty_sold'].to_numpy().reshape(len(keys), nW).astype('float64')
res['history'] = {'rows': len(s), 'site_items': len(keys), 'weeks': nW, 'first': weeks[0], 'last': weeks[-1],
                  'negative_values': int((Y < 0).sum()), 'zero_share': round(float((Y == 0).mean()), 4),
                  'site_items_all_zero_last_13w': int((Y[:, -13:].sum(1) == 0).sum())}
del s
widx = {w: i for i, w in enumerate(weeks)}
agg = Y.sum(0)
res['aggregate_weekly_sales_last_16'] = {w: int(v) for w, v in zip(weeks[-16:], agg[-16:])}


def feats(t):
    """Features for target index t using only weeks <= t-2 (origin)."""
    o = t - 2
    f = {
        'last': Y[:, o], 'mean4': Y[:, o - 3:o + 1].mean(1), 'mean13': Y[:, o - 12:o + 1].mean(1),
        'lag13': Y[:, t - 13], 'lag26': Y[:, t - 26], 'lag39': Y[:, t - 39], 'lag52': Y[:, t - 52],
        'cyc_prev_end': Y[:, t - 14],  # last week of previous cycle, same position relative to the step
    }
    f['seas_mean'] = (f['lag13'] + f['lag26'] + f['lag39'] + f['lag52']) / 4
    return pd.DataFrame(f)


# analog targets: cycle-week 2 with >=52 weeks of lookback
analogs = [w for w in ['2025-11-03', '2026-02-02', '2026-05-04', '2026-08-03']]
for w in analogs:
    assert widx[w] >= 52
cols = ['last', 'mean4', 'mean13', 'lag13', 'lag26', 'lag39', 'lag52', 'cyc_prev_end', 'seas_mean']


def wape(y, p):
    return float(np.abs(y - p).sum() / y.sum())


def bias(y, p):
    return float(p.sum() / y.sum() - 1)


bt = []
for k, test in enumerate(analogs[1:], start=1):
    train = analogs[:k]
    Xtr = pd.concat([feats(widx[w]) for w in train]); ytr = np.concatenate([Y[:, widx[w]] for w in train])
    m = Ridge(alpha=1.0).fit(Xtr[cols], ytr)
    Xte = feats(widx[test]); yte = Y[:, widx[test]]
    p = {'ridge': np.clip(m.predict(Xte[cols]), 0, None), 'naive_last': Xte['last'].to_numpy(),
         'mean4': Xte['mean4'].to_numpy(), 'mean13': Xte['mean13'].to_numpy(), 'seasonal_lag13': Xte['lag13'].to_numpy(),
         'seasonal_mean_4cycles': Xte['seas_mean'].to_numpy()}
    for name, pr in p.items():
        bt.append({'test_week': test, 'train_weeks': ','.join(train), 'method': name,
                   'wape': round(wape(yte, pr), 4), 'bias': round(bias(yte, pr), 4)})
bt = pd.DataFrame(bt)
bt.to_csv(OUT / 'q4_backtest.csv', index=False)
res['backtest'] = bt.to_dict('records')
summ = bt.groupby('method')[['wape', 'bias']].mean().sort_values('wape')
res['backtest_mean'] = summ.round(4).reset_index().to_dict('records')
best_baseline = summ.drop(index='ridge')['wape'].idxmin()
gate = bool(summ.loc['ridge', 'wape'] < summ.loc[best_baseline, 'wape'])
res['quality_gate'] = {'rule': 'ridge mean backtest WAPE must beat best naive/seasonal baseline',
                       'best_baseline': best_baseline, 'passed': gate}

# final fit on all analogs, predict 2026-11-02 (index nW+1, horizon 2 from last observed)
Xtr = pd.concat([feats(widx[w]) for w in analogs]); ytr = np.concatenate([Y[:, widx[w]] for w in analogs])
m = Ridge(alpha=1.0).fit(Xtr[cols], ytr)
res['ridge_coefficients'] = dict(zip(cols, np.round(m.coef_, 4).tolist())) | {'intercept': round(float(m.intercept_), 4)}
Yext = np.concatenate([Y, np.zeros((len(Y), 2))], axis=1)
Y_save, Y = Y, Yext
Xf = feats(nW + 1)
Y = Y_save
pred = np.clip(m.predict(Xf[cols]), 0, None)
# residual-based upper quantile from the last backtest (per-row relative error is noisy; use aggregate q80 of abs err)
Xl = feats(widx[analogs[-1]]); yl = Y[:, widx[analogs[-1]]]
m_l = Ridge(alpha=1.0).fit(pd.concat([feats(widx[w]) for w in analogs[:-1]])[cols],
                           np.concatenate([Y[:, widx[w]] for w in analogs[:-1]]))
resid = yl - np.clip(m_l.predict(Xl[cols]), 0, None)
q80 = float(np.quantile(resid, 0.8))
res['interval'] = {'method': 'additive empirical q80 of held-out residuals (test 2026-08-03)', 'q80_add_units': round(q80, 2)}

out = keys.copy()
out['wk_start'] = '2026-11-02'
out['fcst_point'] = np.round(pred, 2)
out['fcst_q80'] = np.round(np.clip(pred + q80, 0, None), 2)
out['method'] = 'ridge_lags_v1' if gate else 'fallback_' + best_baseline
if not gate:
    out['fcst_point'] = Xf[best_baseline].round(2) if best_baseline in Xf else out['fcst_point']
out['prediction_origin'] = '2026-10-19'
out['unit'] = 'EA/week'
base = sql("select site_id, item_id, qty_fcst as base_fcst from fcst_weekly where wk_start='2026-11-02'")
out = out.merge(base, on=['site_id', 'item_id'], how='left')
assert out['base_fcst'].notna().all() and not out.duplicated(['site_id', 'item_id']).any()
assert np.isfinite(out['fcst_point']).all() and (out['fcst_point'] >= 0).all()
out.to_csv(OUT / 'q4_forecast.csv', index=False)
res['forecast_totals'] = {'ridge_point': int(out['fcst_point'].sum()), 'ridge_q80': int(out['fcst_q80'].sum()),
                          'fcst_weekly_BASE_advisory': int(out['base_fcst'].sum()),
                          'naive_last_week': int(Xf['last'].sum()), 'same_week_last_cycle_lag13': int(Xf['lag13'].sum()),
                          'same_week_last_year_lag52': int(Xf['lag52'].sum())}
# how BASE would have scored is unknowable (no BASE history); report its ratio to our point forecast instead
res['base_vs_ridge_ratio'] = round(out['base_fcst'].sum() / out['fcst_point'].sum(), 3)
write_json('q4_forecast.json', res)
print(summ); print(res['forecast_totals'], res['quality_gate'])
