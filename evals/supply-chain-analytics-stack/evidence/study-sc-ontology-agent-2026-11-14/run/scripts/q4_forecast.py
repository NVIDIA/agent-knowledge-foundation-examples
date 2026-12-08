# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for the week of 2026-11-02 (the week the arriving units serve), backtested on history.
History (sales_hist_wk, 104 weeks to 2026-10-19) shows a 13-week sawtooth: every quarter the level drops ~13-15%
(2025-01-27, 04-28, 07-28, 10-27, 2026-01-26, 04-27, 07-27) and then grows; the next reset is due 2026-10-26, so
2026-11-02 is cycle week 1. Candidates are backtested at the same cycle position and horizon (h=2) on the last four
quarters. fcst_weekly (model BASE) is advisory and cannot be backtested (no past vintages); it is compared, not used.
Ridge = scikit-learn, CPU control for cuML Ridge."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge

from common import CSV, backend, load, save_csv, save_json

BK = backend('cuDF')
BKML = f'scikit-learn {sklearn.__version__} Ridge, CPU control for cuML'
h = pd.read_csv(CSV / 'sales_hist_wk.csv', engine='pyarrow')
h['wk'] = pd.to_datetime(h.wk_start)
weeks = np.sort(h.wk.unique())
W = len(weeks)
h['w'] = np.searchsorted(weeks, h.wk.values)
pairs = h[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
pairs['p'] = np.arange(len(pairs))
h = h.merge(pairs, on=['site_id', 'item_id'])
Y = np.zeros((len(pairs), W), dtype=np.float64)
Y[h.p.values, h.w.values] = h.qty_sold.values
total = Y.sum(0)
weekly = pd.DataFrame({'wk_start': pd.to_datetime(weeks).strftime('%Y-%m-%d'), 'units': total.astype(int),
                       'zero_series': (Y == 0).sum(0)})
weekly['wow_pct'] = (weekly.units.pct_change() * 100).round(1)
resets = weekly[weekly.wow_pct < -8].wk_start.tolist()
del h

TARGET = W + 1  # index of 2026-11-02 (W = 2026-10-26, last history index W-1 = 2026-10-19)
HZ = 2
BT = [TARGET - 13 * k for k in (1, 2, 3, 4)]  # 2026-08-03, 05-04, 02-02, 2025-11-03: same cycle position


def col(t):
    return Y[:, t] if 0 <= t < W else np.full(len(Y), np.nan)


def models(t):
    o = t - HZ
    ma4 = Y[:, o - 3:o + 1].mean(1)
    x = np.arange(8)
    yy = Y[:, o - 7:o + 1]
    slope = ((x - x.mean()) * (yy - yy.mean(1, keepdims=True))).sum(1) / ((x - x.mean()) ** 2).sum()
    trend = yy.mean(1) + slope * (7 + HZ - x.mean())
    sn13 = col(t - 13)
    shift = sn13 + (Y[:, o] - Y[:, o - 13])
    prev = Y[:, o - 16:o - 12].sum(1)
    ratio = np.where(prev > 0, sn13 * Y[:, o - 3:o + 1].sum(1) / np.maximum(prev, 1), sn13)
    return {'MA4': ma4, 'TREND8 (BASE-like)': np.maximum(trend, 0), 'SNAIVE13': sn13,
            'SN13_LEVEL_SHIFT': np.maximum(shift, 0), 'SN13_RATIO': ratio}


def feats(t):
    o = t - HZ
    return np.column_stack([Y[:, o], Y[:, o - 1], Y[:, o - 2], Y[:, o - 3], col(t - 13), col(t - 26), Y[:, o - 13],
                            Y[:, o - 14], Y[:, o - 26]])


def ridge_pred(t):
    tr = [t - 13 * k for k in (1, 2, 3) if t - 13 * k - HZ - 26 >= 0]
    X = np.vstack([feats(s) for s in tr])
    y = np.concatenate([Y[:, s] for s in tr])
    m = Ridge(alpha=1.0).fit(X, y)
    return np.maximum(m.predict(feats(t)), 0), len(tr)


item = load('dim_item')[['item_id', 'family_cd']]
fam = pairs.merge(item, on='item_id').family_cd.values
rows, abs_err = [], {}
for t in BT:
    preds = models(t)
    preds['RIDGE (cuML analog)'], ntr = ridge_pred(t)
    for name, pr in preds.items():
        e = pr - Y[:, t]
        rows.append({'target_wk': weekly.wk_start[t], 'model': name, 'wape': np.abs(e).sum() / Y[:, t].sum(),
                     'bias_pct': 100 * e.sum() / Y[:, t].sum(), 'train_targets': ntr if 'RIDGE' in name else None})
        abs_err.setdefault(name, np.zeros(len(Y)))
        abs_err[name] += np.abs(e)
bt = pd.DataFrame(rows)
summ = bt.groupby('model')[['wape', 'bias_pct']].mean().sort_values('wape')
best = summ.index[0]
act_bt = sum(Y[:, t] for t in BT)
series_wape = abs_err[best] / np.maximum(act_bt, 1)
fam_bt = pd.DataFrame({'family_cd': fam, 'err': abs_err[best], 'act': act_bt}).groupby('family_cd').sum()
fam_bt['wape'] = (fam_bt.err / fam_bt.act).round(4)

# final forecast for 2026-11-02
final = models(TARGET)
final['RIDGE (cuML analog)'] = ridge_pred(TARGET)[0]
fc = final[best]
nz13 = (Y[:, W - 13:] > 0).sum(1)
alive = Y[:, W - 4:].sum(1) > 0
supported = (nz13 >= 10) & alive & (series_wape <= 0.5)
reason = np.where(~alive, 'no sales in last 4 weeks', np.where(nz13 < 10, 'intermittent (<10 of 13 weeks nonzero)',
                                                                np.where(series_wape > 0.5, 'backtest WAPE > 50%', '')))
base = load('fcst_weekly')
base = base[base.wk_start == '2026-11-02'][['site_id', 'item_id', 'qty_fcst']].rename(columns={'qty_fcst': 'fc_base'})
out = pairs.drop(columns='p').assign(family_cd=fam, last_wk_sold=Y[:, W - 1].astype(int), fc_model=np.round(fc, 1),
                                      model=best, supported=supported, unsupported_reason=reason,
                                      backtest_wape=np.round(series_wape, 3))
out = out.merge(base, on=['site_id', 'item_id'], how='left')
save_csv(out, 'q4_forecast_site_item.csv', BK + '; ' + BKML)
save_csv(bt, 'q4_backtest.csv', BK + '; ' + BKML)
save_csv(weekly, 'q4_weekly_totals.csv', BK)

res = {'backend': BK, 'ml_backend': BKML, 'history_weeks': W, 'series': int(len(pairs)),
       'level_resets_detected': resets, 'next_reset_expected': '2026-10-26 (13 weeks after 2026-07-27) - assumption',
       'backtest_targets': [weekly.wk_start[t] for t in BT], 'horizon_weeks': HZ,
       'backtest_mean_by_model': summ.round(4).reset_index().to_dict('records'), 'chosen_model': best,
       'chosen_wape_by_family': fam_bt.wape.to_dict(),
       'forecast_2026_11_02': {'model_total': int(fc.sum()), 'model_total_supported': int(fc[supported].sum()),
                               'base_total': int(out.fc_base.sum()),
                               'base_total_on_dead_series': int(out.fc_base[~alive].sum()),
                               'all_models_total': {k: int(np.nansum(v)) for k, v in final.items()},
                               'last_actual_week_2026_10_19': int(total[-1])},
       'support': {'supported': int(supported.sum()), 'unsupported': int((~supported).sum()),
                   'reasons': pd.Series(reason[~supported]).value_counts().to_dict()},
       'by_family': out.groupby('family_cd')[['fc_model', 'fc_base', 'last_wk_sold']].sum().round(0).reset_index().to_dict('records')}
save_json('q4_forecast_summary.json', res)
print(resets); print(bt.pivot(index='model', columns='target_wk', values='wape').round(3)); print(summ)
print(res['forecast_2026_11_02']); print(res['support']); print(fam_bt)
