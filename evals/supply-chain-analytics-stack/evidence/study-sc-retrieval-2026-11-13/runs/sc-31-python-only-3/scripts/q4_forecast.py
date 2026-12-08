# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: What might demand be? Weekly site-item forecast for the need-by week (wk 2026-11-02) from sales_hist_wk,
with a time-ordered backtest against naive baselines. scikit-learn Ridge is the CPU control for cuML Ridge.
The warehouse BASE forecast (fcst_weekly) is advisory and cannot be backtested (future weeks only); it is compared."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge

from common import OUT, backend, sql, write_json

BK = backend()
FIRST = '2024-10-28'  # full history
hist = sql('select site_id, item_id, wk_start, qty_sold from sales_hist_wk where wk_start >= ?', (FIRST,))
weeks = np.sort(hist.wk_start.unique())
W = len(weeks)
keys = hist[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
keys['k'] = np.arange(len(keys))
hist = hist.merge(keys, on=['site_id', 'item_id'])
widx = {w: i for i, w in enumerate(weeks)}
Y = np.full((len(keys), W), np.nan, dtype='float32')
Y[hist.k.to_numpy(), hist.wk_start.map(widx).to_numpy()] = hist.qty_sold.to_numpy()
assert not np.isnan(Y).any(), 'gaps in weekly history'
del hist
week_ts = pd.to_datetime(weeks)
LAST = week_ts[-1]                       # 2026-10-19, last complete week as of 2026-10-26
H = 2                                    # target week 2026-11-02 is 2 weeks after the last observed week


def feats(last):
    """Features known at end of week index `last` for target week last+H."""
    t = last + H
    f = {'m4': Y[:, last - 3:last + 1].mean(1), 'm8': Y[:, last - 7:last + 1].mean(1),
         'm13': Y[:, last - 12:last + 1].mean(1), 'm26': Y[:, last - 25:last + 1].mean(1),
         'ly_t': Y[:, t - 52], 'ly_m4': Y[:, last - 52 - 3:last - 52 + 1].mean(1),
         'ly_next': Y[:, t - 52 - 1:t - 52 + 2].mean(1)}
    f['ly_ratio'] = f['ly_next'] / np.maximum(f['ly_m4'], 1.0)
    f['m4_x_lyr'] = f['m4'] * np.clip(f['ly_ratio'], 0.5, 2.0)
    f['trend'] = f['m4'] - f['m13']
    # 13-week (quarterly) cycle: sales step down in the first week of each quarter (2025-10-27, 2026-01-26, ...)
    f['q_t'] = Y[:, t - 13]
    f['q_m4'] = Y[:, last - 13 - 3:last - 13 + 1].mean(1)
    f['q_ratio'] = f['q_t'] / np.maximum(f['q_m4'], 1.0)
    f['m4_x_qr'] = f['m4'] * np.clip(f['q_ratio'], 0.5, 2.0)
    return pd.DataFrame(f)


FEATS = ['m4', 'm8', 'm13', 'm26', 'ly_t', 'm4_x_lyr', 'q_t', 'm4_x_qr', 'trend']
min_last = 52 + 3 + 1  # need a year back plus 4 weeks
# time-ordered split: train targets up to 2026-06-29 (covers the 2026-01-26 and 2026-04-27 quarter steps),
# validation targets 2026-07-06 .. 2026-10-19 (covers the 2026-07-27 step; 2026-08-03 is the analog of 2026-11-02)
tgt_val = [i for i in range(W) if week_ts[i] >= pd.Timestamp('2026-07-06')]
tgt_tr = [i for i in range(min_last + H, W) if week_ts[i] <= pd.Timestamp('2026-06-29')]


def stack(targets, sample=None, seed=0):
    rng = np.random.default_rng(seed)
    X, y, kk = [], [], []
    for t in targets:
        idx = np.arange(len(keys)) if sample is None else rng.choice(len(keys), sample, replace=False)
        f = feats(t - H).iloc[idx]
        X.append(f); y.append(Y[idx, t]); kk.append(np.full(len(idx), t))
    return pd.concat(X, ignore_index=True), np.concatenate(y), np.concatenate(kk)


Xtr, ytr, _ = stack(tgt_tr, sample=20000)
model = Ridge(alpha=1.0).fit(Xtr[FEATS], ytr)
Xva, yva, tva = stack(tgt_val)


def wape(p, y):
    return float(np.abs(p - y).sum() / y.sum())


preds = {'naive_m4': Xva.m4.to_numpy(), 'seasonal_naive_ly': Xva.ly_t.to_numpy(),
         'm4_x_last_year_ratio': Xva.m4_x_lyr.to_numpy(), 'seasonal_naive_13wk': Xva.q_t.to_numpy(),
         'm4_x_quarter_ratio': Xva.m4_x_qr.to_numpy(), 'ridge': np.clip(model.predict(Xva[FEATS]), 0, None)}
metrics = {k: {'wape': round(wape(p, yva), 4), 'bias': round(float((p - yva).sum() / yva.sum()), 4)}
           for k, p in preds.items()}
post = np.isin(tva, [widx[w] for w in weeks if str(w)[:10] in ('2026-07-27', '2026-08-03')])
for k, p in preds.items():
    metrics[k]['wape_quarter_step_weeks'] = round(wape(p[post], yva[post]), 4)
    metrics[k]['bias_quarter_step_weeks'] = round(float((p[post] - yva[post]).sum() / yva[post].sum()), 4)
best = min(metrics, key=lambda k: metrics[k]['wape'])

# where does history support a forecast? per-series validation error of the chosen model vs naive
err = pd.DataFrame({'k': np.tile(np.arange(len(keys)), len(tgt_val)), 'y': yva, 'p': preds[best],
                    'n': preds['naive_m4']})
per = err.groupby('k').agg(y=('y', 'sum'), ae=('p', 'size'))
per['ae'] = (err.p - err.y).abs().groupby(err.k).sum()
per['wape'] = per.ae / per.y.where(per.y > 0)
recent = Y[:, -13:]
zero_frac = (recent == 0).mean(1)
supported = (zero_frac <= 0.25) & (recent.mean(1) >= 2) & (per.wape.fillna(np.inf).to_numpy() <= 0.5)

# residual quantiles on validation (ratio y/p) -> P10/P90 interval, by series level band
ratio = (yva + 1) / (preds[best] + 1)
q10, q90 = np.quantile(ratio, [0.1, 0.9])

# final model: refit on most recent targets, forecast target week 2026-11-02 (index W-1+H)
tgt_all = [i for i in range(min_last + H, W)]
Xall, yall, _ = stack(tgt_all, sample=20000, seed=1)
final = Ridge(alpha=1.0).fit(Xall[FEATS], yall) if best == 'ridge' else None
F = feats(W - 1)
point = np.clip(final.predict(F[FEATS]), 0, None) if final is not None else F[best.replace('naive_', '')].to_numpy()
fc = keys[['site_id', 'item_id']].copy()
fc['target_week'] = '2026-11-02'
fc['prediction_origin'] = '2026-10-26'
fc['context_cutoff_week'] = str(LAST.date())
fc['fcst_point'] = point.round(1)
fc['fcst_p10'] = np.clip((point + 1) * q10 - 1, 0, None).round(1)
fc['fcst_p90'] = ((point + 1) * q90 - 1).round(1)
fc['history_supports'] = supported
fc['fallback_reason'] = np.where(supported, '', np.where(zero_frac > 0.25, 'intermittent or phased-out (>25% zero weeks in last 13)',
                                                       np.where(recent.mean(1) < 2, 'recent volume < 2/week',
                                                                'validation WAPE > 50%')))
fc['method'] = np.where(supported, f'{best} (sklearn {sklearn.__version__}, CPU control for cuML)',
                        'fallback: last-4-week mean (naive), advisory only')
fc.loc[~supported, 'fcst_point'] = F.m4.to_numpy()[~supported].round(1)
fc['unit'] = 'EA/week'
base = sql("select site_id, item_id, qty_fcst as base_fcst from fcst_weekly where wk_start = '2026-11-02'")
fc = fc.merge(base, on=['site_id', 'item_id'], how='left')
assert not fc.duplicated(['site_id', 'item_id']).any() and np.isfinite(fc.fcst_point).all() and (fc.fcst_point >= 0).all()
fc.to_parquet(OUT / 'q4_forecast_wk20261102.parquet', index=False)

# compare warehouse BASE forecast with recent actuals: is it informative?
b = fc.dropna(subset=['base_fcst'])
base_check = {'rows': len(b), 'corr_base_vs_last4_mean': round(float(np.corrcoef(b.base_fcst, F.m4.to_numpy()[b.index])[0, 1]), 4),
              'corr_model_vs_last4_mean': round(float(np.corrcoef(fc.fcst_point, F.m4)[0, 1]), 4),
              'base_total': int(b.base_fcst.sum()), 'model_total': int(fc.fcst_point.sum()),
              'last_week_actual_total': int(Y[:, -1].sum())}
# what would BASE have scored if used as a forecast of the last observed week? (it is flat vs history)
base_check['wape_if_base_were_last_week'] = round(wape(b.base_fcst.to_numpy(), Y[b.index, -1]), 4)

out = {'backend': BK, 'ml_backend': f'scikit-learn {sklearn.__version__} Ridge, CPU control for cuML',
       'history_weeks_loaded': W, 'first_week': str(week_ts[0].date()), 'last_week': str(LAST.date()),
       'series': len(keys), 'target_week': '2026-11-02', 'horizon_weeks': H,
       'split': {'train_targets': [str(week_ts[i].date()) for i in (tgt_tr[0], tgt_tr[-1])],
                 'validation_targets': [str(week_ts[i].date()) for i in (tgt_val[0], tgt_val[-1])],
                 'train_rows_sampled': len(ytr), 'validation_rows': len(yva)},
       'features': FEATS, 'coefficients': dict(zip(FEATS, map(float, model.coef_.round(4)))),
       'validation_metrics': metrics, 'selected': best,
       'interval_ratio_q10_q90': [round(float(q10), 4), round(float(q90), 4)],
       'history_supports_count': int(supported.sum()), 'fallback_count': int((~supported).sum()),
       'fallback_reasons': fc.loc[~fc.history_supports, 'fallback_reason'].value_counts().to_dict(),
       'forecast_total_point': int(fc.fcst_point.sum()), 'base_fcst_check': base_check}
write_json('q4_forecast_summary.json', out)
print(pd.DataFrame(metrics).T); print(best, out['history_supports_count'], out['fallback_reasons']); print(base_check)
