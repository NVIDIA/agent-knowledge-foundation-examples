# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for week 2026-11-02 per site and item from sales_hist_wk, backtested on held-out weeks.
Methods: naive, MA4, 13-week-cycle seasonal with level adjustment, 52-week seasonal with YoY growth, pooled
scikit-learn GBM (CPU control for cuML). BASE (fcst_weekly) cannot be backtested (future weeks only) and is
compared to the history-based forecast instead."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from common import DATA, OUT, backend, q, write_json

BACKEND = backend('sklearn')
sh = pd.read_csv(DATA / 'csv' / 'sales_hist_wk.csv', dtype={'site_id': 'int32', 'item_id': 'int32', 'qty_sold': 'int32'})
weeks = np.sort(sh.wk_start.unique())
W0 = pd.Timestamp(weeks[0])
assert len(weeks) == 104 and (pd.to_datetime(weeks).to_series().diff().dropna().dt.days == 7).all()
sh['w'] = ((pd.to_datetime(sh.wk_start) - W0).dt.days // 7).astype('int16')
keys = sh[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
keys['k'] = np.arange(len(keys))
sh = sh.merge(keys, on=['site_id', 'item_id'])
Y = np.full((len(keys), 104), np.nan, dtype='float32')
Y[sh.k.values, sh.w.values] = sh.qty_sold.values
del sh
coverage_complete = float(np.isfinite(Y).all(axis=1).mean())
Y = np.nan_to_num(Y)

# 13-week cycle check from aggregate (observed sawtooth)
agg = Y.sum(axis=0)
drops = [int(i) for i in np.where(np.diff(agg) / agg[:-1] < -0.08)[0] + 1]
TARGET = int((pd.Timestamp('2026-11-02') - W0).days // 7)  # = 105, horizon 2 from last observed week 103


def feats(t):
    """Features for target week t using data up to origin o = t-2 (horizon 2, as for 2026-11-02 from 2026-10-19)."""
    o = t - 2
    ma13 = Y[:, o - 12:o + 1].mean(1)
    ma13p = Y[:, o - 25:o - 12].mean(1)
    ma52p = Y[:, o - 63:o - 51].mean(1) if o - 63 >= 0 else np.full(len(Y), np.nan)
    return pd.DataFrame({'last': Y[:, o], 'ma4': Y[:, o - 3:o + 1].mean(1), 'ma13': ma13,                          'lag13': Y[:, t - 13], 'lag26': Y[:, t - 26], 'lag52': Y[:, t - 52] if t - 52 >= 0 else np.nan,
                         'growth13': np.where(ma13p > 0, ma13 / np.maximum(ma13p, 1e-9), 1.0),
                         'yoy': np.where(ma52p > 0, Y[:, o - 12:o + 1].sum(1) / np.maximum(Y[:, o - 64:o - 51].sum(1), 1e-9), 1.0)
                         if o - 64 >= 0 else 1.0,
                         'cycle_pos': t % 13})


def rules(F):
    return {'naive_last': F['last'].values, 'ma4': F.ma4.values,
            'seasonal13_level': (F.lag13 * F.growth13).values,
            'seasonal52_yoy': (F.lag52 * F.yoy).values}


ML_COLS = ['last', 'ma4', 'ma13', 'lag13', 'lag26', 'growth13', 'cycle_pos']
rng = np.random.default_rng(0)


def ml_xy(ts, n_per=20000):
    X, y = [], []
    for t in ts:
        idx = rng.choice(len(Y), n_per, replace=False)
        F = feats(t).iloc[idx]
        X.append((F[ML_COLS].div(F.ma13.clip(lower=1), axis=0)).assign(cycle_pos=F.cycle_pos, ma13=np.log1p(F.ma13)))
        y.append(Y[idx, t] / F.ma13.clip(lower=1).values)
    return pd.concat(X), np.concatenate(y)


def ml_pred(model, F):
    X = F[ML_COLS].div(F.ma13.clip(lower=1), axis=0).assign(cycle_pos=F.cycle_pos, ma13=np.log1p(F.ma13))
    return model.predict(X) * F.ma13.clip(lower=1).values


def wape(p, a):
    return float(np.abs(p - a).sum() / a.sum())


# ---- temporal split: train targets weeks 28..91, test 92..103 (last 12 observed weeks, all horizon-2) ----
TEST = list(range(92, 104))
TRAIN = list(range(28, 92))
Xtr, ytr = ml_xy(TRAIN)
gbm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0).fit(Xtr, ytr)
bt_rows, per_si_err, per_si_act = [], np.zeros(len(Y)), np.zeros(len(Y))
for t in TEST:
    F = feats(t)
    preds = rules(F)
    preds['gbm_pooled'] = ml_pred(gbm, F)
    a = Y[:, t]
    for m, p in preds.items():
        bt_rows.append({'target_week': str(pd.Timestamp(W0) + pd.Timedelta(weeks=t))[:10], 'cycle_pos': t % 13, 'method': m,
                        'wape': wape(p, a), 'bias': float((p.sum() - a.sum()) / a.sum())})
    per_si_err += np.abs(preds['gbm_pooled'] - a)
    per_si_act += a
bt = pd.DataFrame(bt_rows)
bt.to_csv(OUT / 'q4_backtest.csv', index=False)
summary_bt = bt.groupby('method').agg(wape_mean=('wape', 'mean'), bias_mean=('bias', 'mean')).sort_values('wape_mean')
pos1 = bt[bt.cycle_pos == 1].set_index('method')[['target_week', 'wape', 'bias']]
best = summary_bt.index[0]

# ---- refit on all observed targets and forecast 2026-11-02 ----
Xall, yall = ml_xy(list(range(28, 104)))
gbm_all = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0).fit(Xall, yall)
F = feats(TARGET)
fc = keys.copy()
fc['fc_gbm'] = np.maximum(ml_pred(gbm_all, F), 0)
for m, p in rules(F).items():
    fc[f'fc_{m}'] = np.maximum(p, 0)
fc['fc_hist'] = fc[f'fc_{best}'] if best != 'gbm_pooled' else fc.fc_gbm
# history support: sold in >=39 of last 52 weeks and held-out WAPE (12 weeks) <= 0.5 for the site-item
nz52 = (Y[:, -52:] > 0).sum(1)
si_wape = np.where(per_si_act > 0, per_si_err / np.maximum(per_si_act, 1e-9), np.inf)
fc['nonzero_weeks_52'] = nz52
fc['backtest_wape_site_item'] = si_wape
fc['history_supported'] = (nz52 >= 39) & (si_wape <= 0.5)
base = q("select site_id, item_id, qty_fcst as fc_base from fcst_weekly where wk_start='2026-11-02'")
fc = fc.merge(base, on=['site_id', 'item_id'], how='left')
# BASE is uncorrelated with history at site-item level (see base_vs_history), so it is NOT used as a fallback:
# site-items without history support get no advisory forecast tier (firm orders still drive their allocation).
fc['fc_used'] = np.where(fc.history_supported, fc.fc_hist.round(), 0).astype(int)
fc['fc_source'] = np.where(fc.history_supported, f'history model ({best})', 'none: history insufficient (BASE not used)')
fc.drop(columns='k').to_csv(OUT / 'q4_forecast_2026-11-02.csv', index=False)

corr = float(np.corrcoef(fc.fc_hist, fc.fc_base.fillna(0))[0, 1])
out = {'backend': BACKEND, 'target_week': '2026-11-02', 'horizon_weeks_from_last_observed': 2,
       'history': {'site_items': len(keys), 'weeks': 104, 'first_week': str(weeks[0]), 'last_week': str(weeks[-1]),
                   'complete_share': coverage_complete, 'aggregate_cycle_drop_week_indices': drops,
                   'cycle_note': '13-week sawtooth: aggregate drops ~15% every 13 weeks (next reset week 2026-10-26), grows ~1.5%/week within cycle; 2026-11-02 is cycle position 1'},
       'split': {'train_target_weeks': [str(W0 + pd.Timedelta(weeks=int(t)))[:10] for t in (TRAIN[0], TRAIN[-1])],
                 'test_target_weeks': [str(W0 + pd.Timedelta(weeks=int(t)))[:10] for t in (TEST[0], TEST[-1])],
                 'horizon': 2, 'leakage_check': 'features use weeks <= target-2 only; train targets end before first test target'},
       'backtest_mean_over_12_weeks': summary_bt.round(4).reset_index().to_dict(orient='records'),
       'backtest_cycle_position_1_week': pos1.round(4).reset_index().to_dict(orient='records'),
       'selected_method': best,
       'forecast_totals_2026-11-02': {'history_model': float(fc.fc_hist.sum()), 'gbm': float(fc.fc_gbm.sum()),
                                     'BASE_fcst_weekly': float(fc.fc_base.sum()), 'used': int(fc.fc_used.sum()),
                                     'last_observed_week_2026-10-19': float(Y[:, 103].sum())},
       'base_vs_history': {'corr_site_item': round(corr, 4), 'ratio_total_base_to_history': round(float(fc.fc_base.sum() / fc.fc_hist.sum()), 4)},
       'support': {'history_supported_site_items': int(fc.history_supported.sum()), 'no_forecast_history_insufficient': int((~fc.history_supported).sum()), 'base_used': 0}}
write_json('q4_forecast.json', out)
print(summary_bt); print(pos1); print(out['forecast_totals_2026-11-02']); print(out['base_vs_history']); print(out['support']); print(drops)
