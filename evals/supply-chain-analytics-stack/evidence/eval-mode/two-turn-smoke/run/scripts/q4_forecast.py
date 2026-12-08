# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: what might demand be? Rolling-origin backtest of simple and ML forecasts on weekly sales history,
then a forecast for the week of 2026-11-02 (h=2 from the last complete week 2026-10-19).

The vendor BASE forecast (fcst_weekly) cannot be backtested (no history of past BASE forecasts); it is compared
against recent sales and against the selected model, and kept as advisory only.
scikit-learn is the CPU control for cuML.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from common import FCST_WEEK, OUT, backend, firm_due, load, write_csv, write_json

sales = load('sales_hist_wk')
fc = load('fcst_weekly')
P = sales.pivot_table(index=['site_id', 'item_id'], columns='wk_start', values='qty_sold')
weeks = list(P.columns)
Y = P.values.astype(float)               # series x weeks
n, T = Y.shape
assert not np.isnan(Y).any(), 'gaps in history'
H = 2                                    # 2026-10-19 -> 2026-11-02
SEASON = 13


def f_naive(t, h): return Y[:, t]
def f_ma4(t, h): return Y[:, t - 3:t + 1].mean(1)
def f_ma8(t, h): return Y[:, t - 7:t + 1].mean(1)


def f_seasonal(t, h):
    """Seasonal (13-week) naive, scaled by recent level vs the same weeks one season earlier."""
    s = t + h - SEASON
    ratio = Y[:, t - 3:t + 1].mean(1) / Y[:, t - 3 - SEASON:t + 1 - SEASON].mean(1)
    return Y[:, s] * ratio


def feats(t, h):
    """Features known at origin t for target t+h (no future values)."""
    cols = [Y[:, t - k] for k in range(4)] + [Y[:, t - 3:t + 1].mean(1), Y[:, t - 7:t + 1].mean(1)]
    s = t + h - SEASON
    cols.append(Y[:, s] if s >= 0 else np.full(n, np.nan))
    cols.append(Y[:, s - 1] if s - 1 >= 0 else np.full(n, np.nan))
    return np.column_stack(cols)


def f_gbr(t, h):
    """Pooled gradient boosting, trained only on targets observed at or before origin t, predicting ratio to MA4."""
    Xs, ys = [], []
    for o in range(7, t - h + 1):
        Xs.append(feats(o, h)); ys.append(Y[:, o + h] / Y[:, o - 3:o + 1].mean(1))
    X = np.vstack(Xs); y = np.concatenate(ys)
    X = X / X[:, [4]]  # scale-free features (relative to MA4)
    m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=3, random_state=0)
    m.fit(X, y)
    Xt = feats(t, h); base = Xt[:, 4]
    return m.predict(Xt / Xt[:, [4]]) * base


METHODS = {'naive_last': f_naive, 'ma4': f_ma4, 'ma8': f_ma8, 'seasonal13_scaled': f_seasonal, 'gbr_pooled': f_gbr}
origins = list(range(17, T - H))          # first origin with >= 8 weeks of training targets for every method
rows = []
series_err = {k: np.zeros(n) for k in METHODS}
series_act = np.zeros(n)
for t in origins:
    series_act += Y[:, t + H]
    actual = Y[:, t + H]
    for name, f in METHODS.items():
        pred = f(t, H)
        series_err[name] += np.abs(pred - actual)
        rows.append({'origin': weeks[t], 'target_week': weeks[t + H], 'method': name,
                     'abs_err': float(np.abs(pred - actual).sum()), 'err': float((pred - actual).sum()),
                     'actual': float(actual.sum())})
bt = pd.DataFrame(rows)
write_csv(bt, 'q4_backtest_by_origin.csv', 'cuML')
score = bt.groupby('method').agg(abs_err=('abs_err', 'sum'), err=('err', 'sum'), actual=('actual', 'sum'))
score['wape_pct'] = (100 * score.abs_err / score.actual).round(2)
score['bias_pct'] = (100 * score.err / score.actual).round(2)
score = score.sort_values('wape_pct')
# cycle-reset origins: targets 2026-07-27 / 2026-08-03 test the 13-week drop seen in history
reset_targets = ['2026-07-27', '2026-08-03']
reset_rows = []
for tw in reset_targets:
    tt = weeks.index(tw); t = tt - H
    for name, f in METHODS.items():
        if name == 'gbr_pooled' and t < 9:
            continue
        if name == 'seasonal13_scaled' and t - 3 - SEASON < 0:
            continue
        pred = f(t, H)
        reset_rows.append({'target_week': tw, 'method': name,
                           'wape_pct': round(100 * np.abs(pred - Y[:, tt]).sum() / Y[:, tt].sum(), 2),
                           'bias_pct': round(100 * (pred - Y[:, tt]).sum() / Y[:, tt].sum(), 2)})
reset = pd.DataFrame(reset_rows)

baseline = 'ma4'
best = score.index[0]
MATERIAL = 0.02  # a candidate must cut baseline WAPE by >= 2% (relative) to replace the simpler baseline
gate = score.loc[best, 'wape_pct'] <= (1 - MATERIAL) * score.loc[baseline, 'wape_pct']
chosen = best if gate else baseline

# ---- forecast the week of 2026-11-02 from origin 2026-10-19 (index T-1)
t0 = T - 1
assert weeks[t0] == '2026-10-19'
preds = {name: f(t0, H) for name, f in METHODS.items()}
out = P.index.to_frame(index=False)
for name, v in preds.items():
    out[f'fc_{name}'] = v
out['forecast_units'] = np.round(np.clip(preds[chosen], 0, None), 1)
out['method'] = chosen
out['prediction_origin'] = weeks[t0]
out['target_week'] = FCST_WEEK
out['unit'] = 'EA per week'
out['evidence_class'] = 'model estimate (advisory), not firm demand'
base = fc[fc.wk_start == FCST_WEEK].rename(columns={'qty_fcst': 'base_fcst_vendor'})[['site_id', 'item_id',
                                                                                       'base_fcst_vendor']]
out = out.merge(base, on=['site_id', 'item_id'], how='left', validate='one_to_one')
out['last4_mean'] = Y[:, t0 - 3:t0 + 1].mean(1)
out['backtest_wape_pct_chosen'] = np.round(100 * series_err[chosen] / series_act, 1)
out['history_supports'] = out.backtest_wape_pct_chosen <= 35.0   # declared threshold for 'history supports it'
# Key-set checks (forecast-to-optimization contract)
assert not out.duplicated(['site_id', 'item_id']).any() and np.isfinite(out.forecast_units).all()
fd = firm_due()
no_hist = fd.merge(out[['site_id', 'item_id']], how='left', indicator=True)
no_hist = no_hist[no_hist._merge == 'left_only']
write_csv(out, 'q4_forecast_week_2026-11-02.csv', 'cuML')

corr_base = float(np.corrcoef(out.base_fcst_vendor, out.last4_mean)[0, 1])
corr_model = float(np.corrcoef(out.forecast_units, out.last4_mean)[0, 1])
summary = {
    'backend': backend('cuML'),
    'task': 'weekly units per site-item, horizon 2 weeks (origin 2026-10-19 -> week 2026-11-02)',
    'history': {'series': n, 'weeks': T, 'first': weeks[0], 'last': weeks[-1], 'gaps': 0,
                'zero_weeks': int((Y == 0).sum())},
    'backtest': {'origins': [weeks[o] for o in origins], 'horizon_weeks': H,
                 'scores': score.reset_index().to_dict(orient='records'),
                 'cycle_reset_check': reset.to_dict(orient='records'),
                 'baseline': baseline, 'best': best, 'gate_beats_baseline': bool(gate), 'chosen': chosen},
    'forecast_total_week_2026-11-02': {k: round(float(v.sum()), 1) for k, v in preds.items()},
    'chosen_total': round(float(out.forecast_units.sum()), 1),
    'vendor_BASE_total_week_2026-11-02': int(out.base_fcst_vendor.sum()),
    'last4_mean_total': round(float(out.last4_mean.sum()), 1),
    'corr_vendor_BASE_vs_recent_sales': round(corr_base, 3),
    'corr_chosen_vs_recent_sales': round(corr_model, 3),
    'vendor_BASE_ratio_to_recent_sales_quantiles': (out.base_fcst_vendor / out.last4_mean)
    .quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(2).to_dict(),
    'materiality_rule': 'replace baseline only if WAPE improves >= 2% relative',
    'series_history_supports_count': int(out.history_supports.sum()),
    'series_backtest_wape_quantiles': out.backtest_wape_pct_chosen.quantile([0.1, 0.5, 0.9]).to_dict(),
    'weak_series': out.loc[~out.history_supports, ['site_id', 'item_id', 'backtest_wape_pct_chosen']].to_dict(orient='records'),
    'seasonal_note': 'Aggregate sales show a 13-week ramp with a reset at 2026-07-27; if it repeats, the next reset '
                     'is 2026-10-26 and MA4 over-forecasts week 2026-11-02 (MA4 bias at the last reset: see '
                     'cycle_reset_check). The seasonal model could not be tested at a reset (one prior cycle only), '
                     'so it is carried as a sensitivity, not the base.',
    'firm_due_site_items_without_history': no_hist[['site_id', 'item_id', 'firm_due']].to_dict(orient='records'),
}
write_json(OUT / 'q4_forecast_summary.json', summary)
print(score); print(reset); print(summary['forecast_total_week_2026-11-02'], summary['vendor_BASE_total_week_2026-11-02'],
                                  corr_base, corr_model, chosen)
