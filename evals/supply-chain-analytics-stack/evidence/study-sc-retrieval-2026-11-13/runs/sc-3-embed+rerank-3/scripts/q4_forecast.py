# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast for weeks 2026-10-26 (h=1) and 2026-11-02 (h=2) per site x item from sales_hist_wk.

History: 104 complete weeks (2024-10-28 .. 2026-10-19) per site-item. Aggregate sales follow a 13-week
(quarterly) sawtooth: a ~15% level drop in the first week of each cycle (2025-01-27, 04-28, 07-28, 10-27,
2026-01-26, 04-27, 07-27), then steady growth. The period P is detected from the data, and the next drop falls
on 2026-10-26, so both target weeks sit just after a cycle reset.
Candidates (evaluated on held-out origins, WAPE), with P the detected period:
  MA4   - mean of last 4 weeks (level)
  SN    - seasonal naive y[t+h-P]
  SNG   - seasonal naive x cycle growth: y[t+h-P] * sum(y[t-3..t]) / sum(y[t-P-3..t-P])
  HGB   - sklearn HistGradientBoosting (CPU control for cuML) on lag/seasonal features, trained only on targets
          before each test origin
Also compared: fcst_weekly BASE (advisory; can only be compared at the target week, not back-tested).
"Where history supports it": the selected model is used when the series is active (>=10 non-zero of last 13 weeks
and non-zero sums in both 4-week windows); otherwise the candidate with the lowest held-out WAPE on such series, labelled as fallback.
"""
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from common import OUT, q, dump, backend

s = q('select site_id,item_id,wk_start,qty_sold from sales_hist_wk')
weeks = np.sort(s.wk_start.unique()); T = len(weeks)
wk_ix = {w: i for i, w in enumerate(weeks)}
keys = s[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
kid = pd.MultiIndex.from_frame(keys)
s['r'] = kid.get_indexer(pd.MultiIndex.from_frame(s[['site_id', 'item_id']]))
Y = np.full((len(keys), T), np.nan, dtype=np.float32)
Y[s.r.values, s.wk_start.map(wk_ix).values] = s.qty_sold.values
assert not np.isnan(Y).any(), 'gaps in weekly history'
del s
tot = Y.sum(0)
drops = np.where(np.diff(tot) < -0.1 * tot[:-1])[0] + 1
P = int(np.median(np.diff(drops)))
assert P > 4


def ma4(t): return Y[:, t - 3:t + 1].mean(1)
def sn(t, h): return Y[:, t + h - P]
def sng(t, h):
    num, den = Y[:, t - 3:t + 1].sum(1), Y[:, t - P - 3:t - P + 1].sum(1)
    return np.where(den > 0, Y[:, t + h - P] * num / np.maximum(den, 1), ma4(t))


def feats(t, h):
    pos = ((t + h) - drops[0]) % P  # position of the target week in the detected cycle
    return np.column_stack([ma4(t), Y[:, t], Y[:, t - 12:t + 1].mean(1), Y[:, t + h - P], Y[:, t + h - P - 1],
                            Y[:, t - P - 3:t - P + 1].mean(1), Y[:, t + h - 2 * P], np.full(len(Y), h), np.full(len(Y), pos)])


def wape(p, a): return float(np.abs(p - a).sum() / a.sum())
def bias(p, a): return float(p.sum() / a.sum() - 1)


def supported(t):
    nz = (Y[:, t - 12:t + 1] > 0).sum(1)
    return (nz >= 10) & (Y[:, t - 3:t + 1].sum(1) > 0) & (Y[:, t - P - 3:t - P + 1].sum(1) > 0)


# --- held-out evaluation. For each test origin the HGB model is refit on targets <= origin only (no leakage).
# Cycle-reset origins (last week of a cycle) are the analog of the decision; in-cycle origins are a control.
rng = np.random.default_rng(0)
evals = []
last_in_cycle = [d - 1 for d in drops if d - 1 >= 2 * P + 4]          # origins whose h=1 target is a reset week
test_origins = [(t, h) for t in last_in_cycle for h in (1, 2)] + [(T - 1 - 4, 2), (T - 1 - 2, 1), (T - 1 - 3, 2)]
train_rows = rng.choice(len(Y), 40000, replace=False)
models = {}


def fit_hgb(cut):
    X, y = [], []
    for t in range(2 * P + 3, cut):
        for h in (1, 2):
            if t + h <= cut:
                X.append(feats(t, h)[train_rows]); y.append(Y[train_rows, t + h])
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(np.vstack(X), np.concatenate(y))


for t, h in test_origins:
    if t not in models:
        models[t] = fit_hgb(t)
    a = Y[:, t + h]; sup = supported(t)
    preds = {'MA4': ma4(t), 'SN': sn(t, h), 'SNG': sng(t, h), 'HGB': np.clip(models[t].predict(feats(t, h)), 0, None)}
    for m, p in preds.items():
        evals.append({'origin_week': weeks[t], 'target_week': weeks[t + h], 'h': h, 'model': m,
                      'origin_type': 'cycle_end (decision analog)' if t in last_in_cycle else 'in_cycle (control)',
                      'wape_all': wape(p, a), 'wape_supported': wape(p[sup], a[sup]),
                      'wape_unsupported': wape(p[~sup], a[~sup]) if (~sup).any() else None,
                      'bias_all': bias(p, a), 'n_unsupported': int((~sup).sum())})
ev = pd.DataFrame(evals); ev.to_csv(OUT / 'q4_forecast_backtest.csv', index=False)
score = ev[ev.origin_type.str.startswith('cycle_end')].groupby('model').wape_supported.mean()
control = ev[ev.origin_type.str.startswith('in_cycle')].groupby('model').wape_supported.mean()
best = score.idxmin()
fb_score = ev[ev.origin_type.str.startswith('cycle_end')].groupby('model').wape_unsupported.mean()
fb = fb_score.drop(best).idxmin() if len(fb_score) > 1 else 'MA4'
hgb = fit_hgb(T - 1)

# --- production forecast from origin = last week (2026-10-19)
t0 = T - 1
sup0 = supported(t0)
out = []
for h, wk in ((1, '2026-10-26'), (2, '2026-11-02')):
    allp = {'SNG': sng(t0, h), 'MA4': ma4(t0), 'SN': sn(t0, h), 'HGB': np.clip(hgb.predict(feats(t0, h)), 0, None)}
    f = np.where(sup0, allp[best], allp[fb])
    out.append(pd.DataFrame({'site_id': keys.site_id, 'item_id': keys.item_id, 'target_week': wk, 'h': h,
                             'fcst': f.round(2), 'method': np.where(sup0, best, fb + '_fallback'),
                             'fallback_reason': np.where(sup0, '', 'insufficient recent history (<10 non-zero of 13 wks or zero window)'),
                             'origin': weeks[t0], 'unit': 'EA/week'}))
fc = pd.concat(out, ignore_index=True)
assert fc.fcst.notna().all() and (fc.fcst >= 0).all() and not fc.duplicated(['site_id', 'item_id', 'target_week']).any()
base = q("select site_id,item_id,wk_start as target_week,qty_fcst from fcst_weekly where wk_start='2026-11-02'")
fc = fc.merge(base, on=['site_id', 'item_id', 'target_week'], how='left').rename(columns={'qty_fcst': 'base_advisory'})
fc.to_parquet(OUT / 'q4_forecast.parquet')
h2 = fc[fc.h == 2]
dump('q4_forecast_summary.json', {
    'backend': f'{backend()}; scikit-learn {sklearn.__version__} HistGradientBoosting, CPU control for cuML',
    'history_weeks': T, 'first_week': weeks[0], 'last_week': weeks[-1], 'cycle_period_weeks': P,
    'cycle_reset_weeks': [weeks[d] for d in drops], 'next_reset_week': '2026-10-26' if (T - drops[-1]) % P == 0 else 'not at T',
    'aggregate_reset_steps': [round(float(tot[d] / tot[d - 1]), 4) for d in drops],
    'mean_wape_supported_cycle_end_origins': score.round(4).to_dict(), 'mean_wape_supported_in_cycle_control': control.round(4).to_dict(),
    'selected_model': best, 'fallback_model': fb, 'fallback_mean_wape_unsupported_cycle_end': fb_score.round(3).to_dict(),
    'fallback_caveat': 'sparse/intermittent series are poorly predicted by every candidate (WAPE > 1); treat as low confidence', 'selection_rule': 'lowest mean WAPE on held-out cycle-end origins (the decision analog)',
    'series': len(keys), 'supported_series': int(sup0.sum()), 'fallback_series': int((~sup0).sum()),
    'total_fcst_2026-10-26': float(fc[fc.h == 1].fcst.sum()), 'total_fcst_2026-11-02': float(h2.fcst.sum()),
    'total_BASE_advisory_2026-11-02': float(h2.base_advisory.sum()),
    'last_actual_week_total': float(Y[:, -1].sum()), 'ma4_total': float(ma4(t0).sum()),
    'handoff': {'keys': ['site_id', 'item_id', 'target_week'], 'unit': 'EA/week', 'origin': weeks[t0], 'file': 'outputs/q4_forecast.parquet'}})
print(ev.to_string()); print(score, control, best, P, sup0.sum(), h2.fcst.sum(), h2.base_advisory.sum())
