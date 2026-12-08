# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast per site-item for weeks 2026-11-02 (h=2) and 2026-11-09 (h=3) from sales_hist_wk.

Last observed week 2026-10-19 (as-of 2026-10-26; week 10-26 not yet closed) -> 11-02 is h=2.
Candidates (same information boundary, rolling-origin holdout, h=2 and h=3):
  naive1, ma4, ma8, seasonal (same week last year x trailing 8-wk YoY ratio), trend13 (OLS slope over 13 wks),
  ridge (sklearn Ridge on lag features; CPU control for cuML Ridge), trained on origins whose targets end before
  the first test origin.
'History supports it' (forecast eligibility): >=52 weeks of history AND sold in >=10 of the last 13 weeks.
Other series are not forecast (no discretionary tier); they still receive firm-order allocation.
Advisory fcst_weekly (model_cd BASE) is compared, not used: it is not backtestable (future weeks only).
"""
import json, time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import sklearn
from common import *

t0 = time.time()
s = q('select site_id, item_id, wk_start, qty_sold from sales_hist_wk')
weeks = np.sort(s.wk_start.unique())
s['w'] = np.searchsorted(weeks, s.wk_start)
keys = s[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
keys['r'] = np.arange(len(keys))
s = s.merge(keys, on=['site_id', 'item_id'])
X = np.full((len(keys), len(weeks)), np.nan, dtype=np.float32)
X[s.r.values, s.w.values] = s.qty_sold.values
n_obs = np.isfinite(X).sum(1)
del s
T = len(weeks)
assert weeks[-1] == '2026-10-19', weeks[-1]


def feats(X, o):
    """Features using columns <= o only (o = index of last observed week)."""
    H = X[:, :o + 1]
    last = H[:, -1]
    ma4, ma8, ma13 = H[:, -4:].mean(1), H[:, -8:].mean(1), H[:, -13:].mean(1)
    tt = np.arange(13) - 6
    slope = (H[:, -13:] * tt).sum(1) / (tt ** 2).sum()
    return last, ma4, ma8, ma13, slope, H


def predict(X, o, h, ridge=None):
    last, ma4, ma8, ma13, slope, H = feats(X, o)
    out = {'naive1': last, 'ma4': ma4, 'ma8': ma8}
    ly_idx = o + h - 52
    yoy = H[:, -8:].sum(1) / np.maximum(H[:, o - 52 - 7:o - 52 + 1].sum(1), 1)
    out['seasonal'] = H[:, ly_idx] * np.clip(yoy, 0, 3) if ly_idx >= 0 else ma4
    out['trend13'] = np.maximum(ma13 + slope * (6 + h), 0)
    if ridge is not None:
        out['ridge'] = np.maximum(ridge.predict(design(X, o, h)), 0)
    return out


def design(X, o, h):
    last, ma4, ma8, ma13, slope, H = feats(X, o)
    ly = H[:, o + h - 52] if o + h - 52 >= 0 else ma4
    return np.column_stack([last, ma4, ma8, ma13, slope * (6 + h), ly, H[:, -2], H[:, -3]])


def eligible(X, o):
    H = X[:, :o + 1]
    return (np.isfinite(H).sum(1) >= 52) & ((H[:, -13:] > 0).sum(1) >= 10)


test_origins = [T - 1 - k for k in (8, 7, 6, 5, 4)]       # last obs 08-24..09-21 -> targets up to 10-12/10-19
rng = np.random.default_rng(0)
models, rows = {}, []
for h in (2, 3):
    first_test = min(test_origins)
    tr_orig = [o for o in range(60, first_test - h) if o + h < first_test]  # targets strictly before first test origin
    tr_orig = tr_orig[-12:]
    sample = rng.choice(len(X), size=min(60000, len(X)), replace=False)
    A = np.vstack([design(X[sample], o, h) for o in tr_orig])
    y = np.concatenate([X[sample, o + h] for o in tr_orig])
    models[h] = Ridge(alpha=1.0).fit(A, y)
    for o in test_origins:
        if o + h > T - 1:
            continue
        p = predict(X, o, h, models[h])
        y = X[:, o + h]
        el = eligible(X, o)
        for m, v in p.items():
            for seg, mask in (('eligible', el), ('not_eligible', ~el), ('all', np.ones_like(el))):
                e = np.abs(v[mask] - y[mask]).sum()
                rows.append({'h': h, 'origin_last_obs': weeks[o], 'target_week': weeks[o + h], 'method': m, 'segment': seg,
                             'n': int(mask.sum()), 'abs_err': float(e), 'actual': float(y[mask].sum()), 'pred': float(v[mask].sum())})
bt = pd.DataFrame(rows)
summ = bt.groupby(['h', 'segment', 'method'])[['abs_err', 'actual', 'pred']].sum()
summ['wape'] = summ.abs_err / summ.actual
summ['bias'] = summ.pred / summ.actual - 1
bt.to_csv(OUT / 'q4_backtest_rows.csv', index=False)
summ.reset_index().to_csv(OUT / 'q4_backtest_summary.csv', index=False)
best = {h: summ.loc[(h, 'eligible')].wape.idxmin() for h in (2, 3)}
base = {h: summ.loc[(h, 'eligible', 'ma4')].wape for h in (2, 3)}

# Production forecast from last observed week 2026-10-19
o = T - 1
el = eligible(X, o)
fc = keys[['site_id', 'item_id']].copy()
for h, wk in ((2, '2026-11-02'), (3, '2026-11-09')):
    p = predict(X, o, h, models[h])
    fc[f'fcst_{wk}'] = np.where(el, p[best[h]], 0.0)
fc['eligible'] = el
fc['method'] = np.where(el, f'{best[2]} (h2) / {best[3]} (h3)', 'not_forecast: insufficient recent history')
fc['last13_mean'] = np.nanmean(X[:, -13:], 1)
fc['prediction_origin'] = '2026-10-19 (last observed week)'
fc['unit'] = 'EA per week'

adv = q("select site_id, item_id, qty_fcst from fcst_weekly where wk_start = '2026-11-02'")
cmp = fc.merge(adv, on=['site_id', 'item_id'], how='outer', indicator=True)
both = cmp[cmp._merge == 'both']
fc.to_csv(OUT / 'q4_forecast.csv', index=False)
res = {
    'backend': f'numpy/pandas {pd.__version__} + scikit-learn {sklearn.__version__} Ridge, CPU control for cuDF/cuML',
    'series': int(len(keys)), 'weeks': [weeks[0], weeks[-1]], 'min_obs': int(n_obs.min()),
    'test_origins_last_obs': [weeks[o] for o in test_origins], 'ridge_train_origins': 12,
    'backtest_wape': summ.reset_index().to_dict('records'),
    'selected_method': {f'h{h}': best[h] for h in best},
    'selected_wape_eligible': {f'h{h}': float(summ.loc[(h, 'eligible', best[h])].wape) for h in best},
    'ma4_baseline_wape_eligible': {f'h{h}': float(base[h]) for h in base},
    'eligible_series': int(el.sum()), 'not_eligible_series': int((~el).sum()),
    'forecast_total_2026_11_02': float(fc['fcst_2026-11-02'].sum()),
    'forecast_total_2026_11_09': float(fc['fcst_2026-11-09'].sum()),
    'advisory_vs_model': {'keys_both': int(len(both)), 'advisory_only': int((cmp._merge == 'right_only').sum()),
                          'model_only': int((cmp._merge == 'left_only').sum()),
                          'advisory_total': float(both.qty_fcst.sum()), 'model_total': float(both['fcst_2026-11-02'].sum()),
                          'corr_advisory_vs_last13_mean': float(np.corrcoef(both.qty_fcst, both.last13_mean)[0, 1]),
                          'corr_model_vs_last13_mean': float(np.corrcoef(both['fcst_2026-11-02'], both.last13_mean)[0, 1])},
    'seconds': round(time.time() - t0, 1),
}
json.dump(res, open(OUT / 'q4_forecast_summary.json', 'w'), indent=1, default=float)
print(summ.round(4).to_string())
print(json.dumps({k: v for k, v in res.items() if k != 'backtest_wape'}, indent=1, default=float))
