# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: forecast week-of-2026-11-02 demand per site x item where history supports it.
Global gradient-boosted model (scikit-learn HistGradientBoosting, CPU control for cuML) on lag features,
horizon 2 weeks (last complete history week 2026-10-19 -> target week 2026-11-02). Backtested on held-out target weeks
against naive and seasonal-naive baselines. The table's BASE forecast (fcst_weekly) is compared, not overwritten."""
import time
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn
from common import *

t0 = time.time()
h = q('select site_id, item_id, wk_start, qty_sold from sales_hist_wk order by site_id, item_id, wk_start')
weeks = np.sort(h.wk_start.unique())
W = len(weeks)
keys = h[['site_id', 'item_id']].iloc[::W].reset_index(drop=True)
Y = h.qty_sold.to_numpy().reshape(-1, W).astype(np.float32)
assert (h.site_id.to_numpy().reshape(-1, W) == keys.site_id.to_numpy()[:, None]).all()
assert len(keys) == len(keys.drop_duplicates())
del h
fam = q('select item_id, family_cd from dim_item')
keys = keys.merge(fam, on='item_id', how='left')
famcode = keys.family_cd.astype('category').cat.codes.to_numpy()
load_s = time.time() - t0

H = 2  # weeks from last observed week to target


def feats(T):
    """Features for target week index T using only weeks <= T-H (known at origin)."""
    o = T - H
    f = {
        'lag0': Y[:, o], 'lag1': Y[:, o - 1], 'lag2': Y[:, o - 2], 'lag3': Y[:, o - 3],
        'ma4': Y[:, o - 3:o + 1].mean(1), 'ma13': Y[:, o - 12:o + 1].mean(1),
        's13': Y[:, T - 13], 's26': Y[:, T - 26], 's13m1': Y[:, T - 14], 's13p1': Y[:, T - 12],
        'zero13': (Y[:, o - 12:o + 1] == 0).mean(1), 'cyc': np.full(len(Y), T % 13), 'fam': famcode,
    }
    if T - 52 >= 0:
        f['s52'] = Y[:, T - 52]
    else:
        f['s52'] = np.full(len(Y), np.nan, dtype=np.float32)
    return pd.DataFrame(f)


rng = np.random.default_rng(0)
train_T = list(range(60, 98))      # target weeks used for fitting (origin <= 95)
test_T = list(range(100, 104))     # held-out target weeks 2026-09-28 .. 2026-10-19 (gap of 2 after train)
Xs, ys = [], []
for T in train_T:
    idx = rng.choice(len(Y), 40000, replace=False)
    Xs.append(feats(T).iloc[idx]); ys.append(Y[idx, T])
Xtr = pd.concat(Xs, ignore_index=True); ytr = np.concatenate(ys)
model = HistGradientBoostingRegressor(loss='poisson', max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                      categorical_features=['fam', 'cyc'], random_state=0)
model.fit(Xtr, ytr)


def wape(a, f):
    return float(np.abs(a - f).sum() / a.sum())


# supported = enough recent signal: < 30% zero weeks in the last 13 known weeks and non-zero last-13 mean
def supported_mask(T):
    o = T - H
    return ((Y[:, o - 12:o + 1] == 0).mean(1) < 0.3) & (Y[:, o - 12:o + 1].mean(1) > 0)


bt = []
for T in test_T:
    X = feats(T); a = Y[:, T]; sup = supported_mask(T)
    pm = model.predict(X)
    for seg, m in (('supported', sup), ('unsupported', ~sup), ('all', np.ones_like(sup))):
        if m.sum() == 0:
            continue
        bt.append({'target_week': weeks[T], 'segment': seg, 'series': int(m.sum()), 'actual': float(a[m].sum()),
                   'wape_model': wape(a[m], pm[m]), 'wape_naive_last': wape(a[m], X.lag0.to_numpy()[m]),
                   'wape_seasonal13': wape(a[m], X.s13.to_numpy()[m]), 'wape_ma13': wape(a[m], X.ma13.to_numpy()[m]),
                   'bias_model': float(pm[m].sum() / a[m].sum() - 1), 'bias_naive_last': float(X.lag0.to_numpy()[m].sum() / a[m].sum() - 1)})
# second backtest covering a 13-week block start (target 2026-07-27), refit on targets <= 2026-06-29 only
Xs2 = [x for x, T in zip(Xs, train_T) if T <= 87]; ys2 = [y for y, T in zip(ys, train_T) if T <= 87]
m2 = HistGradientBoostingRegressor(loss='poisson', max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                   categorical_features=['fam', 'cyc'], random_state=0).fit(pd.concat(Xs2), np.concatenate(ys2))
for T in (91, 92):
    X = feats(T); a = Y[:, T]; sup = supported_mask(T); pm = m2.predict(X)
    bt.append({'target_week': weeks[T], 'segment': 'supported_blockstart_refit', 'series': int(sup.sum()),
               'actual': float(a[sup].sum()), 'wape_model': wape(a[sup], pm[sup]),
               'wape_naive_last': wape(a[sup], X.lag0.to_numpy()[sup]), 'wape_seasonal13': wape(a[sup], X.s13.to_numpy()[sup]),
               'wape_ma13': wape(a[sup], X.ma13.to_numpy()[sup]), 'bias_model': float(pm[sup].sum() / a[sup].sum() - 1),
               'bias_naive_last': float(X.lag0.to_numpy()[sup].sum() / a[sup].sum() - 1)})
bt = pd.DataFrame(bt)
save(bt, 'q4_backtest.csv', model='HistGradientBoostingRegressor(poisson)', horizon_weeks=H,
     train_target_weeks=[weeks[train_T[0]], weeks[train_T[-1]]], test_target_weeks=[weeks[test_T[0]], weeks[test_T[-1]]],
     library=f'scikit-learn {sklearn.__version__}, CPU control for cuML')

# ---- forecast for week 2026-11-02 (index W+1); origin = last observed week (index W-1) ----
TT = W + 1
Yext = np.concatenate([Y, np.full((len(Y), 2), np.nan, dtype=np.float32)], axis=1)
Y_saved, Y = Y, Yext
Xf = feats(TT)
sup_f = supported_mask(TT)
pred = model.predict(Xf)
Y = Y_saved
base = q("select site_id, item_id, qty_fcst as base_fcst from fcst_weekly where wk_start = '2026-11-02'")
fc = keys[['site_id', 'item_id', 'family_cd']].copy()
fc['model_fcst'] = pred
fc['ma13'] = Xf.ma13.to_numpy()
fc['supported'] = sup_f
fc = fc.merge(base, on=['site_id', 'item_id'], how='left')
seg = bt[bt.segment == 'supported']
model_ok = bool(seg.wape_model.mean() < min(seg.wape_naive_last.mean(), seg.wape_seasonal13.mean(), seg.wape_ma13.mean()))
fc['fcst_used'] = np.where(fc.supported & model_ok, fc.model_fcst, np.minimum(fc.base_fcst, fc.ma13))
fc['fcst_method'] = np.where(fc.supported & model_ok, 'HGB model (backtested)',
                             'fallback: min(BASE, trailing 13-wk mean) - intermittent/insufficient history')
fc['target_week'] = '2026-11-02'; fc['origin_week'] = weeks[-1]; fc['unit'] = 'EA/week'
fc['evidence_class'] = 'prediction (advisory, not firm demand)'
assert fc[['site_id', 'item_id']].duplicated().sum() == 0 and np.isfinite(fc.fcst_used).all() and (fc.fcst_used >= 0).all()
# ---- direct models for weeks 2026-11-09, -16, -23 (horizons 3-5 from the same origin), each backtested ----
hz_bt = []
Yext = np.concatenate([Y_saved, np.full((len(Y_saved), 5), np.nan, dtype=np.float32)], axis=1)
for HH, wk in ((3, '2026-11-09'), (4, '2026-11-16'), (5, '2026-11-23')):
    H = HH
    Y = Y_saved
    Xs_h, ys_h = [], []
    rng_h = np.random.default_rng(HH)
    for T in range(60, 101 - HH):
        idx = rng_h.choice(len(Y), 40000, replace=False)
        Xs_h.append(feats(T).iloc[idx]); ys_h.append(Y[idx, T])
    mh = HistGradientBoostingRegressor(loss='poisson', max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                       categorical_features=['fam', 'cyc'], random_state=0).fit(pd.concat(Xs_h), np.concatenate(ys_h))
    for T in test_T:
        X = feats(T); a = Y[:, T]; sm = supported_mask(T); pm = mh.predict(X)
        hz_bt.append({'horizon': HH, 'target_week': weeks[T], 'wape_model': wape(a[sm], pm[sm]),
                      'wape_naive_last': wape(a[sm], X.lag0.to_numpy()[sm]), 'wape_ma13': wape(a[sm], X.ma13.to_numpy()[sm]),
                      'bias_model': float(pm[sm].sum() / a[sm].sum() - 1)})
    Y = Yext
    Xh = feats(W - 1 + HH)
    ph = mh.predict(Xh)
    fc[f'fcst_{wk}'] = np.where(fc.supported & model_ok, ph, np.minimum(fc.ma13, fc.base_fcst))
Y = Y_saved; H = 2
hz_bt = pd.DataFrame(hz_bt)
save(hz_bt, 'q4_backtest_horizons.csv', note='direct models for horizons 3-5; supported series only')
fc['fcst_wk2to4_used'] = fc[['fcst_2026-11-09', 'fcst_2026-11-16', 'fcst_2026-11-23']].sum(1)
assert np.isfinite(fc.fcst_wk2to4_used).all() and (fc.fcst_wk2to4_used >= 0).all()
save(fc, 'q4_forecast_wk1102.parquet', model_ok=model_ok, origin_week=weeks[-1], target_week='2026-11-02')

out = {'load_seconds': round(load_s, 1), 'series': len(fc), 'weeks_history': W, 'history_range': [weeks[0], weeks[-1]],
       'train_rows': len(Xtr), 'model_beats_baselines_on_supported': model_ok,
       'backtest_mean': bt.groupby('segment')[['wape_model', 'wape_naive_last', 'wape_seasonal13', 'wape_ma13', 'bias_model',
                                               'bias_naive_last']].mean().reset_index().to_dict('records'),
       'aggregate_history_last_weeks': {weeks[i]: float(Y[:, i].sum()) for i in range(W - 3, W)},
       'aggregate_13wk_block_starts': {weeks[i]: float(Y[:, i].sum()) for i in range(0, W, 13)},
       'forecast_wk1102_total_used': float(fc.fcst_used.sum()), 'forecast_wk1102_total_model': float(fc.model_fcst.sum()),
       'base_fcst_wk1102_total': float(fc.base_fcst.sum()),
       'forecast_wk1109_1123_total_used': float(fc.fcst_wk2to4_used.sum()),
       'horizon_backtest_mean': hz_bt.groupby('horizon')[['wape_model', 'wape_naive_last', 'wape_ma13', 'bias_model']].mean().reset_index().to_dict('records'),
       'series_supported': int(fc.supported.sum()), 'series_fallback': int((~fc.supported).sum()),
       'library': f'scikit-learn {sklearn.__version__}, CPU control for cuML'}
write_json('q4_forecast_summary.json', out)
print(json.dumps(out, indent=1, default=str))
