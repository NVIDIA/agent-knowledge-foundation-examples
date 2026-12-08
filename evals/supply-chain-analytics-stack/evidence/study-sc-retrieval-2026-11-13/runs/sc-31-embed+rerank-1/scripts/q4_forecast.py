# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: what might demand be in the week of 2026-11-02 (the week the arriving units serve)?

History: sales_hist_wk, 104 weeks 2024-10-28..2026-10-19, complete for all 300,113 site-items. Total weekly sales
follow a 13-week sawtooth (a ~15% drop every 13th week: 2025-01-27, 04-28, 07-28, 10-27, 2026-01-26, 04-27,
07-27) on a rising trend. The next drop falls on 2026-10-26, so the target week 2026-11-02 is "drop + 1".
Origin = 2026-10-19 (last complete week), horizon h=2.

Backtest (rolling origin, same h=2, leakage-safe: learners train only on targets <= origin of the fold):
  fold P (phase-matched, used for selection): targets 2026-05-04 and 2026-08-03 (also drop + 1)
  fold R (recent, reported): last 6 observed weeks 2026-09-14..10-19
Candidates: naive, MA4/MA8, seasonal-naive-52, seasonal-13 with growth, Ridge and RandomForest on lag/phase
features (scikit-learn, CPU control for cuML; unchanged under cuml.accel).
'History supports it' = >=20 of the last 26 weeks with sales; other (declining/phase-out) site-items get no forecast
(0, labelled; zero beat both MA4 and the model on them in the phase-matched fold) and are served on firm orders only. The advisory BASE forecast (fcst_weekly) only covers future weeks so it cannot be
backtested; it is compared, and is not used for allocation if it does not track recent sales.
"""
import json

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from common import CSV, pandas_backend, read, write_csv, write_json

BACKEND = pandas_backend()
H = 2
P = 13
SEED = 0
MIN_T = 27  # earliest origin with full feature window


def features(Y, t):
    """Features known at origin index t (inclusive) for target t+H. Phase uses the calendar index only."""
    lag = Y[:, t - 7:t + 1][:, ::-1]
    ma4, ma8, ma13, ma26 = (Y[:, t - k + 1:t + 1].mean(1) for k in (4, 8, 13, 26))
    s13 = Y[:, t + H - P]                        # same phase one cycle earlier
    ma4_prev = Y[:, t - P - 3:t - P + 1].mean(1)  # MA4 one cycle earlier
    phase = np.full(len(Y), (t + H) % P, dtype=np.float32)
    return np.column_stack([lag, ma4, ma8, ma13, ma26, s13, ma4_prev, phase])


def rules(Y, t):
    F = features(Y, t)
    ma4, ma8, s13, ma4_prev = F[:, 8], F[:, 9], F[:, 12], F[:, 13]
    out = {'naive': Y[:, t].copy(), 'ma4': ma4, 'ma8': ma8,
           'seasonal13_growth': np.where(ma4_prev > 0, s13 * ma4 / np.maximum(ma4_prev, 1e-9), s13)}
    if t + H - 52 >= 0:
        out['seasonal_naive52'] = Y[:, t + H - 52].copy()
    return out


def wape(y, p):
    return float(np.abs(y - p).sum() / max(y.sum(), 1))


def train(Y, targets, rng, n=6000):
    X, y = [], []
    for tgt in targets:
        idx = rng.choice(len(Y), n, replace=False)
        X.append(features(Y[idx], tgt - H))
        y.append(Y[idx, tgt])
    X, y = np.vstack(X), np.concatenate(y)
    ridge = Ridge(alpha=1.0).fit(X, y)
    rf = RandomForestRegressor(n_estimators=60, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=SEED).fit(X, y)
    return ridge, rf, len(y)


def evaluate(Y, targets, ridge, rf):
    preds, ys = {}, []
    for tgt in targets:
        o = tgt - H
        r = rules(Y, o)
        F = features(Y, o)
        r['ridge'], r['rf'] = ridge.predict(F), rf.predict(F)
        for m, p in r.items():
            preds.setdefault(m, []).append(np.clip(p, 0, None))
        ys.append(Y[:, tgt])
    yb = np.vstack(ys)
    Pm = {m: np.vstack(v) for m, v in preds.items() if len(v) == len(targets)}
    return yb, Pm


def main():
    sh = pd.read_csv(CSV / 'sales_hist_wk.csv', dtype={'site_id': 'int32', 'item_id': 'int32', 'qty_sold': 'int32'})
    weeks = np.sort(sh.wk_start.unique())
    assert len(weeks) == 104 and weeks[-1] == '2026-10-19'
    keys = sh[['site_id', 'item_id']].drop_duplicates().sort_values(['site_id', 'item_id']).reset_index(drop=True)
    keys['r'] = np.arange(len(keys))
    sh = sh.merge(keys, on=['site_id', 'item_id'])
    wk_idx = {w: i for i, w in enumerate(weeks)}
    Y = np.zeros((len(keys), len(weeks)), dtype=np.float32)
    Y[sh.r.values, sh.wk_start.map(wk_idx).values] = sh.qty_sold.values
    n_obs = int(len(sh))
    del sh
    fam = keys.merge(read('dim_item')[['item_id', 'family_cd']], how='left').family_cd.values
    T = len(weeks) - 1  # 103 = 2026-10-19; target index 105 = 2026-11-02
    tot = Y.sum(0)
    drops = [int(i) for i in range(1, len(tot)) if tot[i] < 0.95 * tot[i - 1]]
    assert all((d % P) == 0 for d in drops), drops
    target_idx = T + H
    rng = np.random.default_rng(SEED)

    folds = {'P_phase_matched': [79, 92], 'R_recent': list(range(T - 5, T + 1))}
    assert all(t % P == target_idx % P for t in folds['P_phase_matched'])
    report = {}
    for name, tg in folds.items():
        ridge, rf, ntr = train(Y, range(MIN_T + H, tg[0] - H + 1), rng)
        yb, Pm = evaluate(Y, tg, ridge, rf)
        report[name] = {'targets': [weeks[t] for t in tg], 'train_targets': [weeks[MIN_T + H], weeks[tg[0] - H]], 'train_rows': ntr,
                        'wape': {m: round(wape(yb, p), 4) for m, p in Pm.items()},
                        'bias_pct': {m: round(100 * float((p - yb).sum() / yb.sum()), 2) for m, p in Pm.items()},
                        'by_family_wape': {f: {m: round(wape(yb[:, fam == f], p[:, fam == f]), 4) for m, p in Pm.items()}
                                           for f in np.unique(fam)}}
        if name == 'P_phase_matched':
            yP, PP = yb, Pm
    sel = min(report['P_phase_matched']['wape'], key=report['P_phase_matched']['wape'].get)

    recent_nz = (Y[:, T - 25:T + 1] > 0).sum(1)
    supported = recent_nz >= 20
    q80 = {f: float(np.quantile((yP[:, fam == f] - PP[sel][:, fam == f]).ravel(), 0.8)) for f in np.unique(fam)}
    sup_split = {'supported': round(wape(yP[:, supported], PP[sel][:, supported]), 4),
                 'unsupported_selected': round(wape(yP[:, ~supported], PP[sel][:, ~supported]), 4),
                 'unsupported_ma4': round(wape(yP[:, ~supported], PP['ma4'][:, ~supported]), 4),
                 'unsupported_zero': round(wape(yP[:, ~supported], 0 * yP[:, ~supported]), 4)}

    # refit the selected learner on every target up to the last observed week, predict 2026-11-02
    if sel in ('ridge', 'rf'):
        ridge, rf, ntr_final = train(Y, range(MIN_T + H, T + 1), rng)
        fc = (ridge if sel == 'ridge' else rf).predict(features(Y, T))
    else:
        fc, ntr_final = rules(Y, T)[sel], 0
    fc = np.clip(fc, 0, None)
    fallback = np.zeros(len(Y))  # zero beats both MA4 and the model on unsupported series (phase fold)

    base = read('fcst_weekly')
    base = base[base.wk_start == '2026-11-02'][['site_id', 'item_id', 'qty_fcst']].rename(columns={'qty_fcst': 'base_fcst'})
    out = keys[['site_id', 'item_id']].copy()
    out['wk_start'] = '2026-11-02'
    out['model_fcst'] = np.round(fc, 2)
    out['model_fcst_p80'] = np.round(np.clip(fc + np.vectorize(q80.get)(fam), 0, None), 2)
    out['supported'] = supported
    out['fallback'] = fallback
    out = out.merge(base, how='left')
    out['fcst_used'] = np.where(out.supported, out.model_fcst, out.fallback)
    out['fcst_used_p80'] = np.where(out.supported, out.model_fcst_p80, out.fallback)
    out['fcst_method'] = np.where(out.supported, f'{sel} (refit; origin 2026-10-19, h=2)',
                                  'no forecast: history does not support it (<20 of last 26 weeks with sales); firm orders only')
    out['evidence_class'] = 'model estimate (advisory), not a firm order'
    write_csv(out, 'q4_forecast_2026-11-02.csv', BACKEND)

    res = {
        'backend': f'{BACKEND}; scikit-learn {sklearn.__version__} Ridge/RandomForestRegressor, CPU control for cuML; numpy rules',
        'history': {'rows': n_obs, 'site_items': int(len(keys)), 'weeks': [weeks[0], weeks[-1]], 'complete_grid': n_obs == len(keys) * len(weeks),
                    'drop_weeks(total < 95% of prior week)': [weeks[d] for d in drops], 'cycle_weeks': P,
                    'next_drop_week': '2026-10-26', 'target_phase': 'drop + 1'},
        'origin': weeks[T], 'target_week': '2026-11-02', 'horizon_weeks': H,
        'backtest': report, 'selected_on_phase_matched_fold': sel,
        'selected_beats_naive_on_both_folds': all(report[f]['wape'][sel] < report[f]['wape']['naive'] for f in report),
        'support_rule': '>=20 of last 26 weeks with sales', 'supported_site_items': int(supported.sum()),
        'unsupported_site_items': int((~supported).sum()), 'phase_fold_wape_by_support': sup_split,
        'residual_q80_units_by_family(phase fold)': {k: round(v, 2) for k, v in q80.items()},
        'final_train_rows': ntr_final,
        'forecast_totals_2026-11-02': {
            'model_selected': round(float(out.model_fcst.sum())), 'model_p80': round(float(out.model_fcst_p80.sum())),
            'used(model where supported, else 0)': round(float(out.fcst_used.sum())),
            'base_advisory': int(out.base_fcst.sum()),
            'last_actual_week_2026-10-19': int(Y[:, T].sum()),
            'year_ago_ratio(2025-11-03 / 2025-10-20)': round(float(tot[53] / tot[51]), 4),
            'corr_site_item_base_vs_last_actual': round(float(np.corrcoef(out.base_fcst, Y[:, T])[0, 1]), 4),
            'corr_site_item_model_vs_last_actual': round(float(np.corrcoef(out.model_fcst, Y[:, T])[0, 1]), 4),
            'unsupported_mean_base_fcst': round(float(out.loc[~out.supported, 'base_fcst'].mean()), 1),
            'unsupported_mean_actual_last4wk': round(float(Y[~supported, T - 3:T + 1].mean()), 2)},
    }
    write_json('q4_forecast.json', res)
    print(json.dumps({k: res[k] for k in ['selected_on_phase_matched_fold', 'forecast_totals_2026-11-02', 'phase_fold_wape_by_support']}, indent=1))
    print({f: (r['wape'], r['bias_pct']) for f, r in report.items()})


if __name__ == '__main__':
    main()
