# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: forecast site x item demand for the need-by week (wk_start 2026-11-02) from 52 weeks of sales history.
Origin: as-of 2026-10-26, last observed week 2026-10-19 (idx 51); target 2026-11-02 is horizon h=2.
Rolling-origin temporal backtest (frozen split: model fit on targets <= 2026-07-13, evaluated on targets 2026-07-20..2026-10-19).
scikit-learn runs as a CPU control for cuML (Ridge / RandomForestRegressor exist in cuML with the same API)."""
import json
import numpy as np
from common import *

try:
    from cuml.linear_model import Ridge
    from cuml.ensemble import RandomForestRegressor
    MLB = "cuML (GPU)"
except Exception:
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor
    import sklearn
    MLB = f"scikit-learn {sklearn.__version__}, CPU control for cuML"

t = Timer()
sh = read_sql("select site_id,item_id,wk_start,qty_sold from sales_hist_wk")
item = read_sql("select item_id,family_cd from dim_item")
weeks = sorted(sh.wk_start.unique())
assert len(weeks) == 52 and weeks[-1] == "2026-10-19"
Y = sh.pivot_table(index=["site_id", "item_id"], columns="wk_start", values="qty_sold").reindex(columns=weeks)
assert not Y.isna().any().any(), "missing weeks"
keys = Y.index.to_frame(index=False).merge(item, on="item_id", how="left")
fam = keys.family_cd.values
Yv = Y.values.astype(float)
N, W = Yv.shape
H = 2
fams = sorted(set(fam))


def fc_rule(name, T, h=H):
    tgt = T + h
    if name == "naive_last":
        return Yv[:, T]
    if name == "ma4":
        return Yv[:, T - 3:T + 1].mean(1)
    if name == "seasonal13":
        return Yv[:, tgt - 13]
    if name == "seasonal13_x_series_growth":
        g = Yv[:, T - 12:T + 1].sum(1) / np.maximum(Yv[:, T - 25:T - 12].sum(1), 1)
        return Yv[:, tgt - 13] * g
    if name == "seasonal13_x_family_growth":
        out = np.empty(N)
        for f in fams:
            m = fam == f
            g = Yv[m, T - 12:T + 1].sum() / Yv[m, T - 25:T - 12].sum()
            out[m] = Yv[m, tgt - 13] * g
        return out
    if name == "seasonal13_avg2cycles_x_family_growth":
        out = np.empty(N)
        for f in fams:
            m = fam == f
            g = Yv[m, T - 12:T + 1].sum() / Yv[m, T - 25:T - 12].sum()
            base = Yv[m, tgt - 13] if tgt - 26 < 0 else 0.5 * (Yv[m, tgt - 13] + Yv[m, tgt - 26] * g)
            out[m] = base * g
        return out
    raise KeyError(name)


def feats(T, h=H):
    tgt = T + h
    X = [Yv[:, T - k] for k in range(13)] + [Yv[:, tgt - 13]]
    X += [np.full(N, float((tgt % 13) == p)) for p in range(13)]
    X += [(fam == f).astype(float) for f in fams]
    return np.column_stack(X)


def scale_of(T):
    return Yv[:, T - 12:T + 1].mean(1) + 1.0


def feats_scaled(T, h=H):
    X = feats(T, h).copy()
    X[:, :14] = X[:, :14] / scale_of(T)[:, None]
    return X


RULES = ["naive_last", "ma4", "seasonal13", "seasonal13_x_series_growth", "seasonal13_x_family_growth", "seasonal13_avg2cycles_x_family_growth"]
test_T = list(range(37, W - H))          # targets idx 39..51 (2026-07-27 .. 2026-10-19)
train_T = list(range(25, 37))            # targets idx 27..38 (2026-05-04 .. 2026-07-20)
res = []
def score(name, T, pred):
    y = Yv[:, T + H]
    res.append({"model": name, "origin": weeks[T], "target": weeks[T + H], "cycle_pos": (T + H) % 13,
                "abs_err": float(np.abs(pred - y).sum()), "err": float((pred - y).sum()), "actual": float(y.sum())})

for T in test_T:
    for r in RULES:
        score(r, T, fc_rule(r, T))
# ML candidates (frozen temporal split; features use only data <= origin)
Xtr = np.vstack([feats(T) for T in train_T]); ytr = np.concatenate([Yv[:, T + H] for T in train_T])
ridge = Ridge(alpha=1.0).fit(Xtr, ytr)
Xtr_s = np.vstack([feats_scaled(T) for T in train_T]); ytr_s = np.concatenate([Yv[:, T + H] / scale_of(T) for T in train_T])
ridge_s = Ridge(alpha=1.0).fit(Xtr_s, ytr_s)
rf = RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=0).fit(Xtr, ytr)
for T in test_T:
    X = feats(T)
    score("ridge_lags_cycle", T, np.maximum(ridge.predict(X), 0))
    score("random_forest_lags_cycle", T, np.maximum(rf.predict(X), 0))
    score("ridge_scaled_lags_cycle", T, np.maximum(ridge_s.predict(feats_scaled(T)) * scale_of(T), 0))
R = pd.DataFrame(res)
summ = R.groupby("model").agg(abs_err=("abs_err", "sum"), err=("err", "sum"), actual=("actual", "sum")).reset_index()
summ["WAPE"] = (summ.abs_err / summ.actual).round(4); summ["bias_pct"] = (100 * summ.err / summ.actual).round(2)
p1 = R[R.cycle_pos == 1].groupby("model").agg(a=("abs_err", "sum"), e=("err", "sum"), y=("actual", "sum"))
summ = summ.merge((p1.a / p1.y).round(4).rename("WAPE_cycle_week2").reset_index(), on="model")
summ = summ.merge((100 * p1.e / p1.y).round(2).rename("bias_pct_cycle_week2").reset_index(), on="model")
summ = summ.sort_values("WAPE").reset_index(drop=True)
baseline = "naive_last"
best = summ.iloc[0].model
gate = {"baseline": baseline, "baseline_WAPE": float(summ.set_index("model").loc[baseline, "WAPE"]),
        "selected": best, "final_fit": "selected model refit on all targets 2026-05-04..2026-10-19 (data <= origin) before predicting 2026-11-02", "selected_WAPE": float(summ.iloc[0].WAPE),
        "selected_WAPE_cycle_week2": float(summ.iloc[0].WAPE_cycle_week2),
        "passes_gate(beats baseline overall and on cycle-week-2 targets)": bool(summ.iloc[0].WAPE < summ.set_index("model").loc[baseline, "WAPE"]
                                                                               and summ.iloc[0].WAPE_cycle_week2 < summ.set_index("model").loc[baseline, "WAPE_cycle_week2"])}

# ---- final forecast: origin idx 51 -> target idx 53 (2026-11-02, h=2) ----
T0 = W - 1
def predict_selected(T, refit_T=None):
    if best in RULES:
        return fc_rule(best, T)
    if best == "ridge_scaled_lags_cycle":
        Ts = refit_T if refit_T is not None else train_T
        m = Ridge(alpha=1.0).fit(np.vstack([feats_scaled(x) for x in Ts]), np.concatenate([Yv[:, x + H] / scale_of(x) for x in Ts]))
        return np.maximum(m.predict(feats_scaled(T)) * scale_of(T), 0)
    proto = Ridge(alpha=1.0) if best.startswith("ridge") else RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=0)
    Ts = refit_T if refit_T is not None else train_T
    m = proto.fit(np.vstack([feats(x) for x in Ts]), np.concatenate([Yv[:, x + H] for x in Ts]))
    return np.maximum(m.predict(feats(T)), 0)
# after selection, refit on every target observable at the origin (idx 27..51) - no post-origin data used
final_T = list(range(25, W - H))
f1102 = predict_selected(T0, final_T)
# interval: relative residuals of the selected model (frozen train split) on the 2026-08-03 holdout target (cycle week 2), per family
Tq = [T for T in test_T if (T + H) % 13 == 1][0]
pq = predict_selected(Tq)
rel = (Yv[:, Tq + H] - pq) / np.maximum(pq, 1)
lo = np.empty(N); hi = np.empty(N)
for f in fams:
    m = fam == f
    lo[m] = np.quantile(rel[m], 0.1); hi[m] = np.quantile(rel[m], 0.9)
# support: history-supported if <= 4 zero weeks in the last 26
zeros26 = (Yv[:, -26:] == 0).sum(1)
supported = zeros26 <= 4
fallback = Yv[:, -4:].mean(1)
fc = keys.copy()
fc["wk_start"] = "2026-11-02"; fc["prediction_origin"] = AS_OF; fc["context_cutoff_week"] = weeks[-1]; fc["horizon_weeks"] = 2
fc["fcst_qty"] = np.where(supported, f1102, fallback)
fc["method"] = np.where(supported, best, "fallback_ma4 (history not supported: >4 zero weeks of last 26)")
fc["p10"] = np.where(supported, f1102 * (1 + lo), np.nan); fc["p90"] = np.where(supported, f1102 * (1 + hi), np.nan)
fc["unit"] = "EA/week"; fc["evidence_class"] = "model estimate (not firm demand)"
base = read_sql("select site_id,item_id,qty_fcst as base_fcst_advisory from fcst_weekly where wk_start='2026-11-02'")
fc = fc.merge(base, on=["site_id", "item_id"], how="left")
assert len(fc) == N and not fc.duplicated(["site_id", "item_id"]).any() and np.isfinite(fc.fcst_qty).all() and (fc.fcst_qty >= 0).all()
cmp = {"ours_total_wk_2026_11_02": float(fc.fcst_qty.sum()), "base_advisory_total_wk_2026_11_02": float(fc.base_fcst_advisory.sum()),
       "last_actual_wk_2026_10_19": float(Yv[:, -1].sum()),
       "same_cycle_week_last_quarter_2026_08_03": float(Yv[:, weeks.index("2026-08-03")].sum()),
       "base_vs_ours_ratio": round(float(fc.base_fcst_advisory.sum() / fc.fcst_qty.sum()), 3),
       "base_vs_ours_rowwise_WAPE": round(float(np.abs(fc.base_fcst_advisory - fc.fcst_qty).sum() / fc.fcst_qty.sum()), 3),
       "corr_base_vs_ours": round(float(np.corrcoef(fc.base_fcst_advisory, fc.fcst_qty)[0, 1]), 3),
       "corr_base_vs_last_actual": round(float(np.corrcoef(fc.base_fcst_advisory, Yv[:, -1])[0, 1]), 3)}
famtab = fc.groupby("family_cd").agg(ours=("fcst_qty", "sum"), base=("base_fcst_advisory", "sum"), p10=("p10", "sum"), p90=("p90", "sum")).round(0).reset_index()
s = t.s()
backend = f"numpy/pandas {pd.__version__} rules + {MLB}"
write_csv("forecast_wk_2026_11_02.csv", fc, backend, s)
write_csv("forecast_backtest_detail.csv", R, backend, s)
write_json("q4_forecast.json", {"split": {"train_targets": [weeks[T + H] for T in train_T], "test_targets": [weeks[T + H] for T in test_T],
                                          "horizon_weeks": H, "note": "13-week cycle: targets 2026-07-27 (cycle week 1) and 2026-08-03 (cycle week 2, same position as 2026-11-02)"},
                                "backtest": summ.to_dict("records"), "gate": gate, "history_supported_series": int(supported.sum()),
                                "fallback_series": int((~supported).sum()), "comparison": cmp, "by_family": famtab.to_dict("records"),
                                "interval_note": "p10/p90 = selected forecast x empirical per-family 10th/90th relative residual on the 2026-08-03 holdout target; row-level descriptive bands; summed bands are NOT calibrated aggregate intervals"},
           backend, s)
print(summ.to_string()); print(json.dumps(gate, indent=1)); print(json.dumps(cmp, indent=1)); print(famtab.to_string())
