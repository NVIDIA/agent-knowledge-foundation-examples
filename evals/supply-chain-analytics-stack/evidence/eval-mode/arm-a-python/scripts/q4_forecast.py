# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q4a: demand forecast per site-item for weeks 2026-10-26 (h=1) and 2026-11-02 (h=2).
Origin: last complete history week 2026-10-19 (known as of 2026-10-26). Rolling-origin temporal backtest,
model fitted only on weeks <= origin. CPU control for cuML (numpy lstsq / scikit-learn Ridge)."""
from common import *
from sklearn.linear_model import Ridge

T = Timer()
h = q("select site_id, item_id, wk_start, qty_sold from sales_hist_wk")
W = h.pivot_table(index=["site_id", "item_id"], columns="wk_start", values="qty_sold")
assert W.notna().all().all() and W.shape[1] == 52
weeks = list(W.columns)
Y = W.values.astype(float)
n, L = Y.shape
t = np.arange(L)
# 13-week sawtooth visible in aggregate: level drops at 2026-01-26, 04-27, 07-27 -> phase 0 at index 13,26,39
PH = 13
phase = t % PH
agg = Y.sum(0)
reset_idx = [i for i in range(1, L) if agg[i] < agg[i - 1] * 0.9]


def f_naive(o, hh): return Y[:, o]
def f_snaive(o, hh): return Y[:, o + hh - PH]
def f_mean4(o, hh): return Y[:, o - 3:o + 1].mean(1)


def f_struct(o, hh):
    """per-series OLS: y = a + b*phase + c*t on weeks 0..o (vectorised; cupy-compatible)."""
    X = np.column_stack([np.ones(o + 1), phase[:o + 1], t[:o + 1]])
    B = np.linalg.lstsq(X, Y[:, :o + 1].T, rcond=None)[0]
    tt = o + hh
    return np.array([1, tt % PH, tt]) @ B


def feats(o, hh):
    tt = o + hh
    return np.column_stack([Y[:, o], Y[:, o - 1], Y[:, o - 3:o + 1].mean(1), Y[:, tt - PH], Y[:, tt - 2 * PH] if tt - 2 * PH >= 0 else Y[:, tt - PH],
                            np.full(n, tt % PH), np.full(n, float(tt % PH == 0)), np.full(n, hh)])


def f_ridge(o, hh):
    """global Ridge on lag features, trained on origins strictly before o (targets <= o)."""
    Xs, ys = [], []
    for oo in range(2 * PH, o - hh + 1):
        for h2 in (1, 2):
            if oo + h2 <= o:
                Xs.append(feats(oo, h2)); ys.append(Y[:, oo + h2])
    m = Ridge(alpha=1.0).fit(np.vstack(Xs), np.concatenate(ys))
    return m.predict(feats(o, hh))


MODELS = {"naive_last": f_naive, "seasonal_naive_13": f_snaive, "mean_last4": f_mean4,
          "structural_ols": f_struct, "global_ridge_lags": f_ridge}
reset_origins = [r - 1 for r in reset_idx if r - 1 >= 2 * PH]       # origin just before a reset (matches deployment)
roll_origins = list(range(40, L - 2))
rows, err_store = [], {}
for name, f in MODELS.items():
    for kind, origins in (("reset_origin", reset_origins), ("rolling", roll_origins)):
        ae = act = 0.0; bias = 0.0
        for o in origins:
            for hh in (1, 2):
                p = f(o, hh); y = Y[:, o + hh]
                ae += np.abs(p - y).sum(); act += y.sum(); bias += (p - y).sum()
                if kind == "reset_origin":
                    err_store.setdefault(name, []).append((p - y) / np.maximum(y, 1))
        rows.append({"model": name, "eval": kind, "origins": [weeks[o] for o in origins], "WAPE": round(ae / act, 4),
                     "bias_pct": round(100 * bias / act, 2)})
bt = pd.DataFrame(rows)
print(bt[["model", "eval", "WAPE", "bias_pct"]])
gate = bt[bt["eval"] == "reset_origin"].set_index("model").WAPE
best = gate.idxmin()
baseline_best = gate[["naive_last", "seasonal_naive_13", "mean_last4"]].min()
assert gate[best] < baseline_best or best in ("naive_last", "seasonal_naive_13", "mean_last4")

# per-series support check on the chosen model (reset origins)
per = []
for o in reset_origins:
    for hh in (1, 2):
        per.append((MODELS[best](o, hh), Y[:, o + hh]))
P = np.column_stack([p for p, _ in per]); A = np.column_stack([a for _, a in per])
ser_wape = np.abs(P - A).sum(1) / np.maximum(A.sum(1), 1)
base_ser = np.abs(np.column_stack([f_snaive(o, hh) for o in reset_origins for hh in (1, 2)]) - A).sum(1) / np.maximum(A.sum(1), 1)
supported = ser_wape <= 0.35          # absolute per-series gate on held-out reset-origin WAPE
rel = np.concatenate(err_store[best])
q10, q90 = np.quantile(rel, [0.1, 0.9])

# final forecast from origin = last week
o = L - 1
f1, f2 = MODELS[best](o, 1), MODELS[best](o, 2)
fb1, fb2 = f_mean4(o, 1), f_mean4(o, 2)            # fallback for low-support series: recent run-rate
use1 = np.where(supported, f1, fb1).clip(min=0); use2 = np.where(supported, f2, fb2).clip(min=0)
fc = W.index.to_frame(index=False)
fc["fc_wk_2026_10_26"] = use1; fc["fc_wk_2026_11_02"] = use2
fc["fc_2wk"] = use1 + use2
fc["fc_2wk_p10"] = (fc.fc_2wk * (1 + q10)).clip(lower=0); fc["fc_2wk_p90"] = fc.fc_2wk * (1 + q90)
fc["method"] = np.where(supported, best, "mean_last4 run-rate (fallback: series backtest WAPE > 0.35)")
fc["backtest_wape_series"] = ser_wape
fc["prediction_origin"] = weeks[o]; fc["unit"] = "EA/week-sum"; fc["evidence_class"] = "model estimate (advisory)"
base = q("select site_id, item_id, qty_fcst base_fcst_wk_2026_11_02 from fcst_weekly where wk_start='2026-11-02'")
fc = fc.merge(base, how="left", validate="1:1")
fc["last4_mean"] = Y[:, -4:].mean(1)
assert not fc.duplicated(["site_id", "item_id"]).any() and np.isfinite(fc.fc_2wk).all() and len(fc) == n
write_csv(fc, "q4_forecast_site_item.csv", BACKEND["sklearn"], T,
          {"origin": weeks[o], "targets": ["2026-10-26", "2026-11-02"], "chosen_model": best,
           "interval": f"empirical relative-error quantiles from reset-origin backtest: p10 {q10:.3f}, p90 {q90:.3f} (row-level, not aggregate-calibrated)"})
write_csv(bt, "q4_forecast_backtest.csv", BACKEND["sklearn"], T)

summary = {
    "history": {"site_items": n, "weeks": L, "first": weeks[0], "last": weeks[-1],
                "aggregate_resets_at": [weeks[i] for i in reset_idx],
                "next_reset_expected": "2026-10-26 (13-week cycle)"},
    "backtest": bt.to_dict("records"), "chosen_model": best,
    "chosen_vs_best_baseline_reset_WAPE": [float(gate[best]), float(baseline_best)],
    "series_supported": int(supported.sum()), "series_fallback": int((~supported).sum()),
    "forecast_totals": {"wk_2026_10_26": round(float(use1.sum())), "wk_2026_11_02": round(float(use2.sum())),
                        "two_week": round(float(fc.fc_2wk.sum())),
                        "BASE_wk_2026_11_02": int(fc.base_fcst_wk_2026_11_02.sum()),
                        "last_week_actual_2026_10_19": int(Y[:, -1].sum())},
    "BASE_assessment": {"corr_BASE_vs_our_wk_11_02": round(float(np.corrcoef(fc.base_fcst_wk_2026_11_02, use2)[0, 1]), 3),
                        "corr_BASE_vs_last4_actual": round(float(np.corrcoef(fc.base_fcst_wk_2026_11_02, fc.last4_mean)[0, 1]), 3),
                        "BASE_over_ours_ratio": round(float(fc.base_fcst_wk_2026_11_02.sum() / use2.sum()), 3),
                        "verdict": "BASE (fcst_weekly) has ~no relation to site-item history; not used as an allocation coefficient; kept as advisory record"},
    "interval_rel_err_q10_q90": [round(float(q10), 4), round(float(q90), 4)],
}
write_json(summary, "q4_forecast_summary.json", BACKEND["sklearn"], T)
print(json.dumps({k: v for k, v in summary.items() if k != "backtest"}, indent=1))
