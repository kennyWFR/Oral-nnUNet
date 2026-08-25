# -*- coding: utf-8 -*-
"""Best-model (BalancedRF) comparison across three feature modes.

Table: Macro-F1 / Micro-F1 / QWK / Kappa on train (fold-mean) and OOF.
Calibration + DCA: binary endpoint 难度∈{4,5} vs {1,2}, risk = P(4)+P(5).
HL and Brier are reported for that same binary endpoint on OOF.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import chi2, linregress
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedKFold

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial" / "exp_geo_rad_hybrid"
RANDOM_STATE = 42
SWEEP_PATH = Path(__file__).resolve().parent / "run_feature_mode_model_sweep.py"


def load_sweep():
    spec = importlib.util.spec_from_file_location("sweep", SWEEP_PATH)
    sweep = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(sweep)
    return sweep

for _fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"):
    if Path(_fp).exists():
        try:
            font_manager.fontManager.addfont(_fp)
        except Exception:
            pass

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
})

MODE_META = [
    ("geo_only", "仅几何特征", "#0072B2"),
    ("rad_only", "仅影像组学特征", "#E69F00"),
    ("geo_rad", "几何+组学混合特征", "#009E73"),
]
HIGH_LABELS = {4, 5}
N_BINS = 5


def savefig(fig, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def fit_brf(X_tr, y_tr):
    from imblearn.ensemble import BalancedRandomForestClassifier

    m = BalancedRandomForestClassifier(
        n_estimators=500,
        random_state=RANDOM_STATE,
        sampling_strategy="all",
        replacement=True,
        bootstrap=False,
        n_jobs=-1,
    )
    m.fit(X_tr, y_tr)
    return m


def features_for_fold(sweep, mode, df, tr, y_tr, geo_cols, rad_cols):
    if mode == "geo_only":
        return list(geo_cols)
    selected = sweep.select_mrmr_fcq(df.iloc[tr][rad_cols].astype(float), y_tr)
    if mode == "rad_only":
        return list(selected)
    return list(geo_cols) + list(selected)


def oof_high_risk(sweep, mode, df, geo_cols, rad_cols, y, skf, class_list):
    n, k = len(df), len(class_list)
    class_index = {int(c): i for i, c in enumerate(class_list)}
    oof_proba = np.zeros((n, k), dtype=float)
    for tr, va in skf.split(df, y):
        y_tr = y[tr]
        feat = features_for_fold(sweep, mode, df, tr, y_tr, geo_cols, rad_cols)
        X_tr, X_va = sweep.impute_train_val(
            df.iloc[tr][feat].astype(float), df.iloc[va][feat].astype(float)
        )
        model = fit_brf(X_tr, y_tr)
        proba = model.predict_proba(X_va)
        aligned = np.zeros((len(va), k), dtype=float)
        for j, c in enumerate(model.classes_):
            aligned[:, class_index[int(c)]] = proba[:, j]
        oof_proba[va] = aligned
    high_idx = [class_index[c] for c in class_list if c in HIGH_LABELS]
    p_high = oof_proba[:, high_idx].sum(axis=1)
    y_high = np.isin(y, list(HIGH_LABELS)).astype(int)
    return p_high, y_high, oof_proba


def multiclass_brier(y, proba, class_list):
    y_oh = np.zeros_like(proba)
    idx = {int(c): i for i, c in enumerate(class_list)}
    for i, yi in enumerate(y):
        y_oh[i, idx[int(yi)]] = 1.0
    return float(np.mean(np.sum((proba - y_oh) ** 2, axis=1)))


def hosmer_lemeshow(y, p, n_bins=N_BINS):
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    dfg = pd.DataFrame({"y": y, "p": p})
    dfg["bin"] = pd.qcut(dfg["p"], q=n_bins, duplicates="drop")
    rows = []
    for _, g in dfg.groupby("bin", observed=True):
        n = len(g)
        o = float(g["y"].sum())
        e = float(g["p"].sum())
        pi = float(g["p"].mean())
        denom = n * pi * (1.0 - pi)
        rows.append((o, e, denom))
    hl = float(sum((o - e) ** 2 / max(denom, 1e-12) for o, e, denom in rows))
    g = len(rows)
    dof = max(g - 2, 1)
    pval = float(1.0 - chi2.cdf(hl, dof))
    return hl, pval, g, dof


def net_benefit(y, p, thresholds):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n = len(y)
    out = []
    for t in thresholds:
        if t <= 0:
            pred = np.ones(n, dtype=bool)
        elif t >= 1:
            pred = np.zeros(n, dtype=bool)
        else:
            pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        odds = t / max(1.0 - t, 1e-12)
        out.append(tp / n - fp / n * odds)
    return np.array(out, dtype=float)


def treat_all_nb(prevalence, thresholds):
    out = []
    for t in thresholds:
        if t >= 1:
            out.append(0.0)
        else:
            out.append(prevalence - (1.0 - prevalence) * (t / max(1.0 - t, 1e-12)))
    return np.array(out, dtype=float)


def plot_table(rows, out: Path):
    col_labels = ["模型", "Macro-F1", "Micro-F1", "QWK", "Kappa", "组别"]
    cell = []
    for r in rows:
        cell.append([
            r["模型"],
            f"{r['Macro-F1']:.3f}",
            f"{r['Micro-F1']:.3f}",
            f"{r['QWK']:.3f}",
            f"{r['Kappa']:.3f}",
            r["组别"],
        ])
    fig, ax = plt.subplots(figsize=(8.4, 2.8))
    ax.axis("off")
    ax.set_title("三种特征方案最优模型（BalancedRF）", pad=8, fontsize=12)
    table = ax.table(cellText=cell, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.45)
    for (row, col), cell_obj in table.get_celld().items():
        cell_obj.set_edgecolor("#d0d0d0")
        if row == 0:
            cell_obj.set_facecolor("#ffffff")
            cell_obj.set_text_props(weight="bold")
        elif row % 2 == 0:
            cell_obj.set_facecolor("#f2f2f2")
        else:
            cell_obj.set_facecolor("#ffffff")
        if col == 3 and row > 0:
            cell_obj.set_text_props(weight="bold")
    savefig(fig, out)


def plot_calibration(series, out: Path):
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    ax.plot([0, 1], [0, 1], color="#b0b0b0", lw=1.0, label="Perfectly calibrated")
    for name, color, y, p, brier, hl, hlp in series:
        frac, meanp = calibration_curve(y, p, n_bins=N_BINS, strategy="quantile")
        ax.plot(
            meanp, frac, color=color, marker="s", ms=6, lw=1.6,
            label=f"{name}\nBrier={brier:.3f}, HL p={'<.001' if hlp < 0.001 else f'{hlp:.3f}'}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration (OOF, 难度 4/5 vs 1/2)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(True, ls=":", alpha=0.4)
    savefig(fig, out)


def plot_dca(series, prevalence, out: Path):
    thresholds = np.linspace(0.01, 0.99, 99)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot(thresholds, treat_all_nb(prevalence, thresholds), color="black", lw=1.3, label="Treat all")
    ax.plot(thresholds, np.zeros_like(thresholds), color="#888888", lw=1.1, label="Treat none")
    for name, color, y, p, *_rest in series:
        ax.plot(thresholds, net_benefit(y, p, thresholds), color=color, lw=1.8, label=name)
    ax.set_xlim(0, 1)
    ymax = max(0.25, prevalence * 1.15)
    ax.set_ylim(-0.05, ymax)
    ax.set_xlabel("Threshold Probability")
    ax.set_ylabel("Net Benefit")
    ax.set_title("Model for DCA (OOF, 难度 4/5 vs 1/2)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(True, ls=":", alpha=0.4)
    savefig(fig, out)


def table_rows_from_metrics(metrics: pd.DataFrame):
    name_map = {
        "仅几何特征": "仅几何特征",
        "仅影像组学特征": "仅影像组学特征",
        "几何 + 影像组学": "几何+组学混合特征",
    }
    table_rows = []
    for src, dst in name_map.items():
        sub = metrics[(metrics["实验"] == src) & (metrics["模型"] == "BalancedRF")]
        for _, r in sub.iterrows():
            table_rows.append({
                "模型": dst,
                "Macro-F1": float(r["Macro-F1"]),
                "Micro-F1": float(r["Micro-F1"]),
                "QWK": float(r["QWK"]),
                "Kappa": float(r["Kappa"]),
                "组别": r["组别"],
            })
    return [r for r in table_rows if r["组别"] == "训练集"] + [
        r for r in table_rows if r["组别"] == "测试集"
    ]


def series_from_high_risk_csvs():
    series = []
    hl_rows = []
    for mode, title, color in MODE_META:
        path = OUT / f"{mode}_oof_high_risk.csv"
        if not path.exists():
            raise FileNotFoundError(f"缺少 {path.name}，请先跑完整脚本或确认已提交该 CSV")
        df = pd.read_csv(path)
        y_high = df["y_high"].to_numpy().astype(int)
        p_high = df["p_high"].to_numpy().astype(float)
        brier = float(np.mean((p_high - y_high) ** 2))
        hl, hlp, g, dof = hosmer_lemeshow(y_high, p_high)
        slope, intercept, *_ = linregress(p_high, y_high)
        series.append((title, color, y_high, p_high, brier, hl, hlp))
        hl_rows.append({
            "方案": title,
            "模型": "BalancedRF",
            "终点": "难度4/5 vs 1/2",
            "n": int(len(y_high)),
            "n_high": int(y_high.sum()),
            "Brier": brier,
            "HL_statistic": hl,
            "HL_df": dof,
            "HL_bins": g,
            "HL_p": hlp,
            "calibration_slope": float(slope),
            "calibration_intercept": float(intercept),
        })
    return series, pd.DataFrame(hl_rows)


def main_from_csv():
    """Redraw table / calibration / DCA from committed CSVs. No retraining."""
    metrics = pd.read_csv(OUT / "all_experiments_metrics.csv")
    table_rows = table_rows_from_metrics(metrics)
    plot_table(table_rows, OUT / "best3_metrics_table")
    pd.DataFrame(table_rows).to_csv(OUT / "best3_metrics_table.csv", index=False, float_format="%.4f")
    series, hl_df = series_from_high_risk_csvs()
    prevalence = float(series[0][2].mean())
    plot_calibration(series, OUT / "best3_calibration")
    plot_dca(series, prevalence, OUT / "best3_dca")
    print(hl_df.to_string(index=False))
    print("from-csv done", OUT)


def main():
    sweep = load_sweep()
    scores = sweep.load_scores()
    df, geo_cols, rad_cols = sweep.build_dataset(scores)
    y = df["difficulty"].to_numpy()
    class_list = np.sort(np.unique(y))
    n_splits, split_note = sweep.choose_n_splits(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    print(split_note)
    print("best model in all 3 modes: BalancedRF")

    metrics = pd.read_csv(OUT / "all_experiments_metrics.csv")
    table_rows = table_rows_from_metrics(metrics)
    plot_table(table_rows, OUT / "best3_metrics_table")
    pd.DataFrame(table_rows).to_csv(OUT / "best3_metrics_table.csv", index=False, float_format="%.4f")

    series = []
    hl_rows = []
    for mode, title, color in MODE_META:
        print("OOF probabilities", mode, flush=True)
        p_high, y_high, proba = oof_high_risk(
            sweep, mode, df, geo_cols, rad_cols, y, skf, class_list
        )
        brier = float(np.mean((p_high - y_high) ** 2))
        mbrier = multiclass_brier(y, proba, class_list)
        hl, hlp, g, dof = hosmer_lemeshow(y_high, p_high)
        slope, intercept, *_ = linregress(p_high, y_high)
        series.append((title, color, y_high, p_high, brier, hl, hlp))
        hl_rows.append({
            "方案": title,
            "模型": "BalancedRF",
            "终点": "难度4/5 vs 1/2",
            "n": int(len(y_high)),
            "n_high": int(y_high.sum()),
            "Brier": brier,
            "multiclass_Brier": mbrier,
            "HL_statistic": hl,
            "HL_df": dof,
            "HL_bins": g,
            "HL_p": hlp,
            "calibration_slope": float(slope),
            "calibration_intercept": float(intercept),
        })
        pd.DataFrame({"case_id": df["case_id"], "y": y, "y_high": y_high, "p_high": p_high}).to_csv(
            OUT / f"{mode}_oof_high_risk.csv", index=False, float_format="%.6f"
        )

    hl_df = pd.DataFrame(hl_rows)
    hl_df.to_csv(OUT / "best3_brier_hl.csv", index=False, float_format="%.4f")
    prevalence = float(series[0][2].mean())
    plot_calibration(series, OUT / "best3_calibration")
    plot_dca(series, prevalence, OUT / "best3_dca")
    (OUT / "best3_calib_meta.json").write_text(
        json.dumps({
            "best_model": "BalancedRF",
            "endpoint": "binary collapse of ordinal difficulty: {4,5} vs {1,2}",
            "risk": "P(class=4)+P(class=5) from OOF BalancedRF",
            "hl_bins": N_BINS,
            "note": "n=53 and only 10 high-difficulty cases; HL is underpowered and bin-dependent.",
            "split": split_note,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(hl_df.to_string(index=False))
    print("done", OUT)


if __name__ == "__main__":
    if "--from-csv" in sys.argv:
        main_from_csv()
    else:
        main()
