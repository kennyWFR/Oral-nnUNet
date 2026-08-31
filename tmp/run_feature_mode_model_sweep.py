# -*- coding: utf-8 -*-
"""Three feature modes × five classifiers for stone-procedure difficulty.

Feature modes
  geo_only   : 24 geometric features, all kept
  rad_only   : fold-internal Spearman top100 → mRMR-FCQ k=12
  geo_rad    : 24 geo + the same fold-internal 12 radiomics

Models: RF, BalancedRF (locked to current best hyperparams), XGBoost, SVM, HistGBDT.

Split: stratified K-fold OOF. 5-fold is requested but is impossible when any class
has <5 samples (here class 4 has n=4 in the complete-feature table). The script
falls back to n_splits = min(5, min class count).

Train-row metrics = mean of in-fold training predictions.
Test-row metrics  = pooled OOF (one prediction per patient).
Reported metrics: Macro-F1, Micro-F1, quadratic weighted Kappa (QWK), unweighted Kappa.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from matplotlib import font_manager
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "test" / "difficulty_model_trial" / "exp_geo_rad_hybrid"
DIFFICULTY_FILE = PROJECT / "asset" / "难度评分"
GEO_CSV = PROJECT / "test" / "difficulty_model_trial" / "scored_single_stone_geometry.csv"
RAD_CSV = PROJECT / "test" / "difficulty_model_trial" / "scored_single_stone_radiomics.csv"
RANDOM_STATE = 42
REQUESTED_FOLDS = 5

GEO_FEATURE_COLS = [
    "volume_mm3",
    "surface_area_mm2",
    "equivalent_diameter_mm",
    "max_feret_diameter_mm",
    "major_axis_length_mm",
    "minor_axis_length_mm",
    "axis_ratio_major_minor",
    "bbox_length_x_mm",
    "bbox_length_y_mm",
    "bbox_length_z_mm",
    "bbox_diagonal_mm",
    "sphericity",
    "compactness",
    "centroid_x_mm",
    "centroid_y_mm",
    "centroid_z_mm",
    "extraction_distance_mm",
    "min_surface_dist_voxels",
    "max_surface_dist_voxels",
    "vertical_distance_mm",
    "lr_line_distance_mm",
    "foot_to_left_mm",
    "foot_to_right_mm",
    "foot_lr_mid_offset_ratio",
]
META = {
    "image_id",
    "case_id",
    "stone_id",
    "stone_count_in_image",
    "centroid_i",
    "centroid_j",
    "centroid_k",
    "volume_voxels",
    "radiomics_status",
    "difficulty",
    "relation",
}
MODELS = ["RF", "BalancedRF", "XGBoost", "SVM", "HistGBDT"]
EXPERIMENTS = [
    ("geo_only", "仅几何特征"),
    ("rad_only", "仅影像组学特征"),
    ("geo_rad", "几何 + 影像组学"),
]
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "skyblue": "#56B4E9",
    "grey": "#999999",
    "black": "#000000",
}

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
    "axes.linewidth": 0.8,
    "font.size": 9,
})


def load_scores() -> dict[str, int]:
    scores: dict[str, int] = {}
    for line in DIFFICULTY_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            scores[parts[0]] = int(parts[1])
    return scores


def select_mrmr_fcq(X: pd.DataFrame, y: np.ndarray, k: int = 12, top: int = 100) -> list[str]:
    X = X.loc[:, X.std() > 1e-8].copy()
    if X.shape[1] == 0:
        return []
    scores = {}
    for c in X.columns:
        rho, _ = spearmanr(X[c].to_numpy(), y)
        scores[c] = float(abs(rho)) if np.isfinite(rho) else 0.0
    ranked = sorted(scores, key=scores.get, reverse=True)[: min(top, X.shape[1])]
    X = X[ranked]
    rel = {c: scores[c] for c in ranked}
    remaining = list(ranked)
    selected = [max(remaining, key=lambda c: rel[c])]
    remaining.remove(selected[0])
    corr = X.corr().abs().fillna(0.0)
    while len(selected) < min(k, X.shape[1]) and remaining:
        best, best_s = None, -1e18
        for c in remaining:
            red = float(corr.loc[c, selected].mean())
            sc = rel[c] / (red + 1e-8)
            if sc > best_s:
                best_s, best = sc, c
        selected.append(best)
        remaining.remove(best)
    return selected


METRIC_ORDER = ["Macro-F1", "Micro-F1", "QWK", "Kappa"]
BAR_COLORS = {
    "Macro-F1": "#0072B2",
    "Micro-F1": "#E69F00",
    "QWK": "#009E73",
    "Kappa": "#CC79A7",
}


def metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "Macro-F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Micro-F1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "QWK": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "Kappa": float(cohen_kappa_score(y_true, y_pred, weights=None)),
    }


def build_dataset(scores: dict[str, int]):
    geo = pd.read_csv(GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    geo_cols = [c for c in GEO_FEATURE_COLS if c in geo.columns]
    rad = pd.read_csv(RAD_CSV)
    rad = rad[(rad["radiomics_status"] == "ok") & (rad["stone_count_in_image"] == 1)].copy()
    rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)
    rad_cols = [c for c in rad.columns if c not in META and c not in GEO_FEATURE_COLS]
    df = geo[["image_id", "case_id", "stone_id"] + geo_cols].merge(
        rad[["case_id", "stone_id"] + rad_cols],
        on=["case_id", "stone_id"],
        how="inner",
    )
    df["difficulty"] = df["case_id"].map(scores)
    df = df[df["difficulty"].notna()].copy()
    df["difficulty"] = df["difficulty"].astype(int)
    return df.reset_index(drop=True), geo_cols, rad_cols


def impute_train_val(X_tr: pd.DataFrame, X_va: pd.DataFrame):
    med = X_tr.median(numeric_only=True)
    return X_tr.fillna(med), X_va.fillna(med)


def fit_predict(name: str, X_tr, y_tr, X_va, class_to_idx, idx_to_class):
    y_tr = np.asarray(y_tr)
    X_tr, X_va = impute_train_val(X_tr, X_va)
    if name == "RF":
        m = RandomForestClassifier(
            n_estimators=500, random_state=RANDOM_STATE,
            class_weight="balanced", n_jobs=-1,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_tr).astype(int), m.predict(X_va).astype(int)
    if name == "BalancedRF":
        m = BalancedRandomForestClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            n_jobs=-1,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_tr).astype(int), m.predict(X_va).astype(int)
    if name == "XGBoost":
        y_tr_enc = np.array([class_to_idx[int(v)] for v in y_tr])
        sw = compute_sample_weight(class_weight="balanced", y=y_tr_enc)
        m = XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=5,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            objective="multi:softprob",
            num_class=len(class_to_idx),
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        m.fit(X_tr, y_tr_enc, sample_weight=sw)

        def decode(pred_enc):
            return np.array([idx_to_class[int(i)] for i in pred_enc], dtype=int)

        return decode(m.predict(X_tr)), decode(m.predict(X_va))
    if name == "SVM":
        m = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
        ])
        m.fit(X_tr, y_tr)
        return m.predict(X_tr).astype(int), m.predict(X_va).astype(int)
    if name == "HistGBDT":
        sw = compute_sample_weight(class_weight="balanced", y=y_tr)
        m = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=8,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
        m.fit(X_tr, y_tr, sample_weight=sw)
        return m.predict(X_tr).astype(int), m.predict(X_va).astype(int)
    raise ValueError(name)


def choose_n_splits(y: np.ndarray) -> tuple[int, str]:
    counts = pd.Series(y).value_counts()
    min_n = int(counts.min())
    if min_n >= REQUESTED_FOLDS:
        return REQUESTED_FOLDS, f"分层 {REQUESTED_FOLDS} 折"
    note = (
        f"几何+组学齐全可入模 n={len(y)}，"
        f"类别分布 {counts.sort_index().to_dict()}。"
        f"最少一类仅 {min_n} 例，分层 {REQUESTED_FOLDS} 折无法保证每折都有该类，"
        f"因此改为分层 {min_n} 折 OOF。"
    )
    return min_n, note


def savefig(fig, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def plot_bar(df_test: pd.DataFrame, title: str, out: Path):
    models = df_test["模型"].tolist()
    x = np.arange(len(models), dtype=float)
    n_m = len(METRIC_ORDER)
    width = 0.18
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for i, metric in enumerate(METRIC_ORDER):
        offset = (i - (n_m - 1) / 2) * width
        ax.bar(
            x + offset,
            df_test[metric].to_numpy(),
            width,
            label=metric,
            color=BAR_COLORS[metric],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("OOF 指标")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=7)
    ax.yaxis.grid(True, ls=":", alpha=0.5)
    ax.set_axisbelow(True)
    savefig(fig, out)


LINE_STEM = {
    "Macro-F1": "macrof1",
    "Micro-F1": "microf1",
    "QWK": "qwk",
    "Kappa": "kappa",
}


def plot_line_one(df_train: pd.DataFrame, df_test: pd.DataFrame, metric: str, title: str, out: Path):
    models = df_test["模型"].tolist()
    tr = df_train.set_index("模型").loc[models, metric].to_numpy()
    te = df_test.set_index("模型").loc[models, metric].to_numpy()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(
        models, tr, color=PALETTE["blue"], marker="o", linestyle="-",
        markersize=7, label="训练集",
    )
    ax.plot(
        models, te, color=PALETTE["orange"], marker="s", linestyle="-",
        markersize=7, label="测试集 (OOF)",
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric)
    ax.set_xlabel("模型")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models)
    ax.set_title(f"{title} · {metric}")
    ax.legend(frameon=False, loc="best")
    ax.yaxis.grid(True, ls=":", alpha=0.5)
    ax.set_axisbelow(True)
    savefig(fig, out)


def plot_lines(df_train: pd.DataFrame, df_test: pd.DataFrame, title: str, out_dir: Path, mode: str):
    for metric, stem in LINE_STEM.items():
        plot_line_one(df_train, df_test, metric, title, out_dir / f"{mode}_line_{stem}")


def plot_table(df_train: pd.DataFrame, df_test: pd.DataFrame, title: str, out: Path):
    ordered = []
    for m in df_test["模型"]:
        for src, group in ((df_train, "训练集"), (df_test, "测试集")):
            r = src.set_index("模型").loc[m]
            ordered.append([m] + [float(r[k]) for k in METRIC_ORDER] + [group])
    col_labels = ["模型名称"] + METRIC_ORDER + ["组别"]
    cell = []
    for r in ordered:
        cell.append([r[0]] + [f"{v:.3f}" for v in r[1:5]] + [r[5]])
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.axis("off")
    ax.set_title(title, pad=8, fontsize=12)
    table = ax.table(cellText=cell, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.35)
    f1_col = 1 + METRIC_ORDER.index("Macro-F1")
    for (row, col), cell_obj in table.get_celld().items():
        cell_obj.set_edgecolor("#c5d0dc")
        if row == 0:
            cell_obj.set_facecolor("#9ec9e2")
            cell_obj.set_text_props(weight="bold", color="#1b2a3a")
        elif cell[row - 1][5] == "训练集":
            cell_obj.set_facecolor("#f4f7fa")
        else:
            cell_obj.set_facecolor("white")
        if col == f1_col and row > 0:
            cell_obj.set_text_props(weight="bold")
    savefig(fig, out)


def plot_confusion(y_true, y_pred, class_labels, title: str, out: Path, n: int):
    labels = list(class_labels)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    panels = (
        (axes[0], cm.astype(float), "counts", True),
        (axes[1], row_norm, "row-normalized", False),
    )
    for ax, mat, subtitle, show_int in panels:
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=(mat.max() if mat.max() > 0 else 1))
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels([str(c) for c in labels])
        ax.set_yticklabels([str(c) for c in labels])
        ax.set_xlabel("Predicted difficulty")
        ax.set_ylabel("True difficulty")
        ax.set_title(subtitle, fontsize=9)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j] if show_int else row_norm[i, j]
                text = f"{int(val)}" if show_int else f"{val:.2f}"
                ref = mat[i, j]
                color = "white" if ref > 0.55 * (mat.max() if mat.max() > 0 else 1) else "#1b2a3a"
                ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"{title}  (n={n})", fontsize=11, y=1.02)
    savefig(fig, out)
    pd.DataFrame(cm, index=[f"true_{c}" for c in labels], columns=[f"pred_{c}" for c in labels]).to_csv(
        out.with_name(out.name + "_counts.csv")
    )


def run_experiment(mode: str, df, geo_cols, rad_cols, y, skf, class_to_idx, idx_to_class):
    oof = {m: np.full(len(df), -1, dtype=int) for m in MODELS}
    train_metric_folds = {m: [] for m in MODELS}
    selected_log = []
    for fold_idx, (tr, va) in enumerate(skf.split(df, y), start=1):
        y_tr, y_va = y[tr], y[va]
        if mode == "geo_only":
            feat = list(geo_cols)
            selected_rad = []
        elif mode == "rad_only":
            selected_rad = select_mrmr_fcq(df.iloc[tr][rad_cols].astype(float), y_tr)
            feat = list(selected_rad)
        else:
            selected_rad = select_mrmr_fcq(df.iloc[tr][rad_cols].astype(float), y_tr)
            feat = list(geo_cols) + list(selected_rad)
        selected_log.append({"fold": fold_idx, "n_feat": len(feat), "radiomics": selected_rad})
        X_tr = df.iloc[tr][feat].astype(float)
        X_va = df.iloc[va][feat].astype(float)
        for name in MODELS:
            pred_tr, pred_va = fit_predict(name, X_tr, y_tr, X_va, class_to_idx, idx_to_class)
            oof[name][va] = pred_va
            train_metric_folds[name].append(metrics(y_tr, pred_tr))
        print(f"  {mode} fold {fold_idx}/{skf.get_n_splits()} n_feat={len(feat)}", flush=True)

    rows_test, rows_train = [], []
    for name in MODELS:
        te = metrics(y, oof[name])
        te["模型"] = name
        rows_test.append(te)
        tr_mean = {k: float(np.mean([d[k] for d in train_metric_folds[name]])) for k in te if k != "模型"}
        tr_mean["模型"] = name
        rows_train.append(tr_mean)
    return pd.DataFrame(rows_train), pd.DataFrame(rows_test), oof, selected_log


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stale = (
        "*_bar_qwk_macrof1.*",
        "*_line_qwk.*",
        "*_line_macrof1.*",
        "*_bar.png",
        "*_bar.svg",
        "*_line.png",
        "*_line.svg",
        "*_line_*.png",
        "*_line_*.svg",
        "*_table.png",
        "*_table.svg",
    )
    for pattern in stale:
        for p in OUT_DIR.glob(pattern):
            p.unlink()
    scores = load_scores()
    df, geo_cols, rad_cols = build_dataset(scores)
    y = df["difficulty"].to_numpy()
    present = np.sort(np.unique(y))
    class_to_idx = {int(c): i for i, c in enumerate(present)}
    idx_to_class = {i: int(c) for c, i in class_to_idx.items()}
    n_splits, split_note = choose_n_splits(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    print(f"标签文件 n={len(scores)}")
    print(f"入模 n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))}")
    print(split_note)
    print(f"geo={len(geo_cols)} rad={len(rad_cols)} models={MODELS}")

    meta = {
        "n_labels_file": len(scores),
        "n_modeled": int(len(df)),
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "n_splits": n_splits,
        "split_note": split_note,
        "balanced_rf": {
            "n_estimators": 500,
            "sampling_strategy": "all",
            "replacement": True,
            "bootstrap": False,
        },
        "radiomics_select": "fold-internal Spearman top100 → mRMR-FCQ k=12",
        "metrics": "Macro-F1 / Micro-F1 / QWK / unweighted Kappa",
        "train_row": "mean of in-fold training predictions",
        "test_row": "pooled OOF",
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    all_tables = []
    for mode, title in EXPERIMENTS:
        print(f"== {mode} {title} ==", flush=True)
        df_tr, df_te, oof, selected_log = run_experiment(
            mode, df, geo_cols, rad_cols, y, skf, class_to_idx, idx_to_class
        )
        df_tr.to_csv(OUT_DIR / f"{mode}_train_metrics.csv", index=False, float_format="%.4f")
        df_te.to_csv(OUT_DIR / f"{mode}_test_oof_metrics.csv", index=False, float_format="%.4f")
        oof_df = pd.DataFrame({"case_id": df["case_id"], "y_true": y})
        for name in MODELS:
            oof_df[name] = oof[name]
        oof_df.to_csv(OUT_DIR / f"{mode}_oof_predictions.csv", index=False)
        (OUT_DIR / f"{mode}_selected_radiomics.json").write_text(
            json.dumps(selected_log, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        plot_bar(df_te, title, OUT_DIR / f"{mode}_bar")
        plot_lines(df_tr, df_te, title, OUT_DIR, mode)
        plot_table(df_tr, df_te, f"{title} · 模型评估", OUT_DIR / f"{mode}_table")
        present = np.sort(np.unique(y))
        plot_confusion(
            y,
            oof["BalancedRF"],
            present,
            f"{title} · BalancedRF OOF",
            OUT_DIR / f"{mode}_confusion_BalancedRF",
            n=len(df),
        )

        a = df_tr.copy(); a["组别"] = "训练集"; a["实验"] = title
        b = df_te.copy(); b["组别"] = "测试集"; b["实验"] = title
        all_tables.append(pd.concat([a, b], ignore_index=True))

    summary = pd.concat(all_tables, ignore_index=True)
    summary = summary[["实验", "模型", "组别"] + METRIC_ORDER]
    summary.to_csv(OUT_DIR / "all_experiments_metrics.csv", index=False, float_format="%.4f")
    print("done", OUT_DIR)


def redraw_from_csv() -> None:
    for p in list(OUT_DIR.glob("*_line.png")) + list(OUT_DIR.glob("*_line.svg")):
        p.unlink()
    for mode, title in EXPERIMENTS:
        df_tr = pd.read_csv(OUT_DIR / f"{mode}_train_metrics.csv")
        df_te = pd.read_csv(OUT_DIR / f"{mode}_test_oof_metrics.csv")
        plot_bar(df_te, title, OUT_DIR / f"{mode}_bar")
        plot_lines(df_tr, df_te, title, OUT_DIR, mode)
        plot_table(df_tr, df_te, f"{title} · 模型评估", OUT_DIR / f"{mode}_table")
        oof_path = OUT_DIR / f"{mode}_oof_predictions.csv"
        if oof_path.exists():
            oof_df = pd.read_csv(oof_path)
            plot_confusion(
                oof_df["y_true"],
                oof_df["BalancedRF"],
                np.sort(oof_df["y_true"].unique()),
                f"{title} · BalancedRF OOF",
                OUT_DIR / f"{mode}_confusion_BalancedRF",
                n=len(oof_df),
            )
    print("redrawn", OUT_DIR)


if __name__ == "__main__":
    if "--plots-only" in sys.argv:
        redraw_from_csv()
    else:
        main()
