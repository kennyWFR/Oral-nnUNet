"""
试点：折内组学筛选策略对照（固定 BalancedRF + 几何全量 + 分层4折 OOF）。

方案：
  1) spearman_decorr  —— 现方案（Spearman + |ρ|去相关，5–10）
  2) mrmr            —— 折内 mRMR（FCD：相关−冗余），取 k=10
  3) lasso           —— Spearman 预筛 top200 → 折内 L1 多项 LR，最多 10
  4) spearman_mrmr   —— Spearman 预筛 top200 → 去相关 → mRMR→10（贴近参考稿）
  5) spearman_lasso  —— Spearman 预筛 top200 → 去相关 → LASSO→≤10

主指标：OOF QWK；旁报 Acc / Macro-F1。
不做 1vs2 专用探索。
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
DIFFICULTY_FILE = PROJECT / "asset" / "难度评分"
GEO_CSV = OUT / "scored_single_stone_geometry.csv"
RAD_CSV = OUT / "scored_single_stone_radiomics.csv"
RANDOM_STATE = 42
N_SPLITS = 4
MIN_RAD, MAX_RAD, CORR_TH = 5, 10, 0.95
PREFILTER_TOP = 200
LABELS_5 = [1, 2, 3, 4, 5]
PROCEDURE = {
    1: "直接口内切开",
    2: "内镜辅助口内切口",
    3: "内镜+网篮",
    4: "碎石",
    5: "口外切口/未取出",
}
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
PREFIX = "compare_rad_select_mrmr_lasso_strat4"
METHODS = [
    "spearman_decorr",
    "mrmr",
    "lasso",
    "spearman_mrmr",
    "spearman_lasso",
]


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


def _drop_constant(X: pd.DataFrame) -> pd.DataFrame:
    return X.loc[:, X.std(numeric_only=True) > 1e-8].copy()


def _spearman_scores(X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    scores: dict[str, float] = {}
    for col in X.columns:
        rho, _ = spearmanr(X[col].to_numpy(), y)
        scores[col] = float(abs(rho)) if np.isfinite(rho) else 0.0
    return scores


def _decorr_greedy(X: pd.DataFrame, ranked_cols: list[str], max_k: int, corr_th: float) -> list[str]:
    selected: list[str] = []
    for col in ranked_cols:
        if len(selected) >= max_k:
            break
        if not selected:
            selected.append(col)
            continue
        if all(abs(X[col].corr(X[s])) <= corr_th for s in selected):
            selected.append(col)
    return selected


def _pad_to_min(selected: list[str], ranked: list[str], min_k: int) -> list[str]:
    out = list(selected)
    for col in ranked:
        if col not in out:
            out.append(col)
        if len(out) >= min_k:
            break
    return out


def select_spearman_decorr(X: pd.DataFrame, y: np.ndarray) -> list[str]:
    """现方案。"""
    X = _drop_constant(X)
    if X.shape[1] == 0:
        return []
    scores = _spearman_scores(X, y)
    ranked = [c for c, _ in sorted(scores.items(), key=lambda t: t[1], reverse=True)]
    selected = _decorr_greedy(X, ranked, MAX_RAD, CORR_TH)
    if len(selected) < MIN_RAD:
        selected = _pad_to_min(selected, ranked, MIN_RAD)
    return selected[:MAX_RAD]


def select_mrmr(X: pd.DataFrame, y: np.ndarray, k: int = MAX_RAD) -> list[str]:
    """mRMR-FCD：relevance(|Spearman|) − mean |corr| to selected。"""
    X = _drop_constant(X)
    if X.shape[1] == 0:
        return []
    k = min(k, X.shape[1])
    rel = _spearman_scores(X, y)
    remaining = list(X.columns)
    selected: list[str] = []
    first = max(remaining, key=lambda c: rel[c])
    selected.append(first)
    remaining.remove(first)
    # 预计算相关矩阵加速
    corr = X.corr().abs().fillna(0.0)
    while len(selected) < k and remaining:
        best, best_score = None, -1e18
        for c in remaining:
            red = float(corr.loc[c, selected].mean()) if selected else 0.0
            score = rel[c] - red
            if score > best_score:
                best_score = score
                best = c
        assert best is not None
        selected.append(best)
        remaining.remove(best)
    if len(selected) < MIN_RAD:
        ranked = [c for c, _ in sorted(rel.items(), key=lambda t: t[1], reverse=True)]
        selected = _pad_to_min(selected, ranked, MIN_RAD)
    return selected[:MAX_RAD]


def select_lasso(X: pd.DataFrame, y: np.ndarray, prefiltered: bool = False) -> list[str]:
    """
    L1 多项逻辑回归选特征。
    若未预筛：先 Spearman top PREFILTER_TOP，再 LASSO（小样本稳定性）。
    """
    X = _drop_constant(X)
    if X.shape[1] == 0:
        return []
    scores = _spearman_scores(X, y)
    ranked = [c for c, _ in sorted(scores.items(), key=lambda t: t[1], reverse=True)]
    if not prefiltered and X.shape[1] > PREFILTER_TOP:
        keep = ranked[:PREFILTER_TOP]
        X = X[keep]
        ranked = keep

    Xn = X.replace([np.inf, -np.inf], np.nan)
    Xn = Xn.fillna(Xn.median(numeric_only=True))
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xn.to_numpy(dtype=float))

    # 折内再 CV 选 C；样本量小时 cv 取 min(3, 最少类频数)
    _, counts = np.unique(y, return_counts=True)
    inner_cv = max(2, min(3, int(counts.min())))
    # sklearn>=1.8: multinomial 为多分类默认，不再传 multi_class
    clf = LogisticRegressionCV(
        Cs=8,
        cv=inner_cv,
        penalty="l1",
        solver="saga",
        scoring="neg_log_loss",
        max_iter=4000,
        tol=1e-3,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
    )
    clf.fit(Xs, y)
    # coef_: (n_classes, n_features)
    importance = np.abs(clf.coef_).sum(axis=0)
    order = np.argsort(-importance)
    nz = [Xn.columns[i] for i in order if importance[i] > 1e-8]
    if len(nz) >= MIN_RAD:
        return nz[:MAX_RAD]
    # 系数几乎全零时退回 Spearman
    return ranked[:MAX_RAD]


def select_spearman_mrmr(X: pd.DataFrame, y: np.ndarray) -> list[str]:
    """参考稿取向：Spearman 预筛 → 去相关 → mRMR。"""
    X = _drop_constant(X)
    if X.shape[1] == 0:
        return []
    scores = _spearman_scores(X, y)
    ranked = [c for c, _ in sorted(scores.items(), key=lambda t: t[1], reverse=True)]
    X2 = X[ranked[:PREFILTER_TOP]] if X.shape[1] > PREFILTER_TOP else X
    ranked2 = [c for c in ranked if c in X2.columns]
    # 去相关放宽到最多 50，再交给 mRMR
    decorr = _decorr_greedy(X2, ranked2, max_k=50, corr_th=CORR_TH)
    if len(decorr) < MIN_RAD:
        decorr = _pad_to_min(decorr, ranked2, MIN_RAD)
    return select_mrmr(X2[decorr], y, k=MAX_RAD)


def select_spearman_lasso(X: pd.DataFrame, y: np.ndarray) -> list[str]:
    """参考稿取向：Spearman 预筛 → 去相关 → LASSO。"""
    X = _drop_constant(X)
    if X.shape[1] == 0:
        return []
    scores = _spearman_scores(X, y)
    ranked = [c for c, _ in sorted(scores.items(), key=lambda t: t[1], reverse=True)]
    X2 = X[ranked[:PREFILTER_TOP]] if X.shape[1] > PREFILTER_TOP else X
    ranked2 = [c for c in ranked if c in X2.columns]
    decorr = _decorr_greedy(X2, ranked2, max_k=50, corr_th=CORR_TH)
    if len(decorr) < MIN_RAD:
        decorr = _pad_to_min(decorr, ranked2, MIN_RAD)
    return select_lasso(X2[decorr], y, prefiltered=True)


SELECTORS = {
    "spearman_decorr": select_spearman_decorr,
    "mrmr": select_mrmr,
    "lasso": select_lasso,
    "spearman_mrmr": select_spearman_mrmr,
    "spearman_lasso": select_spearman_lasso,
}


def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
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
    return df, geo_cols, rad_cols


def fit_brf(X_tr, y_tr, X_va):
    m = BalancedRandomForestClassifier(
        n_estimators=500,
        random_state=RANDOM_STATE,
        sampling_strategy="all",
        replacement=True,
        bootstrap=False,
        n_jobs=-1,
    )
    m.fit(X_tr, y_tr)
    return m.predict(X_va).astype(int)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    df, geo_cols, rad_cols = build_dataset(scores)
    y = df["difficulty"].to_numpy()
    print(f"入模 n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))}")
    print(
        "协议: BalancedRF + geo全量 + 折内组学筛选 | Stratified 4-fold | 主指标 OOF QWK",
        flush=True,
    )

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = {m: np.full(len(df), -1, dtype=int) for m in METHODS}
    fold_rows = []
    selected_per_fold: dict[str, dict] = {m: {} for m in METHODS}

    for fold_idx, (tr, va) in enumerate(skf.split(df, y), start=1):
        y_tr, y_va = y[tr], y[va]
        Xrad_tr = df.iloc[tr][rad_cols].astype(float)
        print(f"\n===== Fold {fold_idx}: n_tr={len(tr)} n_va={len(va)} =====", flush=True)
        for method in METHODS:
            selected = SELECTORS[method](Xrad_tr, y_tr)
            selected_per_fold[method][f"fold_{fold_idx}"] = selected
            feat = geo_cols + selected
            X_tr = df.iloc[tr][feat].astype(float)
            X_va = df.iloc[va][feat].astype(float)
            pred = fit_brf(X_tr, y_tr, X_va)
            oof[method][va] = pred
            m = metrics(y_va, pred)
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "method": method,
                    "n_rad": len(selected),
                    "n_features": len(feat),
                    "val_accuracy": m["accuracy"],
                    "val_qwk": m["qwk"],
                    "val_mae": m["mae"],
                    "val_macro_f1": m["macro_f1"],
                }
            )
            print(
                f"  [{method}] n_rad={len(selected)} "
                f"acc={m['accuracy']:.3f} qwk={m['qwk']:.3f}",
                flush=True,
            )

    summary_rows = []
    detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    for method in METHODS:
        m = metrics(y, oof[method])
        sub = pd.DataFrame(fold_rows)
        sub = sub[sub["method"] == method]
        cm = confusion_matrix(y, oof[method], labels=LABELS_5)
        recalls = {}
        for i, lab in enumerate(LABELS_5):
            row = cm[i]
            recalls[str(lab)] = float(row[i] / row.sum()) if row.sum() else None
        n_rads = [len(selected_per_fold[method][f"fold_{i}"]) for i in range(1, N_SPLITS + 1)]
        summary_rows.append(
            {
                "method": method,
                "model": "BalancedRF",
                "n_samples": len(df),
                "split_mode": f"stratified_{N_SPLITS}",
                "oof_accuracy": m["accuracy"],
                "oof_qwk": m["qwk"],
                "oof_mae": m["mae"],
                "oof_macro_f1": m["macro_f1"],
                "mean_fold_qwk": float(sub["val_qwk"].mean()),
                "std_fold_qwk": float(sub["val_qwk"].std()),
                "mean_n_rad": float(np.mean(n_rads)),
                "majority_baseline_acc": float((y == 1).mean()),
                "recall_1": recalls["1"],
                "recall_2": recalls["2"],
                "recall_4": recalls["4"],
                "recall_5": recalls["5"],
            }
        )
        detail[f"pred_{method}"] = oof[method]
        cm_df = pd.DataFrame(
            cm,
            index=[f"true_{i}_{PROCEDURE[i]}" for i in LABELS_5],
            columns=[f"pred_{i}" for i in LABELS_5],
        )
        cm_df.to_csv(OUT / f"{PREFIX}_{method}_confusion.csv", encoding="utf-8-sig")

    summary = pd.DataFrame(summary_rows).sort_values(
        ["oof_qwk", "oof_accuracy"], ascending=False
    )
    summary.to_csv(OUT / f"{PREFIX}_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(
        OUT / f"{PREFIX}_fold_metrics.csv", index=False, encoding="utf-8-sig"
    )
    detail.to_csv(OUT / f"{PREFIX}_oof_predictions.csv", index=False, encoding="utf-8-sig")
    with (OUT / f"{PREFIX}_selected_radiomics.json").open("w", encoding="utf-8") as f:
        json.dump(selected_per_fold, f, ensure_ascii=False, indent=2)
    with (OUT / f"{PREFIX}_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "protocol": "BalancedRF + geometry + fold-wise radiomics selection; StratifiedKFold(4)",
                "primary_metric": "oof_qwk",
                "methods": METHODS,
                "notes": {
                    "spearman_decorr": "current baseline",
                    "mrmr": "mRMR-FCD with |Spearman| relevance",
                    "lasso": "Spearman top200 then L1 multinomial LogisticRegressionCV",
                    "spearman_mrmr": "top200 -> decorr<=50 -> mRMR",
                    "spearman_lasso": "top200 -> decorr<=50 -> LASSO",
                    "no_binary_1vs2": True,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n===== OOF 汇总（按 QWK 排序）=====")
    print(
        summary[
            [
                "method",
                "oof_qwk",
                "oof_accuracy",
                "oof_macro_f1",
                "mean_n_rad",
                "recall_1",
                "recall_2",
                "recall_4",
                "recall_5",
            ]
        ].to_string(index=False)
    )
    best = summary.iloc[0]
    base = summary[summary["method"] == "spearman_decorr"].iloc[0]
    print(
        f"\n结论候选: 最佳={best['method']} (QWK={best['oof_qwk']:.4f}); "
        f"现方案 spearman_decorr QWK={base['oof_qwk']:.4f}"
    )
    print(f"写入: {OUT / (PREFIX + '_summary.csv')}")


if __name__ == "__main__":
    main()
