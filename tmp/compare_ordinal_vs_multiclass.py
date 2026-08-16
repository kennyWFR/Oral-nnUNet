"""
同一特征表上并排比较：有序 LogisticAT / 无序多项 LR / RF / GBDT。
任务按五分类标签空间 {1,2,3,4,5} 报告（本队列无类别 3，对应行列为 0）。

用法:
  C:\\Users\\Junbo\\miniconda3\\envs\\nnunet\\python.exe tmp/compare_ordinal_vs_multiclass.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mord import LogisticAT
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
GEO_CSV = OUT / "modeling_dataset_geometry_part.csv"
RAD_CSV = OUT / "scored_single_stone_radiomics.csv"
OOF_REF = OUT / "cv10_main_geo_stone_oof_predictions.csv"
RANDOM_STATE = 42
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


def select_radiomics(X: pd.DataFrame, y: np.ndarray, min_k=5, max_k=10, corr_th=0.95):
    X = X.loc[:, X.std() > 1e-8].copy()
    if X.shape[1] == 0:
        return []
    scores = {}
    for col in X.columns:
        rho, _ = spearmanr(X[col].to_numpy(), y)
        scores[col] = float(abs(rho)) if np.isfinite(rho) else 0.0
    ranked = sorted(scores.items(), key=lambda t: t[1], reverse=True)
    selected: list[str] = []
    for col, _ in ranked:
        if len(selected) >= max_k:
            break
        if not selected:
            selected.append(col)
            continue
        if all(abs(X[col].corr(X[s])) <= corr_th for s in selected):
            selected.append(col)
    if len(selected) < min_k:
        for col, _ in ranked:
            if col not in selected:
                selected.append(col)
            if len(selected) >= min_k:
                break
    return selected[:max_k]


def encode(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return np.searchsorted(classes, y)


def decode(yp: np.ndarray, classes: np.ndarray) -> np.ndarray:
    idx = np.clip(np.rint(yp), 0, len(classes) - 1).astype(int)
    return classes[idx]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def load_difficulty_scores() -> dict[str, int]:
    path = PROJECT / "asset" / "难度评分"
    scores: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            scores[parts[0]] = int(parts[1])
    return scores


def load_dataset() -> tuple[pd.DataFrame, list[str], list[str]]:
    """特征可复用已提取 CSV；难度标签一律以当前 asset/难度评分 为准（不沿用历史 difficulty 列）。"""
    scores = load_difficulty_scores()
    geo = pd.read_csv(GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    geo_cols = [c for c in GEO_FEATURE_COLS if c in geo.columns]

    rad = pd.read_csv(RAD_CSV)
    rad = rad[(rad["radiomics_status"] == "ok") & (rad["stone_count_in_image"] == 1)].copy()
    rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)
    rad_cols = [c for c in rad.columns if c not in META and c not in GEO_FEATURE_COLS]
    merged = geo[["image_id", "case_id", "stone_id"] + geo_cols].merge(
        rad[["case_id", "stone_id"] + rad_cols],
        on=["case_id", "stone_id"],
        how="inner",
    )
    merged["difficulty"] = merged["case_id"].map(scores)
    before = len(merged)
    merged = merged[merged["difficulty"].notna()].copy()
    merged["difficulty"] = merged["difficulty"].astype(int)
    print(
        f"难度标签来源: asset/难度评分（{len(scores)} 条）；"
        f"特征合并 {before} → 有分入模 {len(merged)}"
    )
    return merged, geo_cols, rad_cols


def fit_predict_fold(
    name: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    present_classes: np.ndarray,
) -> np.ndarray:
    if name == "ordinal_AT":
        sc = StandardScaler().fit(X_tr)
        model = LogisticAT(alpha=1.0)
        model.fit(sc.transform(X_tr), encode(y_tr, present_classes))
        return decode(model.predict(sc.transform(X_va)), present_classes)
    if name == "multinomial_LR":
        sc = StandardScaler().fit(X_tr)
        model = LogisticRegression(max_iter=5000, C=1.0)
        model.fit(sc.transform(X_tr), y_tr)
        return model.predict(sc.transform(X_va)).astype(int)
    if name == "RF":
        model = RandomForestClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr)
        return model.predict(X_va).astype(int)
    if name == "GBDT_LGBM":
        model = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            verbose=-1,
        )
        model.fit(X_tr, y_tr)
        return model.predict(X_va).astype(int)
    raise ValueError(name)


def run_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    feature_set_name: str,
    n_splits: int,
    stratified: bool,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    y = df["difficulty"].to_numpy()
    present = np.sort(np.unique(y))
    models = ["ordinal_AT", "multinomial_LR", "RF", "GBDT_LGBM"]

    if stratified:
        min_n = int(np.min(np.unique(y, return_counts=True)[1]))
        if min_n < n_splits:
            raise ValueError(f"无法分层 {n_splits} 折：最少类仅 {min_n} 例")
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
        )
        splits = list(splitter.split(df, y))
        mode = f"stratified_{n_splits}"
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        splits = list(splitter.split(df))
        mode = f"kfold_{n_splits}"

    oof = {m: np.full(len(df), -1, dtype=int) for m in models}
    fold_rows = []

    for fold_idx, (tr, va) in enumerate(splits, start=1):
        X_tr = df.iloc[tr][feature_cols].astype(float)
        X_va = df.iloc[va][feature_cols].astype(float)
        y_tr = y[tr]
        y_va = y[va]
        fold_classes = np.sort(np.unique(y_tr))
        for name in models:
            pred = fit_predict_fold(name, X_tr, y_tr, X_va, fold_classes)
            oof[name][va] = pred
            m = metrics(y_va, pred)
            fold_rows.append(
                {
                    "feature_set": feature_set_name,
                    "split_mode": mode,
                    "fold": fold_idx,
                    "model": name,
                    "val_accuracy": m["accuracy"],
                    "val_qwk": m["qwk"],
                    "val_mae": m["mae"],
                    "val_macro_f1": m["macro_f1"],
                }
            )

    summary_rows = []
    for name in models:
        m = metrics(y, oof[name])
        fold_df = pd.DataFrame(fold_rows)
        sub = fold_df[fold_df["model"] == name]
        summary_rows.append(
            {
                "feature_set": feature_set_name,
                "split_mode": mode,
                "model": name,
                "n_samples": len(df),
                "n_features": len(feature_cols),
                "present_classes": ",".join(map(str, present.tolist())),
                "label_space": "1-5",
                "oof_accuracy": m["accuracy"],
                "oof_qwk": m["qwk"],
                "oof_mae": m["mae"],
                "oof_macro_f1": m["macro_f1"],
                "mean_fold_acc": float(sub["val_accuracy"].mean()),
                "std_fold_acc": float(sub["val_accuracy"].std()),
                "mean_fold_qwk": float(sub["val_qwk"].mean()),
                "majority_baseline_acc": float((y == 1).mean()),
            }
        )
        cm = confusion_matrix(y, oof[name], labels=LABELS_5)
        cm_df = pd.DataFrame(
            cm,
            index=[f"true_{i}_{PROCEDURE[i]}" for i in LABELS_5],
            columns=[f"pred_{i}" for i in LABELS_5],
        )
        cm_df.to_csv(
            OUT
            / f"compare_{feature_set_name}_{mode}_{name}_confusion_5class.csv",
            encoding="utf-8-sig",
        )

    detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    for name in models:
        detail[f"pred_{name}"] = oof[name]
    detail.to_csv(
        OUT / f"compare_{feature_set_name}_{mode}_oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(fold_rows).to_csv(
        OUT / f"compare_{feature_set_name}_{mode}_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return pd.DataFrame(summary_rows), oof


def run_cv_geo_plus_rad(
    df: pd.DataFrame,
    geo_cols: list[str],
    rad_cols: list[str],
    n_splits: int,
    stratified: bool,
) -> pd.DataFrame:
    """折内筛选组学后，四模型共用同一折内特征表。"""
    y = df["difficulty"].to_numpy()
    present = np.sort(np.unique(y))
    models = ["ordinal_AT", "multinomial_LR", "RF", "GBDT_LGBM"]
    feature_set_name = "geo_plus_rad_foldselect"

    if stratified:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
        )
        splits = list(splitter.split(df, y))
        mode = f"stratified_{n_splits}"
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        splits = list(splitter.split(df))
        mode = f"kfold_{n_splits}"

    oof = {m: np.full(len(df), -1, dtype=int) for m in models}
    fold_rows = []
    selected_per_fold = {}

    for fold_idx, (tr, va) in enumerate(splits, start=1):
        y_tr = y[tr]
        y_va = y[va]
        selected = select_radiomics(df.iloc[tr][rad_cols].astype(float), y_tr)
        selected_per_fold[f"fold_{fold_idx}"] = selected
        feat_cols = geo_cols + selected
        X_tr = df.iloc[tr][feat_cols].astype(float)
        X_va = df.iloc[va][feat_cols].astype(float)
        fold_classes = np.sort(np.unique(y_tr))
        for name in models:
            pred = fit_predict_fold(name, X_tr, y_tr, X_va, fold_classes)
            oof[name][va] = pred
            m = metrics(y_va, pred)
            fold_rows.append(
                {
                    "feature_set": feature_set_name,
                    "split_mode": mode,
                    "fold": fold_idx,
                    "model": name,
                    "n_features": len(feat_cols),
                    "val_accuracy": m["accuracy"],
                    "val_qwk": m["qwk"],
                    "val_mae": m["mae"],
                    "val_macro_f1": m["macro_f1"],
                }
            )

    summary_rows = []
    for name in models:
        m = metrics(y, oof[name])
        fold_df = pd.DataFrame(fold_rows)
        sub = fold_df[fold_df["model"] == name]
        summary_rows.append(
            {
                "feature_set": feature_set_name,
                "split_mode": mode,
                "model": name,
                "n_samples": len(df),
                "n_features": "geo24+rad5to10_foldwise",
                "present_classes": ",".join(map(str, present.tolist())),
                "label_space": "1-5",
                "oof_accuracy": m["accuracy"],
                "oof_qwk": m["qwk"],
                "oof_mae": m["mae"],
                "oof_macro_f1": m["macro_f1"],
                "mean_fold_acc": float(sub["val_accuracy"].mean()),
                "std_fold_acc": float(sub["val_accuracy"].std()),
                "mean_fold_qwk": float(sub["val_qwk"].mean()),
                "majority_baseline_acc": float((y == 1).mean()),
            }
        )
        cm = confusion_matrix(y, oof[name], labels=LABELS_5)
        cm_df = pd.DataFrame(
            cm,
            index=[f"true_{i}_{PROCEDURE[i]}" for i in LABELS_5],
            columns=[f"pred_{i}" for i in LABELS_5],
        )
        cm_df.to_csv(
            OUT
            / f"compare_{feature_set_name}_{mode}_{name}_confusion_5class.csv",
            encoding="utf-8-sig",
        )

    detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    for name in models:
        detail[f"pred_{name}"] = oof[name]
    detail.to_csv(
        OUT / f"compare_{feature_set_name}_{mode}_oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(fold_rows).to_csv(
        OUT / f"compare_{feature_set_name}_{mode}_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with (OUT / f"compare_{feature_set_name}_{mode}_selected_radiomics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(selected_per_fold, f, ensure_ascii=False, indent=2)
    return pd.DataFrame(summary_rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, geo_cols, rad_cols = load_dataset()
    print(f"样本 {len(df)} | 几何 {len(geo_cols)} | 组学候选 {len(rad_cols)}")
    print(df["difficulty"].value_counts().sort_index())

    summaries = []

    # 主报告：固定几何特征表 + 分层 4 折（最少类=4）
    s1, _ = run_cv(df, geo_cols, "geo24", n_splits=4, stratified=True)
    summaries.append(s1)
    print("\n=== geo24 / stratified 4-fold ===")
    print(s1[["model", "oof_accuracy", "oof_qwk", "majority_baseline_acc"]].to_string(index=False))

    # 对照：几何+折内组学，同样分层 4 折，四模型共用折内特征
    s2 = run_cv_geo_plus_rad(df, geo_cols, rad_cols, n_splits=4, stratified=True)
    summaries.append(s2)
    print("\n=== geo+rad fold-select / stratified 4-fold ===")
    print(s2[["model", "oof_accuracy", "oof_qwk", "majority_baseline_acc"]].to_string(index=False))

    # 与近期主流程对齐：非分层 10 折 + 几何
    s3, _ = run_cv(df, geo_cols, "geo24", n_splits=10, stratified=False)
    summaries.append(s3)
    print("\n=== geo24 / kfold 10 (unstratified) ===")
    print(s3[["model", "oof_accuracy", "oof_qwk", "majority_baseline_acc"]].to_string(index=False))

    all_sum = pd.concat(summaries, ignore_index=True)
    out_csv = OUT / "compare_models_acc_qwk_summary.csv"
    all_sum.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n汇总写入: {out_csv}")


if __name__ == "__main__":
    main()
