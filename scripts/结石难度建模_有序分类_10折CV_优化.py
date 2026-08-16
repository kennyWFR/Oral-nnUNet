"""
难度评分有序分类：核心函数（LogisticAT + 折内组学筛选 + inner CV 调 alpha）。

被 难度评分全流程.py 调用；也可单独做 10 折：
  python scripts/结石难度建模_有序分类_10折CV_优化.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from mord import LogisticAT
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "test" / "difficulty_model_trial"
RANDOM_STATE = 42
LABEL_MIN = 1
LABEL_MAX = 5  # 1口内切开 2内镜辅助口内 3内镜+网篮 4碎石 5口外/未取出
MIN_RAD_FEATURES = 5
MAX_RAD_FEATURES = 10
CORR_THRESHOLD = 0.95
ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
INNER_SPLITS = 3

PROCEDURE_LABELS = {
    1: "直接口内切开",
    2: "内镜辅助口内切口",
    3: "内镜+网篮（含辅助小切口）",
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

META_COLS = {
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


def clip_round_to_classes(y_pred: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """将连续/编码预测映射回原始术式标签。"""
    idx = np.clip(np.rint(y_pred), 0, len(classes) - 1).astype(int)
    return classes[idx]


def encode_labels(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """将原始标签编码为 0..K-1（mord 要求无空洞）。"""
    return np.searchsorted(classes, y)


def clip_round_ordinal(y_pred: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(y_pred), LABEL_MIN, LABEL_MAX).astype(int)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = clip_round_ordinal(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }


def univariate_spearman_scores(X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    scores: dict[str, float] = {}
    for col in X.columns:
        rho, _ = spearmanr(X[col].to_numpy(), y)
        scores[col] = float(abs(rho)) if np.isfinite(rho) else 0.0
    return scores


def select_radiomics_univariate(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    min_k: int = MIN_RAD_FEATURES,
    max_k: int = MAX_RAD_FEATURES,
    corr_threshold: float = CORR_THRESHOLD,
) -> list[str]:
    X = X_train.loc[:, X_train.std() > 1e-8].copy()
    if X.shape[1] == 0:
        return []
    ranked = sorted(
        univariate_spearman_scores(X, y_train).items(),
        key=lambda item: item[1],
        reverse=True,
    )
    selected: list[str] = []
    for col, _ in ranked:
        if len(selected) >= max_k:
            break
        if not selected:
            selected.append(col)
            continue
        if all(abs(X[col].corr(X[s])) <= corr_threshold for s in selected):
            selected.append(col)
    if len(selected) < min_k:
        for col, _ in ranked:
            if col not in selected:
                selected.append(col)
            if len(selected) >= min_k:
                break
    return selected[:max_k]


def _max_stratified_splits(y: np.ndarray, requested: int) -> int:
    """分层折数不能超过最少类的样本数。"""
    _, counts = np.unique(y, return_counts=True)
    max_splits = int(counts.min()) if len(counts) else 1
    return max(2, min(requested, max_splits)) if max_splits >= 2 else 1


def fit_logistic_at_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    alpha: float,
    classes: np.ndarray,
):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    model = LogisticAT(alpha=alpha)
    model.fit(X_tr, encode_labels(y_train, classes))
    return scaler, model


def predict_logistic_at(
    X: pd.DataFrame,
    scaler: StandardScaler,
    model: LogisticAT,
    classes: np.ndarray,
) -> np.ndarray:
    return clip_round_to_classes(model.predict(scaler.transform(X)), classes)


def make_predict_fn(scaler: StandardScaler, model: LogisticAT, classes: np.ndarray):
    def predict_fn(X: pd.DataFrame) -> np.ndarray:
        return predict_logistic_at(X, scaler, model, classes)

    return predict_fn


def tune_alpha_inner_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_inner: int,
    classes: np.ndarray,
) -> tuple[float, float]:
    n_inner = _max_stratified_splits(y_train, n_inner)
    if n_inner < 2 or len(y_train) < n_inner * 2:
        return 1.0, float("nan")
    # 内层折也必须保证每折训练集覆盖 classes 中全部类别，否则 encoding 与全量 classes 不一致
    # 这里仍用全量 classes 编码；若某内层折缺类，mord 仍可 fit（编码后有空洞会失败），
    # 故仅在 y_train 已含全部 classes 时做 inner CV，否则退回默认 alpha。
    if not np.all(np.isin(classes, np.unique(y_train))):
        return 1.0, float("nan")
    inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=RANDOM_STATE)
    best_alpha = 1.0
    best_score = -np.inf
    for alpha in ALPHA_GRID:
        inner_scores: list[float] = []
        try:
            for inner_tr, inner_va in inner.split(X_train, y_train):
                X_tr = X_train.iloc[inner_tr]
                X_va = X_train.iloc[inner_va]
                y_tr = y_train[inner_tr]
                y_va = y_train[inner_va]
                if not np.all(np.isin(classes, np.unique(y_tr))):
                    raise ValueError("inner fold missing class")
                scaler, model = fit_logistic_at_model(X_tr, y_tr, alpha, classes)
                pred = predict_logistic_at(X_va, scaler, model, classes)
                inner_scores.append(eval_metrics(y_va, pred)["qwk"])
        except ValueError:
            return 1.0, float("nan")
        mean_qwk = float(np.mean(inner_scores))
        if mean_qwk > best_score:
            best_score = mean_qwk
            best_alpha = alpha
    return best_alpha, best_score


def fit_logistic_at_tuned(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_inner: int,
    classes: np.ndarray,
) -> tuple[object, float, float]:
    best_alpha, inner_qwk = tune_alpha_inner_cv(X_train, y_train, n_inner, classes)
    scaler, model = fit_logistic_at_model(X_train, y_train, best_alpha, classes)
    return make_predict_fn(scaler, model, classes), best_alpha, inner_qwk


def run_cv_geo_stone(
    df: pd.DataFrame,
    geo_cols: list[str],
    rad_cols: list[str],
    n_splits: int = 10,
    n_inner: int = INNER_SPLITS,
    out_prefix: str = "cv10_main_geo_stone",
) -> pd.DataFrame:
    """主模型：几何 / 几何+结石组学，K 折 OOF（默认 10 折）。

    稀有类不足以分层时：坚持折数，改为非分层 KFold（不合并标签）。
    """
    y_all = df["difficulty"].to_numpy()
    classes = np.sort(np.unique(y_all))
    print(f"有序类别（入模）: {classes.tolist()}")
    if n_splits < 2:
        raise ValueError("折数 < 2，无法交叉验证")
    if len(df) < n_splits:
        raise ValueError(f"样本数 {len(df)} < 折数 {n_splits}")

    _, counts = np.unique(y_all, return_counts=True)
    min_class_n = int(counts.min())
    use_stratified = min_class_n >= n_splits
    if use_stratified:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
        )
        split_iter = splitter.split(df, y_all)
        split_mode = "stratified"
        print(f"使用分层 {n_splits} 折（最少类 {min_class_n} 例）")
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        split_iter = splitter.split(df)
        split_mode = "kfold_unstratified"
        print(
            f"警告: 最少类仅 {min_class_n} 例 < {n_splits}，"
            f"坚持 {n_splits} 折并放弃分层（KFold，不合并稀有类）"
        )

    fold_rows: list[dict] = []
    mismatch_rows: list[pd.DataFrame] = []
    rad_per_fold: dict[str, list[str]] = {}
    alpha_per_fold: dict[str, float] = {}

    models_keys = ["A_geo", "B_geo+stone_rad"]
    oof_preds = {k: np.full(len(df), -1, dtype=int) for k in models_keys}

    for fold_idx, (train_idx, val_idx) in enumerate(split_iter, start=1):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        y_train = train_df["difficulty"].to_numpy()
        y_val = val_df["difficulty"].to_numpy()
        # 折内实际出现的类别（保证 mord 编码无空洞）
        fold_classes = np.sort(np.unique(y_train))
        if len(fold_classes) < 2:
            raise ValueError(
                f"Fold {fold_idx} 训练集类别数 < 2（非分层可能导致稀有类全集中在验证折），"
                f"y_train unique={fold_classes.tolist()}"
            )

        print(f"\n{'=' * 70}")
        print(f"Fold {fold_idx}: 训练 {len(train_df)} / 验证 {len(val_df)}")

        X_geo_train = train_df[geo_cols].astype(float)
        selected_rad = select_radiomics_univariate(train_df[rad_cols].astype(float), y_train)
        rad_per_fold[f"fold_{fold_idx}"] = selected_rad
        print(f"  组学筛选: {len(selected_rad)} 个")

        pred_a, alpha_a, _ = fit_logistic_at_tuned(
            X_geo_train, y_train, n_inner, fold_classes
        )
        X_b_train = pd.concat([X_geo_train, train_df[selected_rad].astype(float)], axis=1)
        pred_b, alpha_b, _ = fit_logistic_at_tuned(
            X_b_train, y_train, n_inner, fold_classes
        )
        alpha_per_fold[f"fold_{fold_idx}"] = {"A": alpha_a, "B": alpha_b}
        print(f"  alpha: A={alpha_a} | B={alpha_b}")

        for key, predict_fn, feat_cols in [
            ("A_geo", pred_a, geo_cols),
            ("B_geo+stone_rad", pred_b, geo_cols + selected_rad),
        ]:
            pred_val = predict_fn(val_df[feat_cols].astype(float))
            oof_preds[key][val_idx] = pred_val
            m_val = eval_metrics(y_val, pred_val)
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "model": key,
                    "n_features": len(feat_cols),
                    "n_rad": len(selected_rad) if "stone" in key else 0,
                    "val_accuracy": m_val["accuracy"],
                    "val_mae": m_val["mae"],
                    "val_qwk": m_val["qwk"],
                    "val_macro_f1": m_val["macro_f1"],
                }
            )
            print(
                f"  [{key}] val acc {m_val['accuracy']:.4f} | "
                f"MAE {m_val['mae']:.3f} | QWK {m_val['qwk']:.4f}"
            )
            mismatch = val_df.loc[
                y_val != pred_val, ["image_id", "case_id", "stone_id", "difficulty"]
            ].copy()
            if len(mismatch):
                mismatch["pred_difficulty"] = pred_val[y_val != pred_val]
                mismatch["abs_error"] = np.abs(
                    mismatch["difficulty"] - mismatch["pred_difficulty"]
                )
                mismatch["fold"] = fold_idx
                mismatch["model"] = key
                mismatch_rows.append(mismatch)

    fold_df = pd.DataFrame(fold_rows)
    summary_rows = []
    for key in models_keys:
        sub = fold_df[fold_df["model"] == key]
        oof = eval_metrics(y_all, oof_preds[key])
        summary_rows.append(
            {
                "model": key,
                "n_splits": n_splits,
                "split_mode": split_mode,
                "mean_val_accuracy": sub["val_accuracy"].mean(),
                "std_val_accuracy": sub["val_accuracy"].std(),
                "mean_val_mae": sub["val_mae"].mean(),
                "mean_val_qwk": sub["val_qwk"].mean(),
                "oof_accuracy": oof["accuracy"],
                "oof_mae": oof["mae"],
                "oof_qwk": oof["qwk"],
                "oof_macro_f1": oof["macro_f1"],
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(OUTPUT_DIR / f"{out_prefix}_fold_metrics.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(OUTPUT_DIR / f"{out_prefix}_summary.csv", index=False, encoding="utf-8-sig")

    # 每例 OOF 预测（主模型 B）
    oof_detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    oof_detail["pred_A"] = oof_preds["A_geo"]
    oof_detail["pred_B"] = oof_preds["B_geo+stone_rad"]
    oof_detail.to_csv(OUTPUT_DIR / f"{out_prefix}_oof_predictions.csv", index=False, encoding="utf-8-sig")

    if mismatch_rows:
        mismatch_df = pd.concat(mismatch_rows, ignore_index=True)
        mismatch_df = mismatch_df.rename(columns={"difficulty": "true_difficulty"})
        mismatch_df.to_csv(
            OUTPUT_DIR / f"{out_prefix}_mismatches.csv", index=False, encoding="utf-8-sig"
        )

    with (OUTPUT_DIR / f"{out_prefix}_selected_radiomics.json").open("w", encoding="utf-8") as f:
        json.dump(rad_per_fold, f, ensure_ascii=False, indent=2)
    with (OUTPUT_DIR / f"{out_prefix}_alpha_per_fold.json").open("w", encoding="utf-8") as f:
        json.dump(alpha_per_fold, f, ensure_ascii=False, indent=2)
    with (OUTPUT_DIR / "procedure_labels.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "label_min": LABEL_MIN,
                "label_max": LABEL_MAX,
                "labels": {str(k): v for k, v in PROCEDURE_LABELS.items()},
                "n_splits": n_splits,
                "split_mode": split_mode,
                "min_class_n": min_class_n,
                "class_counts": {
                    str(int(c)): int(n)
                    for c, n in zip(*np.unique(y_all, return_counts=True))
                },
                "note": (
                    "稀有类不足以分层时使用非分层 KFold，保留原始术式标签不合并"
                    if split_mode == "kfold_unstratified"
                    else "分层 KFold"
                ),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 主模型 B 的 OOF 混淆矩阵
    from sklearn.metrics import confusion_matrix

    labels_sorted = list(range(LABEL_MIN, LABEL_MAX + 1))
    cm = confusion_matrix(y_all, oof_preds["B_geo+stone_rad"], labels=labels_sorted)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{i}_{PROCEDURE_LABELS[i]}" for i in labels_sorted],
        columns=[f"pred_{i}" for i in labels_sorted],
    )
    cm_df.to_csv(
        OUTPUT_DIR / f"{out_prefix}_confusion_matrix_B.csv", encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print(f"汇总 ({out_prefix}):")
    print(summary_df.to_string(index=False))
    print(f"入模类别: {classes.tolist()}（标签文件含 1–5；本队列单结石未覆盖的类别不会出现）")
    print(f"\n结果目录: {OUTPUT_DIR}")
    return summary_df


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    print("请通过 难度评分全流程.py 运行完整流程，或在外部调用 run_cv_geo_stone。")
