"""
树模型同向对照：RF / ExtraTrees / 强正则LGBM / XGBoost / HistGBDT / BalancedRF
协议与主实验一致：几何 + 折内筛组学，分层4折，当前 asset/难度评分。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
DIFFICULTY_FILE = PROJECT / "asset" / "难度评分"
GEO_CSV = OUT / "scored_single_stone_geometry.csv"
RAD_CSV = OUT / "scored_single_stone_radiomics.csv"
RANDOM_STATE = 42
N_SPLITS = 4
MIN_RAD, MAX_RAD, CORR_TH = 5, 10, 0.95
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
PREFIX = "compare_tree_family_foldselect_strat4"
MODELS = [
    "RF",
    "ExtraTrees",
    "LGBM_reg",
    "XGBoost_reg",
    "HistGBDT",
    "BalancedRF",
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


def select_radiomics(X: pd.DataFrame, y: np.ndarray) -> list[str]:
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
        if len(selected) >= MAX_RAD:
            break
        if not selected:
            selected.append(col)
            continue
        if all(abs(X[col].corr(X[s])) <= CORR_TH for s in selected):
            selected.append(col)
    if len(selected) < MIN_RAD:
        for col, _ in ranked:
            if col not in selected:
                selected.append(col)
            if len(selected) >= MIN_RAD:
                break
    return selected[:MAX_RAD]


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


def fit_predict(name: str, X_tr, y_tr, X_va, class_to_idx, idx_to_class):
    y_tr_enc = np.array([class_to_idx[int(v)] for v in y_tr])

    if name == "RF":
        m = RandomForestClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_va).astype(int)

    if name == "ExtraTrees":
        m = ExtraTreesClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_va).astype(int)

    if name == "LGBM_reg":
        m = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=7,
            max_depth=3,
            min_child_samples=8,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            verbose=-1,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_va).astype(int)

    if name == "XGBoost_reg":
        # xgboost 需要从 0 开始的连续标签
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
        pred_enc = m.predict(X_va)
        return np.array([idx_to_class[int(i)] for i in pred_enc], dtype=int)

    if name == "HistGBDT":
        # 无原生 class_weight，用 sample_weight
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
        return m.predict(X_va).astype(int)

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
        return m.predict(X_va).astype(int)

    raise ValueError(name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    df, geo_cols, rad_cols = build_dataset(scores)
    y = df["difficulty"].to_numpy()
    present = np.sort(np.unique(y))
    class_to_idx = {int(c): i for i, c in enumerate(present)}
    idx_to_class = {i: int(c) for c, i in class_to_idx.items()}

    print(f"入模 n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))}")
    print("协议: geo + 折内筛组学 | Stratified 4-fold | 树模型同向对照", flush=True)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = {m: np.full(len(df), -1, dtype=int) for m in MODELS}
    fold_rows = []
    selected_per_fold = {}

    for fold_idx, (tr, va) in enumerate(skf.split(df, y), start=1):
        y_tr, y_va = y[tr], y[va]
        selected = select_radiomics(df.iloc[tr][rad_cols].astype(float), y_tr)
        selected_per_fold[f"fold_{fold_idx}"] = selected
        feat = geo_cols + selected
        X_tr = df.iloc[tr][feat].astype(float)
        X_va = df.iloc[va][feat].astype(float)
        print(f"\nFold {fold_idx}: n_tr={len(tr)} n_va={len(va)} n_rad={len(selected)}", flush=True)
        for name in MODELS:
            pred = fit_predict(name, X_tr, y_tr, X_va, class_to_idx, idx_to_class)
            oof[name][va] = pred
            m = metrics(y_va, pred)
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "model": name,
                    "n_features": len(feat),
                    "val_accuracy": m["accuracy"],
                    "val_qwk": m["qwk"],
                    "val_mae": m["mae"],
                    "val_macro_f1": m["macro_f1"],
                }
            )
            print(f"  [{name}] acc={m['accuracy']:.3f} qwk={m['qwk']:.3f}", flush=True)

    summary_rows = []
    detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    for name in MODELS:
        m = metrics(y, oof[name])
        sub = pd.DataFrame(fold_rows)
        sub = sub[sub["model"] == name]
        cm = confusion_matrix(y, oof[name], labels=LABELS_5)
        recalls = {}
        for i, lab in enumerate(LABELS_5):
            row = cm[i]
            recalls[str(lab)] = float(row[i] / row.sum()) if row.sum() else None
        summary_rows.append(
            {
                "model": name,
                "n_samples": len(df),
                "split_mode": f"stratified_{N_SPLITS}",
                "feature_set": "geo_plus_rad_foldselect",
                "oof_accuracy": m["accuracy"],
                "oof_qwk": m["qwk"],
                "oof_mae": m["mae"],
                "oof_macro_f1": m["macro_f1"],
                "mean_fold_acc": float(sub["val_accuracy"].mean()),
                "std_fold_acc": float(sub["val_accuracy"].std()),
                "mean_fold_qwk": float(sub["val_qwk"].mean()),
                "majority_baseline_acc": float((y == 1).mean()),
                "recall_1": recalls["1"],
                "recall_2": recalls["2"],
                "recall_4": recalls["4"],
                "recall_5": recalls["5"],
            }
        )
        detail[f"pred_{name}"] = oof[name]
        cm_df = pd.DataFrame(
            cm,
            index=[f"true_{i}_{PROCEDURE[i]}" for i in LABELS_5],
            columns=[f"pred_{i}" for i in LABELS_5],
        )
        cm_df.to_csv(OUT / f"{PREFIX}_{name}_confusion_5class.csv", encoding="utf-8-sig")

    summary = pd.DataFrame(summary_rows).sort_values(
        ["oof_accuracy", "oof_qwk"], ascending=False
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
                "protocol": "geometry + fold-wise radiomics selection; StratifiedKFold(4)",
                "models": MODELS,
                "notes": {
                    "LGBM_reg/XGBoost_reg": "shallow trees + L1/L2 + subsample",
                    "BalancedRF": "imblearn BalancedRandomForestClassifier",
                    "HistGBDT": "balanced sample_weight",
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n===== OOF 汇总（按 Acc 排序）=====")
    print(
        summary[
            [
                "model",
                "oof_accuracy",
                "oof_qwk",
                "oof_macro_f1",
                "recall_1",
                "recall_2",
                "recall_4",
                "recall_5",
                "majority_baseline_acc",
            ]
        ].to_string(index=False)
    )
    print(f"\n写入: {OUT / (PREFIX + '_summary.csv')}")


if __name__ == "__main__":
    main()
