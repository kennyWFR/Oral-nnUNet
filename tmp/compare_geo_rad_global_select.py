"""
几何 + 组学：先在全部入模数据上筛选组学，再分折训练并排比较模型。
难度标签一律读当前 asset/难度评分。

模型: 有序 LogisticAT / 无序多项 LR / RF / GBDT(LightGBM)
标签空间按 1-5 五分类报告（本队列可无类别 3）。

用法:
  C:\\Users\\Junbo\\miniconda3\\envs\\nnunet\\python.exe tmp/compare_geo_rad_global_select.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mord import LogisticAT
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
DIFFICULTY_FILE = PROJECT / "asset" / "难度评分"
GEO_CSV = OUT / "scored_single_stone_geometry.csv"
RAD_CSV = OUT / "scored_single_stone_radiomics.csv"
RANDOM_STATE = 42
N_SPLITS = 4  # 最少类=4，可分层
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


def fit_predict(name: str, X_tr, y_tr, X_va, classes: np.ndarray) -> np.ndarray:
    if name == "ordinal_AT":
        sc = StandardScaler().fit(X_tr)
        m = LogisticAT(alpha=1.0)
        m.fit(sc.transform(X_tr), encode(y_tr, classes))
        return decode(m.predict(sc.transform(X_va)), classes)
    if name == "multinomial_LR":
        sc = StandardScaler().fit(X_tr)
        m = LogisticRegression(max_iter=5000, C=1.0)
        m.fit(sc.transform(X_tr), y_tr)
        return m.predict(sc.transform(X_va)).astype(int)
    if name == "RF":
        m = RandomForestClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_va).astype(int)
    if name == "GBDT_LGBM":
        m = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            verbose=-1,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_va).astype(int)
    raise ValueError(name)


def build_dataset(scores: dict[str, int]) -> tuple[pd.DataFrame, list[str], list[str]]:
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    df, geo_cols, rad_cols = build_dataset(scores)
    y = df["difficulty"].to_numpy()
    print(f"入模 n={len(df)} | 几何 {len(geo_cols)} | 组学候选 {len(rad_cols)}")
    print(df["difficulty"].value_counts().sort_index())
    print(
        "说明: 组学在全部入模样本上筛选后再 CV（存在信息泄漏，结果偏乐观）",
        flush=True,
    )

    selected_rad = select_radiomics(df[rad_cols].astype(float), y)
    feat_cols = geo_cols + selected_rad
    print(f"全数据筛选组学 {len(selected_rad)} 个: {selected_rad}")

    with (OUT / "global_selected_radiomics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "selection_scope": "all_modeling_samples_before_cv",
                "n_samples": len(df),
                "min_k": MIN_RAD,
                "max_k": MAX_RAD,
                "corr_threshold": CORR_TH,
                "selected_radiomics": selected_rad,
                "geo_features": geo_cols,
                "n_total_features": len(feat_cols),
                "leakage_note": "Radiomics selected on full labeled set before CV; optimistic bias possible.",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 保存建模用特征表（含最新难度）
    model_df = df[["image_id", "case_id", "stone_id", "difficulty"] + feat_cols].copy()
    model_df.to_csv(
        OUT / "modeling_dataset_geo_rad_global_select.csv",
        index=False,
        encoding="utf-8-sig",
    )

    min_n = int(np.min(np.unique(y, return_counts=True)[1]))
    if min_n < N_SPLITS:
        raise SystemExit(f"最少类 {min_n} < {N_SPLITS}，无法分层")
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    models = ["ordinal_AT", "multinomial_LR", "RF", "GBDT_LGBM"]
    oof = {m: np.full(len(df), -1, dtype=int) for m in models}
    fold_rows = []

    X_all = df[feat_cols].astype(float)
    for fold_idx, (tr, va) in enumerate(skf.split(df, y), start=1):
        X_tr, X_va = X_all.iloc[tr], X_all.iloc[va]
        y_tr, y_va = y[tr], y[va]
        fold_classes = np.sort(np.unique(y_tr))
        print(f"\nFold {fold_idx}: train {len(tr)} / val {len(va)}")
        for name in models:
            pred = fit_predict(name, X_tr, y_tr, X_va, fold_classes)
            oof[name][va] = pred
            m = metrics(y_va, pred)
            fold_rows.append(
                {
                    "feature_set": "geo_plus_rad_global_select",
                    "split_mode": f"stratified_{N_SPLITS}",
                    "fold": fold_idx,
                    "model": name,
                    "n_features": len(feat_cols),
                    "val_accuracy": m["accuracy"],
                    "val_qwk": m["qwk"],
                    "val_mae": m["mae"],
                    "val_macro_f1": m["macro_f1"],
                }
            )
            print(
                f"  [{name}] acc={m['accuracy']:.3f} qwk={m['qwk']:.3f}",
                flush=True,
            )

    summary_rows = []
    detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    for name in models:
        m = metrics(y, oof[name])
        sub = pd.DataFrame(fold_rows)
        sub = sub[sub["model"] == name]
        summary_rows.append(
            {
                "feature_set": "geo_plus_rad_global_select",
                "split_mode": f"stratified_{N_SPLITS}",
                "model": name,
                "n_samples": len(df),
                "n_features": len(feat_cols),
                "n_geo": len(geo_cols),
                "n_rad_selected": len(selected_rad),
                "rad_selection": "global_before_cv",
                "present_classes": ",".join(map(str, np.unique(y).tolist())),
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
        detail[f"pred_{name}"] = oof[name]
        cm = confusion_matrix(y, oof[name], labels=LABELS_5)
        cm_df = pd.DataFrame(
            cm,
            index=[f"true_{i}_{PROCEDURE[i]}" for i in LABELS_5],
            columns=[f"pred_{i}" for i in LABELS_5],
        )
        cm_df.to_csv(
            OUT / f"compare_geo_rad_global_strat4_{name}_confusion_5class.csv",
            encoding="utf-8-sig",
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUT / "compare_geo_rad_global_strat4_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(fold_rows).to_csv(
        OUT / "compare_geo_rad_global_strat4_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    detail.to_csv(
        OUT / "compare_geo_rad_global_strat4_oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    meta = {
        "difficulty_file": str(DIFFICULTY_FILE),
        "n_scores_in_file": len(scores),
        "n_modeling": len(df),
        "class_counts": {str(int(c)): int(n) for c, n in zip(*np.unique(y, return_counts=True))},
        "cv": f"StratifiedKFold n={N_SPLITS} seed={RANDOM_STATE}",
        "feature_protocol": "geometry(24) + radiomics selected on FULL modeling set then CV",
        "models": models,
    }
    with (OUT / "compare_geo_rad_global_strat4_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n===== OOF 汇总（几何+全数据筛选组学，分层4折）=====")
    print(
        summary[
            [
                "model",
                "oof_accuracy",
                "oof_qwk",
                "oof_mae",
                "majority_baseline_acc",
                "n_features",
            ]
        ].to_string(index=False)
    )
    print(f"\n结果目录: {OUT}")


if __name__ == "__main__":
    main()
