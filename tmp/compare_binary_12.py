"""
难度1 vs 2 专用模型：仅用标注为1、2的样本；3/4/5不参与训练与推理。
特征协议：几何 + 折内筛组学；分层CV；当前 asset/难度评分。
模型：有序AT / 无序LR / RF / BalancedRF / ExtraTrees / 正则XGB / HistGBDT
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from mord import LogisticAT
from scipy.stats import spearmanr
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
DIFFICULTY_FILE = PROJECT / "asset" / "难度评分"
GEO_CSV = OUT / "scored_single_stone_geometry.csv"
RAD_CSV = OUT / "scored_single_stone_radiomics.csv"
RANDOM_STATE = 42
N_SPLITS = 5  # min(class)=17，可分层5折
MIN_RAD, MAX_RAD, CORR_TH = 5, 10, 0.95
PREFIX = "compare_binary_12_foldselect_strat5"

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
MODELS = [
    "ordinal_AT",
    "binary_LR",
    "RF",
    "BalancedRF",
    "ExtraTrees",
    "XGBoost_reg",
    "HistGBDT",
]


def load_scores():
    scores = {}
    for line in DIFFICULTY_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            scores[parts[0]] = int(parts[1])
    return scores


def select_radiomics(X, y):
    X = X.loc[:, X.std() > 1e-8].copy()
    if X.shape[1] == 0:
        return []
    scores = {}
    for col in X.columns:
        rho, _ = spearmanr(X[col].to_numpy(), y)
        scores[col] = float(abs(rho)) if np.isfinite(rho) else 0.0
    ranked = sorted(scores.items(), key=lambda t: t[1], reverse=True)
    selected = []
    for col, _ in ranked:
        if len(selected) >= MAX_RAD:
            break
        if not selected or all(abs(X[col].corr(X[s])) <= CORR_TH for s in selected):
            selected.append(col)
    if len(selected) < MIN_RAD:
        for col, _ in ranked:
            if col not in selected:
                selected.append(col)
            if len(selected) >= MIN_RAD:
                break
    return selected[:MAX_RAD]


def build_dataset_12(scores):
    geo = pd.read_csv(GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    geo_cols = [c for c in GEO_FEATURE_COLS if c in geo.columns]
    rad = pd.read_csv(RAD_CSV)
    rad = rad[(rad["radiomics_status"] == "ok") & (rad["stone_count_in_image"] == 1)].copy()
    rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)
    rad_cols = [c for c in rad.columns if c not in META and c not in GEO_FEATURE_COLS]
    df = geo[["image_id", "case_id", "stone_id"] + geo_cols].merge(
        rad[["case_id", "stone_id"] + rad_cols], on=["case_id", "stone_id"], how="inner"
    )
    df["difficulty"] = df["case_id"].map(scores)
    df = df[df["difficulty"].notna()].copy()
    df["difficulty"] = df["difficulty"].astype(int)
    # 仅保留 1、2
    df = df[df["difficulty"].isin([1, 2])].copy().reset_index(drop=True)
    return df, geo_cols, rad_cols


def encode01(y):
    # 1->0, 2->1 for models that need 0/1
    return (y == 2).astype(int)


def decode12(y01):
    return np.where(np.asarray(y01) >= 1, 2, 1).astype(int)


def metrics_binary(y_true, y_pred, y_score=None):
    # y in {1,2}
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
    }
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2])
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    # 以类别2为“正类”时的敏感度=召回2；类别1召回=tn/(tn+fp)
    out["recall_1"] = float(tn / (tn + fp)) if (tn + fp) else 0.0
    out["recall_2"] = float(tp / (tp + fn)) if (tp + fn) else 0.0
    out["precision_1"] = float(tn / (tn + fn)) if (tn + fn) else 0.0
    out["precision_2"] = float(tp / (tp + fp)) if (tp + fp) else 0.0
    if y_score is not None:
        try:
            out["auc"] = float(roc_auc_score(encode01(y_true), y_score))
        except ValueError:
            out["auc"] = float("nan")
    else:
        out["auc"] = float("nan")
    return out, cm


def fit_predict_proba(name, X_tr, y_tr, X_va):
    """返回 pred in {1,2} 以及 score=P(class=2)。"""
    y01 = encode01(y_tr)

    if name == "ordinal_AT":
        classes = np.array([1, 2])
        sc = StandardScaler().fit(X_tr)
        m = LogisticAT(alpha=1.0)
        m.fit(sc.transform(X_tr), np.searchsorted(classes, y_tr))
        raw = m.predict(sc.transform(X_va))
        pred = classes[np.clip(np.rint(raw), 0, 1).astype(int)]
        # mord 无稳定 predict_proba；用决策分数近似：越靠近2分数越高
        score = np.clip(raw, 0, 1)
        return pred.astype(int), score

    if name == "binary_LR":
        sc = StandardScaler().fit(X_tr)
        m = LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced")
        m.fit(sc.transform(X_tr), y_tr)
        proba = m.predict_proba(sc.transform(X_va))
        # columns follow m.classes_
        idx2 = list(m.classes_).index(2)
        score = proba[:, idx2]
        pred = m.predict(sc.transform(X_va)).astype(int)
        return pred, score

    if name == "RF":
        m = RandomForestClassifier(
            n_estimators=500, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1
        )
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_va)
        idx2 = list(m.classes_).index(2)
        return m.predict(X_va).astype(int), proba[:, idx2]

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
        proba = m.predict_proba(X_va)
        idx2 = list(m.classes_).index(2)
        return m.predict(X_va).astype(int), proba[:, idx2]

    if name == "ExtraTrees":
        m = ExtraTreesClassifier(
            n_estimators=500, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1
        )
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_va)
        idx2 = list(m.classes_).index(2)
        return m.predict(X_va).astype(int), proba[:, idx2]

    if name == "XGBoost_reg":
        sw = compute_sample_weight(class_weight="balanced", y=y01)
        m = XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=5,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        m.fit(X_tr, y01, sample_weight=sw)
        score = m.predict_proba(X_va)[:, 1]
        pred = decode12((score >= 0.5).astype(int))
        return pred, score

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
        proba = m.predict_proba(X_va)
        idx2 = list(m.classes_).index(2)
        return m.predict(X_va).astype(int), proba[:, idx2]

    raise ValueError(name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    df, geo_cols, rad_cols = build_dataset_12(scores)
    y = df["difficulty"].to_numpy()
    print(f"1/2专用入模 n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))}")
    print("排除难度3/4/5；协议=几何+折内组学；分层5折", flush=True)

    majority = int(pd.Series(y).mode().iloc[0])
    maj_acc = float((y == majority).mean())

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_pred = {m: np.full(len(df), -1, dtype=int) for m in MODELS}
    oof_score = {m: np.full(len(df), np.nan, dtype=float) for m in MODELS}
    fold_rows = []
    selected_per_fold = {}

    for fold_idx, (tr, va) in enumerate(skf.split(df, y), start=1):
        selected = select_radiomics(df.iloc[tr][rad_cols].astype(float), y[tr])
        selected_per_fold[f"fold_{fold_idx}"] = selected
        feat = geo_cols + selected
        X_tr = df.iloc[tr][feat].astype(float)
        X_va = df.iloc[va][feat].astype(float)
        y_tr, y_va = y[tr], y[va]
        print(f"\nFold {fold_idx}: tr={len(tr)} va={len(va)} rad={len(selected)}", flush=True)
        for name in MODELS:
            pred, score = fit_predict_proba(name, X_tr, y_tr, X_va)
            oof_pred[name][va] = pred
            oof_score[name][va] = score
            m, _ = metrics_binary(y_va, pred, score)
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "model": name,
                    "n_features": len(feat),
                    "val_accuracy": m["accuracy"],
                    "val_balanced_acc": m["balanced_accuracy"],
                    "val_auc": m["auc"],
                    "val_macro_f1": m["macro_f1"],
                    "val_recall_1": m["recall_1"],
                    "val_recall_2": m["recall_2"],
                }
            )
            print(
                f"  [{name}] acc={m['accuracy']:.3f} bacc={m['balanced_accuracy']:.3f} "
                f"auc={m['auc']:.3f}",
                flush=True,
            )

    summary_rows = []
    detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    for name in MODELS:
        m, cm = metrics_binary(y, oof_pred[name], oof_score[name])
        sub = pd.DataFrame(fold_rows)
        sub = sub[sub["model"] == name]
        summary_rows.append(
            {
                "model": name,
                "n_samples": len(df),
                "n_class1": int((y == 1).sum()),
                "n_class2": int((y == 2).sum()),
                "split_mode": f"stratified_{N_SPLITS}",
                "feature_set": "geo_plus_rad_foldselect",
                "task": "binary_1_vs_2",
                "oof_accuracy": m["accuracy"],
                "oof_balanced_accuracy": m["balanced_accuracy"],
                "oof_auc": m["auc"],
                "oof_macro_f1": m["macro_f1"],
                "oof_kappa": m["kappa"],
                "oof_qwk": m["qwk"],
                "recall_1": m["recall_1"],
                "recall_2": m["recall_2"],
                "precision_1": m["precision_1"],
                "precision_2": m["precision_2"],
                "mean_fold_acc": float(sub["val_accuracy"].mean()),
                "std_fold_acc": float(sub["val_accuracy"].std()),
                "mean_fold_auc": float(sub["val_auc"].mean()),
                "majority_baseline_acc": maj_acc,
                "majority_class": majority,
            }
        )
        detail[f"pred_{name}"] = oof_pred[name]
        detail[f"score2_{name}"] = oof_score[name]
        cm_df = pd.DataFrame(
            cm,
            index=["true_1_直接口内切开", "true_2_内镜辅助口内切口"],
            columns=["pred_1", "pred_2"],
        )
        cm_df.to_csv(OUT / f"{PREFIX}_{name}_confusion.csv", encoding="utf-8-sig")

    summary = pd.DataFrame(summary_rows).sort_values(
        ["oof_auc", "oof_balanced_accuracy", "oof_accuracy"], ascending=False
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
                "task": "binary classification difficulty 1 vs 2 only",
                "excluded_labels": [3, 4, 5],
                "n_splits": N_SPLITS,
                "positive_class_for_auc": 2,
                "models": MODELS,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 与五分类中1/2子混淆的粗对比提示
    print("\n===== OOF 汇总（1 vs 2 专用，按 AUC 排序）=====")
    print(
        summary[
            [
                "model",
                "oof_auc",
                "oof_accuracy",
                "oof_balanced_accuracy",
                "oof_macro_f1",
                "recall_1",
                "recall_2",
                "majority_baseline_acc",
            ]
        ].to_string(index=False)
    )
    print(f"\n写入: {OUT / (PREFIX + '_summary.csv')}")


if __name__ == "__main__":
    main()
