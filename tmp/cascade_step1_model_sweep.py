"""
级联 Step1 多模型对照：T={1,2} / 4 / 5（无单结石3则不含3）
Step2 固定：折内 LR(1vs2)
特征：几何+折内组学 与 仅几何
两步均折内训练，统一 OOF
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from lightgbm import LGBMClassifier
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
N_SPLITS = 4
MIN_RAD, MAX_RAD, CORR_TH = 5, 10, 0.95
PREFIX = "cascade_step1_model_sweep"

STAGE1_MODELS = [
    "BalancedRF",
    "RF",
    "ExtraTrees",
    "multinomial_LR",
    "ordinal_AT",
    "XGBoost_reg",
    "LGBM_reg",
    "HistGBDT",
]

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
PROCEDURE = {1: "直接口内切开", 2: "内镜辅助口内切口", 3: "内镜+网篮", 4: "碎石", 5: "口外切口/未取出"}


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


def build_dataset(scores):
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
    df = df[df["difficulty"].isin([1, 2, 3, 4, 5])].reset_index(drop=True)
    return df, geo_cols, rad_cols


def to_stage1(y):
    return np.array(["T" if int(v) in (1, 2) else str(int(v)) for v in y], dtype=object)


def encode_stage1(labels):
    classes = sorted(set(labels.tolist()), key=lambda x: (x != "T", x))
    if "T" in classes:
        classes = ["T"] + [c for c in classes if c != "T"]
    mapping = {c: i for i, c in enumerate(classes)}
    return np.array([mapping[x] for x in labels], dtype=int), classes


def fit_stage1(name, X_tr, y_code, n_class):
    if name == "BalancedRF":
        m = BalancedRandomForestClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            n_jobs=-1,
        )
        m.fit(X_tr, y_code)
        return m, "sklearn"
    if name == "RF":
        m = RandomForestClassifier(
            n_estimators=500, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1
        )
        m.fit(X_tr, y_code)
        return m, "sklearn"
    if name == "ExtraTrees":
        m = ExtraTreesClassifier(
            n_estimators=500, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1
        )
        m.fit(X_tr, y_code)
        return m, "sklearn"
    if name == "multinomial_LR":
        sc = StandardScaler().fit(X_tr)
        m = LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced")
        m.fit(sc.transform(X_tr), y_code)
        return (sc, m), "scaled_sklearn"
    if name == "ordinal_AT":
        # y_code must be contiguous 0..K-1 already
        sc = StandardScaler().fit(X_tr)
        m = LogisticAT(alpha=1.0)
        m.fit(sc.transform(X_tr), y_code)
        return (sc, m), "ordinal"
    if name == "XGBoost_reg":
        sw = compute_sample_weight(class_weight="balanced", y=y_code)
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
            num_class=n_class,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        m.fit(X_tr, y_code, sample_weight=sw)
        return m, "sklearn"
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
        m.fit(X_tr, y_code)
        return m, "sklearn"
    if name == "HistGBDT":
        sw = compute_sample_weight(class_weight="balanced", y=y_code)
        m = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=8,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
        m.fit(X_tr, y_code, sample_weight=sw)
        return m, "sklearn"
    raise ValueError(name)


def predict_stage1(bundle, kind, X):
    if kind == "sklearn":
        return bundle.predict(X)
    if kind == "scaled_sklearn":
        sc, m = bundle
        return m.predict(sc.transform(X))
    if kind == "ordinal":
        sc, m = bundle
        raw = m.predict(sc.transform(X))
        # classes 0..K-1
        kmax = int(np.max(m.classes_)) if hasattr(m, "classes_") else None
        return np.clip(np.rint(raw), 0, None).astype(int)
    raise ValueError(kind)


def run_one(df, geo_cols, rad_cols, feature_mode, stage1_name):
    y_raw = df["difficulty"].to_numpy()
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_s1 = np.array([""] * len(df), dtype=object)
    oof_final = np.full(len(df), -1, dtype=int)

    for fold_idx, (tr, va) in enumerate(skf.split(df, y_raw), start=1):
        y_tr, y_va = y_raw[tr], y_raw[va]
        s1_tr = to_stage1(y_tr)
        y_s1_tr, s1_classes = encode_stage1(s1_tr)
        n_class = len(s1_classes)

        if feature_mode == "geo_rad_foldselect":
            selected = select_radiomics(df.iloc[tr][rad_cols].astype(float), y_s1_tr)
            feat = geo_cols + selected
        else:
            feat = list(geo_cols)

        X_tr = df.iloc[tr][feat].astype(float)
        X_va = df.iloc[va][feat].astype(float)

        bundle, kind = fit_stage1(stage1_name, X_tr, y_s1_tr, n_class)
        pred_code = predict_stage1(bundle, kind, X_va)
        pred_code = np.clip(pred_code, 0, n_class - 1).astype(int)
        pred_s1 = np.array([s1_classes[i] for i in pred_code], dtype=object)
        oof_s1[va] = pred_s1

        # stage2 LR on true 1/2
        mask_12 = np.isin(y_tr, [1, 2])
        sc = StandardScaler().fit(X_tr.iloc[mask_12])
        lr = LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced")
        lr.fit(sc.transform(X_tr.iloc[mask_12]), y_tr[mask_12])

        final = np.full(len(va), -1, dtype=int)
        for j in range(len(va)):
            if pred_s1[j] == "T":
                final[j] = int(lr.predict(sc.transform(X_va.iloc[[j]]))[0])
            else:
                final[j] = int(pred_s1[j])
        oof_final[va] = final

    s1_true = to_stage1(y_raw)
    present = sorted(set(s1_true.tolist()), key=lambda x: (x != "T", x))
    if "T" in present:
        present = ["T"] + [c for c in present if c != "T"]
    cm_s1 = confusion_matrix(s1_true, oof_s1, labels=present)

    true_T = np.isin(y_raw, [1, 2])
    pred_T = oof_s1 == "T"
    t_rec = float((pred_T & true_T).sum() / true_T.sum())
    t_prec = float((pred_T & true_T).sum() / pred_T.sum()) if pred_T.sum() else np.nan

    mask_ok = true_T & pred_T
    s2_acc = (
        float(accuracy_score(y_raw[mask_ok], oof_final[mask_ok])) if mask_ok.sum() else np.nan
    )

    m = {
        "accuracy": float(accuracy_score(y_raw, oof_final)),
        "balanced_accuracy": float(balanced_accuracy_score(y_raw, oof_final)),
        "macro_f1": float(f1_score(y_raw, oof_final, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_raw, oof_final, weights="quadratic")),
    }

    # per-class recall final
    cm_f = confusion_matrix(y_raw, oof_final, labels=[1, 2, 3, 4, 5])
    recalls = {}
    for i, lab in enumerate([1, 2, 3, 4, 5]):
        row = cm_f[i]
        recalls[str(lab)] = float(row[i] / row.sum()) if row.sum() else None

    row = {
        "feature_mode": feature_mode,
        "stage1_model": stage1_name,
        "stage2_model": "binary_LR",
        "n_samples": len(df),
        "stage1_oof_acc": float(accuracy_score(s1_true, oof_s1)),
        "stage1_T_recall": t_rec,
        "stage1_T_precision": t_prec,
        "stage2_acc_true12_predT": s2_acc,
        "cascade_oof_acc": m["accuracy"],
        "cascade_oof_bacc": m["balanced_accuracy"],
        "cascade_oof_macro_f1": m["macro_f1"],
        "cascade_oof_qwk": m["qwk"],
        "recall_1": recalls["1"],
        "recall_2": recalls["2"],
        "recall_4": recalls["4"],
        "recall_5": recalls["5"],
        "majority_baseline_acc": float((y_raw == 1).mean()),
    }

    tag = f"{feature_mode}__{stage1_name}"
    detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    detail["stage1_true"] = s1_true
    detail["stage1_pred"] = oof_s1
    detail["final_pred"] = oof_final
    detail.to_csv(OUT / f"{PREFIX}_{tag}_oof.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        cm_s1, index=[f"true_{x}" for x in present], columns=[f"pred_{x}" for x in present]
    ).to_csv(OUT / f"{PREFIX}_{tag}_stage1_confusion.csv", encoding="utf-8-sig")
    pd.DataFrame(
        cm_f,
        index=[f"true_{i}_{PROCEDURE[i]}" for i in [1, 2, 3, 4, 5]],
        columns=[f"pred_{i}" for i in [1, 2, 3, 4, 5]],
    ).to_csv(OUT / f"{PREFIX}_{tag}_final_confusion.csv", encoding="utf-8-sig")
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    df, geo_cols, rad_cols = build_dataset(scores)
    print(f"n={len(df)} dist={df['difficulty'].value_counts().sort_index().to_dict()}")
    print("Step2 fixed=LR; Step1 sweep; unified OOF", flush=True)

    rows = []
    for feature_mode in ["geo_only", "geo_rad_foldselect"]:
        for stage1_name in STAGE1_MODELS:
            print(f"\n>>> {feature_mode} | stage1={stage1_name}", flush=True)
            row = run_one(df, geo_cols, rad_cols, feature_mode, stage1_name)
            rows.append(row)
            print(
                f"  s1={row['stage1_oof_acc']:.3f} Trec={row['stage1_T_recall']:.3f} "
                f"cascade_acc={row['cascade_oof_acc']:.3f} qwk={row['cascade_oof_qwk']:.3f}",
                flush=True,
            )

    summary = pd.DataFrame(rows)
    # flat BRF ref
    flat_path = OUT / "compare_tree_family_foldselect_strat4_oof_predictions.csv"
    if flat_path.exists():
        flat = pd.read_csv(flat_path)
        flat["case_id"] = flat["case_id"].astype(str)
        base = df[["case_id", "difficulty"]].merge(
            flat[["case_id", "pred_BalancedRF"]], on="case_id", how="inner"
        )
        flat_acc = float(accuracy_score(base["difficulty"], base["pred_BalancedRF"]))
        flat_qwk = float(
            cohen_kappa_score(base["difficulty"], base["pred_BalancedRF"], weights="quadratic")
        )
        summary["flat_BRF_acc_ref"] = flat_acc
        summary["flat_BRF_qwk_ref"] = flat_qwk
        summary["cascade_minus_flat_acc"] = summary["cascade_oof_acc"] - flat_acc
        summary["cascade_minus_flat_qwk"] = summary["cascade_oof_qwk"] - flat_qwk

    summary = summary.sort_values(
        ["feature_mode", "cascade_oof_acc", "cascade_oof_qwk"], ascending=[True, False, False]
    )
    summary.to_csv(OUT / f"{PREFIX}_summary.csv", index=False, encoding="utf-8-sig")
    with (OUT / f"{PREFIX}_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "stage1_models": STAGE1_MODELS,
                "stage2": "LR 1vs2",
                "cv": f"StratifiedKFold({N_SPLITS})",
                "feature_modes": ["geo_only", "geo_rad_foldselect"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n===== 按特征模式分组，级联 Acc 排序 =====")
    for mode in ["geo_only", "geo_rad_foldselect"]:
        sub = summary[summary["feature_mode"] == mode]
        print(f"\n## {mode}")
        print(
            sub[
                [
                    "stage1_model",
                    "stage1_oof_acc",
                    "stage1_T_recall",
                    "stage1_T_precision",
                    "cascade_oof_acc",
                    "cascade_oof_qwk",
                    "recall_4",
                    "recall_5",
                ]
            ].to_string(index=False)
        )
    print(f"\n写入 {OUT / (PREFIX + '_summary.csv')}")


if __name__ == "__main__":
    main()
