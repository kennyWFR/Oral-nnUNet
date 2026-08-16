"""
正式级联实验（统一 OOF，两步均折内训练）

Stage1: BalancedRF  — 标签 T={1,2} / 4 / 5（若样本中出现 3 则纳入 stage1）
Stage2: LogisticRegression — 仅对「真标签∈{1,2}」的训练子集拟合 1vs2；
        推理时对 stage1 预测为 T 的验证样本输出 1 或 2。

特征两套对照：
  A) 几何 + 折内筛组学
  B) 仅几何

划分：StratifiedKFold，按原始难度 1/2/4/5 分层（保证各折稀有类分布）。

用法:
  C:\\Users\\Junbo\\miniconda3\\envs\\nnunet\\python.exe tmp/cascade_T_then_12.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from scipy.stats import spearmanr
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

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
DIFFICULTY_FILE = PROJECT / "asset" / "难度评分"
GEO_CSV = OUT / "scored_single_stone_geometry.csv"
RAD_CSV = OUT / "scored_single_stone_radiomics.csv"
RANDOM_STATE = 42
N_SPLITS = 4
MIN_RAD, MAX_RAD, CORR_TH = 5, 10, 0.95
PREFIX = "cascade_BRF_LR"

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
PROCEDURE = {
    1: "直接口内切开",
    2: "内镜辅助口内切口",
    3: "内镜+网篮",
    4: "碎石",
    5: "口外切口/未取出",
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
    scores: dict[str, float] = {}
    for col in X.columns:
        rho, _ = spearmanr(X[col].to_numpy(), y)
        scores[col] = float(abs(rho)) if np.isfinite(rho) else 0.0
    ranked = sorted(scores.items(), key=lambda t: t[1], reverse=True)
    selected: list[str] = []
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
    # 入模：有难度且单结石特征齐；3 若存在则保留
    df = df[df["difficulty"].isin([1, 2, 3, 4, 5])].reset_index(drop=True)
    return df, geo_cols, rad_cols


def to_stage1_label(y: np.ndarray) -> np.ndarray:
    """1,2 -> T(=0); 3->3; 4->4; 5->5  （用字符串避免与数字混淆，训练时再编码）"""
    out = []
    for v in y:
        v = int(v)
        if v in (1, 2):
            out.append("T")
        else:
            out.append(str(v))
    return np.array(out, dtype=object)


def encode_stage1(labels: np.ndarray) -> tuple[np.ndarray, list[str]]:
    classes = sorted(set(labels.tolist()), key=lambda x: (x != "T", x))
    # ensure T first if present
    if "T" in classes:
        classes = ["T"] + [c for c in classes if c != "T"]
    mapping = {c: i for i, c in enumerate(classes)}
    return np.array([mapping[x] for x in labels], dtype=int), classes


def metrics_multiclass(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
    }


def run_cascade(
    df: pd.DataFrame,
    geo_cols: list[str],
    rad_cols: list[str] | None,
    feature_mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    feature_mode: 'geo_rad_foldselect' | 'geo_only'
    """
    y_raw = df["difficulty"].to_numpy()
    stage1_raw = to_stage1_label(y_raw)
    present_stage1 = sorted(set(stage1_raw.tolist()), key=lambda x: (x != "T", x))
    if "T" in present_stage1:
        present_stage1 = ["T"] + [c for c in present_stage1 if c != "T"]

    # 分层按原始难度，保证 4/5 分布
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_stage1 = np.array([""] * len(df), dtype=object)
    oof_final = np.full(len(df), -1, dtype=int)
    oof_stage2_score = np.full(len(df), np.nan, dtype=float)
    fold_rows = []
    rad_per_fold = {}

    for fold_idx, (tr, va) in enumerate(skf.split(df, y_raw), start=1):
        y_tr, y_va = y_raw[tr], y_raw[va]
        s1_tr = to_stage1_label(y_tr)
        s1_va = to_stage1_label(y_va)
        y_s1_tr, s1_classes = encode_stage1(s1_tr)

        if feature_mode == "geo_rad_foldselect":
            assert rad_cols is not None
            # 用 stage1 编码标签做组学筛选
            selected = select_radiomics(df.iloc[tr][rad_cols].astype(float), y_s1_tr)
            rad_per_fold[f"fold_{fold_idx}"] = selected
            feat_cols = geo_cols + selected
        else:
            selected = []
            rad_per_fold[f"fold_{fold_idx}"] = []
            feat_cols = list(geo_cols)

        X_tr = df.iloc[tr][feat_cols].astype(float)
        X_va = df.iloc[va][feat_cols].astype(float)

        # ---- Stage1 BRF ----
        brf = BalancedRandomForestClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            n_jobs=-1,
        )
        brf.fit(X_tr, y_s1_tr)
        pred_s1_code = brf.predict(X_va)
        pred_s1 = np.array([s1_classes[i] for i in pred_s1_code], dtype=object)
        oof_stage1[va] = pred_s1

        # ---- Stage2 LR：仅真 1/2 训练 ----
        mask_12_tr = np.isin(y_tr, [1, 2])
        if mask_12_tr.sum() < 4 or len(np.unique(y_tr[mask_12_tr])) < 2:
            # 极端折：无法训二分类，对预测为 T 者默认多数类
            maj = int(pd.Series(y_tr[mask_12_tr]).mode().iloc[0]) if mask_12_tr.any() else 1
            lr = None
            sc = None
        else:
            sc = StandardScaler().fit(X_tr.iloc[mask_12_tr])
            lr = LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced")
            lr.fit(sc.transform(X_tr.iloc[mask_12_tr]), y_tr[mask_12_tr])

        # 推理合成 final
        final_va = np.full(len(va), -1, dtype=int)
        score2_va = np.full(len(va), np.nan, dtype=float)
        for j in range(len(va)):
            tag = pred_s1[j]
            if tag == "T":
                if lr is None:
                    final_va[j] = maj
                    score2_va[j] = np.nan
                else:
                    xrow = sc.transform(X_va.iloc[[j]])
                    proba = lr.predict_proba(xrow)[0]
                    idx2 = list(lr.classes_).index(2) if 2 in lr.classes_ else None
                    score2_va[j] = float(proba[idx2]) if idx2 is not None else np.nan
                    final_va[j] = int(lr.predict(xrow)[0])
            else:
                final_va[j] = int(tag)
        oof_final[va] = final_va
        oof_stage2_score[va] = score2_va

        # 折内指标
        # stage1
        s1_true_enc, _ = encode_stage1(s1_va)
        # encode pred with same class list as train (unseen tag unlikely)
        pred_enc = []
        for t in pred_s1:
            pred_enc.append(s1_classes.index(t) if t in s1_classes else -1)
        pred_enc = np.array(pred_enc)
        valid = pred_enc >= 0
        s1_acc = accuracy_score(s1_true_enc[valid], pred_enc[valid]) if valid.any() else float("nan")

        m_final = metrics_multiclass(y_va, final_va, labels=[1, 2, 3, 4, 5])
        # 子集：真 1/2 且 stage1 判为 T 时的二分类表现
        mask_eval_12 = (np.isin(y_va, [1, 2])) & (pred_s1 == "T")
        if mask_eval_12.sum() > 0 and len(np.unique(y_va[mask_eval_12])) > 1:
            stage2_acc = accuracy_score(y_va[mask_eval_12], final_va[mask_eval_12])
        elif mask_eval_12.sum() > 0:
            stage2_acc = accuracy_score(y_va[mask_eval_12], final_va[mask_eval_12])
        else:
            stage2_acc = float("nan")

        fold_rows.append(
            {
                "feature_mode": feature_mode,
                "fold": fold_idx,
                "n_train": len(tr),
                "n_val": len(va),
                "n_features": len(feat_cols),
                "n_rad": len(selected),
                "stage1_classes": ",".join(s1_classes),
                "stage1_val_acc": float(s1_acc),
                "stage2_cond_acc_on_true12_predT": float(stage2_acc) if stage2_acc == stage2_acc else np.nan,
                "final_val_acc": m_final["accuracy"],
                "final_val_qwk": m_final["qwk"],
                "final_val_macro_f1": m_final["macro_f1"],
            }
        )
        print(
            f"[{feature_mode}] Fold {fold_idx}: "
            f"s1_acc={s1_acc:.3f} final_acc={m_final['accuracy']:.3f} "
            f"qwk={m_final['qwk']:.3f} n_feat={len(feat_cols)}",
            flush=True,
        )

    # ---- OOF 汇总 ----
    detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    detail["stage1_true"] = stage1_raw
    detail["stage1_pred"] = oof_stage1
    detail["final_pred"] = oof_final
    detail["stage2_score_P2"] = oof_stage2_score

    # stage1 OOF
    s1_true = stage1_raw
    s1_pred = oof_stage1
    stage1_labels = present_stage1
    cm_s1 = confusion_matrix(s1_true, s1_pred, labels=stage1_labels)
    cm_s1_df = pd.DataFrame(
        cm_s1,
        index=[f"true_{x}" for x in stage1_labels],
        columns=[f"pred_{x}" for x in stage1_labels],
    )

    true_T = np.isin(y_raw, [1, 2])
    pred_T = oof_stage1 == "T"
    t_recall = float((pred_T & true_T).sum() / true_T.sum()) if true_T.sum() else np.nan
    t_precision = float((pred_T & true_T).sum() / pred_T.sum()) if pred_T.sum() else np.nan

    # final OOF on {1,2,4,5} (+3 if any)
    label_space = sorted(set(y_raw.tolist()))
    m_final = metrics_multiclass(y_raw, oof_final, label_space)
    cm_final = confusion_matrix(y_raw, oof_final, labels=[1, 2, 3, 4, 5])
    cm_final_df = pd.DataFrame(
        cm_final,
        index=[f"true_{i}_{PROCEDURE[i]}" for i in [1, 2, 3, 4, 5]],
        columns=[f"pred_{i}" for i in [1, 2, 3, 4, 5]],
    )

    # conditional stage2 among true 1/2 correctly routed to T
    mask_ok_route = true_T & pred_T
    if mask_ok_route.sum():
        stage2_oof_acc = float(
            accuracy_score(y_raw[mask_ok_route], oof_final[mask_ok_route])
        )
    else:
        stage2_oof_acc = float("nan")

    summary = {
        "feature_mode": feature_mode,
        "n_samples": len(df),
        "class_counts_raw": {str(int(c)): int(n) for c, n in zip(*np.unique(y_raw, return_counts=True))},
        "stage1_label_set": stage1_labels,
        "n_splits": N_SPLITS,
        "stage1_oof_accuracy": float(accuracy_score(s1_true, s1_pred)),
        "stage1_T_recall": t_recall,
        "stage1_T_precision": t_precision,
        "stage2_oof_acc_on_true12_predT": stage2_oof_acc,
        "cascade_oof_accuracy": m_final["accuracy"],
        "cascade_oof_balanced_accuracy": m_final["balanced_accuracy"],
        "cascade_oof_macro_f1": m_final["macro_f1"],
        "cascade_oof_qwk": m_final["qwk"],
        "majority_baseline_acc": float((y_raw == 1).mean()),
    }

    # save
    tag = "georad" if feature_mode == "geo_rad_foldselect" else "geoonly"
    detail.to_csv(OUT / f"{PREFIX}_{tag}_oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(
        OUT / f"{PREFIX}_{tag}_fold_metrics.csv", index=False, encoding="utf-8-sig"
    )
    cm_s1_df.to_csv(OUT / f"{PREFIX}_{tag}_stage1_confusion.csv", encoding="utf-8-sig")
    cm_final_df.to_csv(OUT / f"{PREFIX}_{tag}_final_confusion_5class.csv", encoding="utf-8-sig")
    with (OUT / f"{PREFIX}_{tag}_selected_radiomics.json").open("w", encoding="utf-8") as f:
        json.dump(rad_per_fold, f, ensure_ascii=False, indent=2)

    return pd.DataFrame(fold_rows), detail, summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    df, geo_cols, rad_cols = build_dataset(scores)
    print(
        f"入模 n={len(df)} | raw dist={df['difficulty'].value_counts().sort_index().to_dict()}"
    )
    print(
        "级联: Stage1=BRF(T/4/5[+3]) -> Stage2=LR(1vs2); 两步折内训练; 统一OOF",
        flush=True,
    )

    summaries = []
    for mode in ["geo_rad_foldselect", "geo_only"]:
        print(f"\n======== {mode} ========", flush=True)
        fold_df, detail, summary = run_cascade(
            df,
            geo_cols,
            rad_cols if mode == "geo_rad_foldselect" else None,
            mode,
        )
        summaries.append(summary)
        print(
            f"SUMMARY [{mode}] stage1_acc={summary['stage1_oof_accuracy']:.3f} "
            f"T_rec={summary['stage1_T_recall']:.3f} T_prec={summary['stage1_T_precision']:.3f} "
            f"cascade_acc={summary['cascade_oof_accuracy']:.3f} "
            f"cascade_qwk={summary['cascade_oof_qwk']:.3f}",
            flush=True,
        )

    # 对照扁平 BalancedRF（若已有）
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
        for s in summaries:
            s["flat_BRF_oof_accuracy_ref"] = flat_acc
            s["flat_BRF_oof_qwk_ref"] = flat_qwk
            s["cascade_minus_flat_acc"] = s["cascade_oof_accuracy"] - flat_acc
            s["cascade_minus_flat_qwk"] = s["cascade_oof_qwk"] - flat_qwk

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(OUT / f"{PREFIX}_summary.csv", index=False, encoding="utf-8-sig")
    meta = {
        "stage1": "BalancedRF on T={1,2} vs other difficulty labels present",
        "stage2": "LogisticRegression(class_weight=balanced) 1 vs 2, trained only on true 1/2 in fold",
        "inference": "if stage1==T then stage2 else use stage1 numeric label",
        "cv": f"StratifiedKFold n={N_SPLITS} on raw difficulty, seed={RANDOM_STATE}",
        "feature_modes": ["geo_rad_foldselect", "geo_only"],
        "note_label3": "If no single-stone label-3 cases, stage1 is effectively T/4/5",
    }
    with (OUT / f"{PREFIX}_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n===== 级联总表 =====")
    cols = [
        "feature_mode",
        "stage1_oof_accuracy",
        "stage1_T_recall",
        "stage1_T_precision",
        "stage2_oof_acc_on_true12_predT",
        "cascade_oof_accuracy",
        "cascade_oof_qwk",
        "majority_baseline_acc",
    ]
    extra = [c for c in ["flat_BRF_oof_accuracy_ref", "cascade_minus_flat_acc", "cascade_minus_flat_qwk"] if c in summary_df.columns]
    print(summary_df[cols + extra].to_string(index=False))
    print(f"\n写入: {OUT / (PREFIX + '_summary.csv')}")


if __name__ == "__main__":
    main()
