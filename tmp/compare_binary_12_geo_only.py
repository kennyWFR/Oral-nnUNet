"""1 vs 2: geometry-only binary LR and ordinal AT (no radiomics)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from mord import LogisticAT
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

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
DIFF = PROJECT / "asset" / "难度评分"
GEO = OUT / "scored_single_stone_geometry.csv"
RANDOM_STATE = 42
N_SPLITS = 5
PREFIX = "compare_binary_12_geo_only_strat5"
GEO_COLS = [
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


def load_scores():
    scores = {}
    for line in DIFF.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            scores[parts[0]] = int(parts[1])
    return scores


def metrics(yt, yp, score=None):
    cm = confusion_matrix(yt, yp, labels=[1, 2])
    tn, fp, fn, tp = cm.ravel()
    out = {
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(yt, yp)),
        "recall_1": float(tn / (tn + fp)) if tn + fp else 0.0,
        "recall_2": float(tp / (tp + fn)) if tp + fn else 0.0,
        "precision_1": float(tn / (tn + fn)) if tn + fn else 0.0,
        "precision_2": float(tp / (tp + fp)) if tp + fp else 0.0,
    }
    if score is not None:
        out["auc"] = float(roc_auc_score((yt == 2).astype(int), score))
    else:
        out["auc"] = float("nan")
    return out, cm


def main():
    scores = load_scores()
    geo = pd.read_csv(GEO)
    geo["case_id"] = geo["case_id"].astype(str)
    cols = [c for c in GEO_COLS if c in geo.columns]
    df = geo[["image_id", "case_id", "stone_id"] + cols].copy()
    df["difficulty"] = df["case_id"].map(scores)
    df = df[df["difficulty"].isin([1, 2])].copy().reset_index(drop=True)
    df["difficulty"] = df["difficulty"].astype(int)
    y = df["difficulty"].to_numpy()
    X = df[cols].astype(float)
    print("n", len(df), dict(zip(*np.unique(y, return_counts=True))))
    maj = int(pd.Series(y).mode().iloc[0])
    maj_acc = float((y == maj).mean())

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    models = ["binary_LR", "ordinal_AT"]
    oof_pred = {m: np.full(len(df), -1, dtype=int) for m in models}
    oof_score = {m: np.full(len(df), np.nan) for m in models}
    fold_rows = []

    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        ytr, yva = y[tr], y[va]
        sc = StandardScaler().fit(Xtr)

        lr = LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced")
        lr.fit(sc.transform(Xtr), ytr)
        proba = lr.predict_proba(sc.transform(Xva))
        idx2 = list(lr.classes_).index(2)
        pred = lr.predict(sc.transform(Xva)).astype(int)
        oof_pred["binary_LR"][va] = pred
        oof_score["binary_LR"][va] = proba[:, idx2]
        m, _ = metrics(yva, pred, proba[:, idx2])
        fold_rows.append({"fold": fold, "model": "binary_LR", **{f"val_{k}": v for k, v in m.items()}})
        print(f"Fold {fold} LR acc={m['accuracy']:.3f} auc={m['auc']:.3f}", flush=True)

        classes = np.array([1, 2])
        at = LogisticAT(alpha=1.0)
        at.fit(sc.transform(Xtr), np.searchsorted(classes, ytr))
        raw = at.predict(sc.transform(Xva))
        pred = classes[np.clip(np.rint(raw), 0, 1).astype(int)]
        score = np.clip(raw, 0, 1)
        oof_pred["ordinal_AT"][va] = pred
        oof_score["ordinal_AT"][va] = score
        m, _ = metrics(yva, pred, score)
        fold_rows.append({"fold": fold, "model": "ordinal_AT", **{f"val_{k}": v for k, v in m.items()}})
        print(f"Fold {fold} AT acc={m['accuracy']:.3f} auc={m['auc']:.3f}", flush=True)

    summary_rows = []
    detail = df[["image_id", "case_id", "stone_id", "difficulty"]].copy()
    for name in models:
        m, cm = metrics(y, oof_pred[name], oof_score[name])
        sub = pd.DataFrame(fold_rows)
        sub = sub[sub["model"] == name]
        summary_rows.append(
            {
                "model": name,
                "feature_set": "geo24_only",
                "n_samples": len(df),
                "n_class1": int((y == 1).sum()),
                "n_class2": int((y == 2).sum()),
                "split_mode": f"stratified_{N_SPLITS}",
                "oof_accuracy": m["accuracy"],
                "oof_balanced_accuracy": m["balanced_accuracy"],
                "oof_auc": m["auc"],
                "oof_macro_f1": m["macro_f1"],
                "oof_kappa": m["kappa"],
                "recall_1": m["recall_1"],
                "recall_2": m["recall_2"],
                "precision_1": m["precision_1"],
                "precision_2": m["precision_2"],
                "mean_fold_acc": float(sub["val_accuracy"].mean()),
                "std_fold_acc": float(sub["val_accuracy"].std()),
                "mean_fold_auc": float(sub["val_auc"].mean()),
                "majority_baseline_acc": maj_acc,
                "majority_class": maj,
            }
        )
        detail[f"pred_{name}"] = oof_pred[name]
        detail[f"score2_{name}"] = oof_score[name]
        pd.DataFrame(cm, index=["true_1", "true_2"], columns=["pred_1", "pred_2"]).to_csv(
            OUT / f"{PREFIX}_{name}_confusion.csv", encoding="utf-8-sig"
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / f"{PREFIX}_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(OUT / f"{PREFIX}_fold_metrics.csv", index=False, encoding="utf-8-sig")
    detail.to_csv(OUT / f"{PREFIX}_oof_predictions.csv", index=False, encoding="utf-8-sig")

    rad_path = OUT / "compare_binary_12_foldselect_strat5_summary.csv"
    if rad_path.exists():
        rad = pd.read_csv(rad_path)
        rad = rad[rad["model"].isin(["binary_LR", "ordinal_AT"])][
            ["model", "oof_auc", "oof_accuracy", "oof_balanced_accuracy", "recall_1", "recall_2"]
        ].rename(
            columns={
                "oof_auc": "georad_auc",
                "oof_accuracy": "georad_acc",
                "oof_balanced_accuracy": "georad_bacc",
                "recall_1": "georad_recall_1",
                "recall_2": "georad_recall_2",
            }
        )
        cmp = summary[
            ["model", "oof_auc", "oof_accuracy", "oof_balanced_accuracy", "recall_1", "recall_2"]
        ].merge(rad, on="model")
        cmp["delta_auc_geo_minus_georad"] = cmp["oof_auc"] - cmp["georad_auc"]
        cmp["delta_acc_geo_minus_georad"] = cmp["oof_accuracy"] - cmp["georad_acc"]
        cmp.to_csv(OUT / f"{PREFIX}_vs_georad.csv", index=False, encoding="utf-8-sig")
        print("\nvs geo+rad:")
        print(cmp.to_string(index=False))

    print("\n===== geo-only OOF =====")
    print(
        summary[
            [
                "model",
                "oof_auc",
                "oof_accuracy",
                "oof_balanced_accuracy",
                "recall_1",
                "recall_2",
                "majority_baseline_acc",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
