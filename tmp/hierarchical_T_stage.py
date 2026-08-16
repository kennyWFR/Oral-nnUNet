"""Hierarchical: stage1 T={1,2} vs 4 vs 5; cascade with binary 1vs2 LR OOF."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
RANDOM_STATE = 42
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


def load_scores():
    scores = {}
    for line in (PROJECT / "asset" / "难度评分").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        a, b = line.split()[:2]
        scores[a] = int(b)
    return scores


def select_rad(X, y_num):
    X = X.loc[:, X.std() > 1e-8].copy()
    scores = {}
    for col in X.columns:
        rho, _ = spearmanr(X[col], y_num)
        scores[col] = abs(rho) if np.isfinite(rho) else 0.0
    ranked = sorted(scores.items(), key=lambda t: t[1], reverse=True)
    sel = []
    for col, _ in ranked:
        if len(sel) >= 10:
            break
        if not sel or all(abs(X[col].corr(X[s])) <= 0.95 for s in sel):
            sel.append(col)
    if len(sel) < 5:
        sel = [c for c, _ in ranked[:5]]
    return sel[:10]


def main():
    scores = load_scores()
    geo = pd.read_csv(OUT / "scored_single_stone_geometry.csv")
    geo["case_id"] = geo["case_id"].astype(str)
    geo_cols = [c for c in GEO_COLS if c in geo.columns]
    rad = pd.read_csv(OUT / "scored_single_stone_radiomics.csv")
    rad = rad[(rad["radiomics_status"] == "ok") & (rad["stone_count_in_image"] == 1)].copy()
    rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)
    rad_cols = [c for c in rad.columns if c not in META and c not in GEO_COLS]
    df = geo[["image_id", "case_id", "stone_id"] + geo_cols].merge(
        rad[["case_id", "stone_id"] + rad_cols], on=["case_id", "stone_id"]
    )
    df["difficulty"] = df["case_id"].map(scores)
    df = df[df["difficulty"].notna()].copy()
    df["difficulty"] = df["difficulty"].astype(int)
    df = df[df["difficulty"].isin([1, 2, 4, 5])].reset_index(drop=True)

    # stage1 numeric codes: T=0, 4=1, 5=2
    df["stage1_code"] = df["difficulty"].map({1: 0, 2: 0, 4: 1, 5: 2}).astype(int)
    code_to_name = {0: "T", 1: 4, 2: 5}
    print("stage1 counts T/4/5:", df["stage1_code"].value_counts().sort_index().to_dict())
    print("note: label 3 absent in single-stone modeling set")

    y = df["stage1_code"].to_numpy()
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    oof = np.full(len(df), -1, dtype=int)
    for tr, va in skf.split(df, y):
        sel = select_rad(df.iloc[tr][rad_cols].astype(float), y[tr])
        feat = geo_cols + sel
        clf = BalancedRandomForestClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            n_jobs=-1,
        )
        clf.fit(df.iloc[tr][feat].astype(float), y[tr])
        oof[va] = clf.predict(df.iloc[va][feat].astype(float))

    names = ["T", 4, 5]
    codes = [0, 1, 2]
    cm = confusion_matrix(y, oof, labels=codes)
    print("\nStage1 confusion (rows true T/4/5):")
    print(pd.DataFrame(cm, index=names, columns=[f"pred_{n}" for n in names]))
    print("stage1 acc", accuracy_score(y, oof))
    print("stage1 macro_f1", f1_score(y, oof, average="macro"))
    print("stage1 qwk", cohen_kappa_score(y, oof, weights="quadratic"))

    true_T = df["difficulty"].isin([1, 2]).to_numpy()
    pred_T = oof == 0
    print("T recall (true 1/2 predicted T):", f"{(pred_T & true_T).sum()}/{true_T.sum()}")
    print("precision of pred T:", f"{(pred_T & true_T).sum()}/{pred_T.sum()}")

    # cascade with existing binary LR OOF
    b = pd.read_csv(OUT / "compare_binary_12_foldselect_strat5_oof_predictions.csv")
    b["case_id"] = b["case_id"].astype(str)
    sim = df[["case_id", "difficulty"]].copy()
    sim["stage1_pred_code"] = oof
    sim = sim.merge(b[["case_id", "pred_binary_LR"]], on="case_id", how="left")
    final = []
    for _, r in sim.iterrows():
        if int(r["stage1_pred_code"]) == 0:
            if pd.notna(r["pred_binary_LR"]):
                final.append(int(r["pred_binary_LR"]))
            else:
                # stage1 把 4/5 误判为 T：二分类专用模型未覆盖，记为错误分流
                final.append(1)
        elif int(r["stage1_pred_code"]) == 1:
            final.append(4)
        else:
            final.append(5)
    sim["final"] = final
    yt = sim["difficulty"].to_numpy()
    yp = sim["final"].to_numpy()
    print("\nCascade final acc (1/2/4/5):", accuracy_score(yt, yp))
    print("Cascade QWK:", cohen_kappa_score(yt, yp, weights="quadratic"))
    print(confusion_matrix(yt, yp, labels=[1, 2, 4, 5]))

    flat = pd.read_csv(OUT / "compare_tree_family_foldselect_strat4_oof_predictions.csv")
    flat["case_id"] = flat["case_id"].astype(str)
    mrg = sim[["case_id", "difficulty"]].merge(flat[["case_id", "pred_BalancedRF"]], on="case_id")
    print("\nFlat BalancedRF acc:", accuracy_score(mrg["difficulty"], mrg["pred_BalancedRF"]))
    print("Flat BalancedRF QWK:", cohen_kappa_score(mrg["difficulty"], mrg["pred_BalancedRF"], weights="quadratic"))
    print(confusion_matrix(mrg["difficulty"], mrg["pred_BalancedRF"], labels=[1, 2, 4, 5]))

    out = {
        "stage1_acc": float(accuracy_score(y, oof)),
        "stage1_macro_f1": float(f1_score(y, oof, average="macro")),
        "cascade_acc": float(accuracy_score(yt, yp)),
        "cascade_qwk": float(cohen_kappa_score(yt, yp, weights="quadratic")),
        "flat_brf_acc": float(accuracy_score(mrg["difficulty"], mrg["pred_BalancedRF"])),
        "flat_brf_qwk": float(
            cohen_kappa_score(mrg["difficulty"], mrg["pred_BalancedRF"], weights="quadratic")
        ),
        "t_recall": float((pred_T & true_T).sum() / true_T.sum()),
        "t_precision": float((pred_T & true_T).sum() / pred_T.sum()) if pred_T.sum() else None,
    }
    pd.Series(out).to_csv(OUT / "hierarchical_T345_vs_flat_summary.csv", encoding="utf-8-sig")
    sim.to_csv(OUT / "hierarchical_T345_cascade_oof.csv", index=False, encoding="utf-8-sig")
    print("\nWrote hierarchical_T345_vs_flat_summary.csv")


if __name__ == "__main__":
    main()
