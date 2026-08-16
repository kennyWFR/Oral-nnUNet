"""
BalancedRF：估计数量稳定性 + 关键超参敏感性（同协议：几何+折内组学，分层4折）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
DIFFICULTY_FILE = PROJECT / "asset" / "难度评分"
GEO_CSV = OUT / "scored_single_stone_geometry.csv"
RAD_CSV = OUT / "scored_single_stone_radiomics.csv"
RANDOM_STATE = 42
N_SPLITS = 4
MIN_RAD, MAX_RAD, CORR_TH = 5, 10, 0.95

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
    return df, geo_cols, rad_cols


def oof_metrics(df, geo_cols, rad_cols, **brf_kwargs):
    y = df["difficulty"].to_numpy()
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.full(len(df), -1, dtype=int)
    for tr, va in skf.split(df, y):
        selected = select_radiomics(df.iloc[tr][rad_cols].astype(float), y[tr])
        feat = geo_cols + selected
        m = BalancedRandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            **brf_kwargs,
        )
        m.fit(df.iloc[tr][feat].astype(float), y[tr])
        oof[va] = m.predict(df.iloc[va][feat].astype(float))
    return {
        "accuracy": float(accuracy_score(y, oof)),
        "qwk": float(cohen_kappa_score(y, oof, weights="quadratic")),
        "macro_f1": float(f1_score(y, oof, average="macro", zero_division=0)),
        **brf_kwargs,
    }


def main():
    scores = load_scores()
    df, geo_cols, rad_cols = build_dataset(scores)
    print(f"n={len(df)}", flush=True)

    # 1) n_estimators 稳定性（“是否训够树”）
    n_list = [50, 100, 200, 300, 500, 800, 1000]
    rows_n = []
    for n in n_list:
        r = oof_metrics(df, geo_cols, rad_cols, n_estimators=n, max_depth=None, min_samples_leaf=1)
        rows_n.append(r)
        print(f"n_estimators={n}: acc={r['accuracy']:.4f} qwk={r['qwk']:.4f}", flush=True)
    n_df = pd.DataFrame(rows_n)
    n_df.to_csv(OUT / "balancedrf_n_estimators_stability.csv", index=False, encoding="utf-8-sig")

    # 相对 n=1000 的变化
    ref = n_df.iloc[-1]
    n_df["acc_delta_vs_1000"] = n_df["accuracy"] - ref["accuracy"]
    n_df["qwk_delta_vs_1000"] = n_df["qwk"] - ref["qwk"]

    # 2) 超参敏感性（固定 n_estimators=500）
    grid = []
    for max_depth in [None, 4, 6, 8, 12]:
        for min_samples_leaf in [1, 2, 4, 6]:
            for max_features in ["sqrt", 0.5, None]:
                r = oof_metrics(
                    df,
                    geo_cols,
                    rad_cols,
                    n_estimators=500,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features,
                )
                grid.append(r)
                print(
                    f"depth={max_depth} leaf={min_samples_leaf} feat={max_features}: "
                    f"acc={r['accuracy']:.3f} qwk={r['qwk']:.3f}",
                    flush=True,
                )
    g_df = pd.DataFrame(grid).sort_values(["accuracy", "qwk"], ascending=False)
    g_df.to_csv(OUT / "balancedrf_hyperparam_grid.csv", index=False, encoding="utf-8-sig")

    # 收敛判据：n>=500 后 Acc/QWK 波动
    tail = n_df[n_df["n_estimators"] >= 500]
    summary = {
        "meaning_of_convergence": (
            "BalancedRF has no gradient loss; 'converged' means OOF metrics stabilize "
            "as n_estimators increases (ensemble variance saturates)."
        ),
        "n_estimators_curve": n_df.to_dict(orient="records"),
        "stability_n_ge_500": {
            "acc_range": float(tail["accuracy"].max() - tail["accuracy"].min()),
            "qwk_range": float(tail["qwk"].max() - tail["qwk"].min()),
            "acc_std": float(tail["accuracy"].std()),
            "qwk_std": float(tail["qwk"].std()),
        },
        "best_grid_top5": g_df.head(5).to_dict(orient="records"),
        "baseline_used_previously": {
            "n_estimators": 500,
            "max_depth": None,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
        },
    }
    with (OUT / "balancedrf_convergence_and_tuning_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== n_estimators 稳定性 =====")
    print(n_df[["n_estimators", "accuracy", "qwk", "acc_delta_vs_1000", "qwk_delta_vs_1000"]].to_string(index=False))
    print("\n===== 超参网格 Top5 =====")
    print(
        g_df.head(5)[
            ["n_estimators", "max_depth", "min_samples_leaf", "max_features", "accuracy", "qwk", "macro_f1"]
        ].to_string(index=False)
    )
    print(
        f"\nn>=500 时 Acc 波动范围={summary['stability_n_ge_500']['acc_range']:.4f}, "
        f"QWK 波动范围={summary['stability_n_ge_500']['qwk_range']:.4f}"
    )


if __name__ == "__main__":
    main()
