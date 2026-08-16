# -*- coding: utf-8 -*-
"""
结石难度多分类模型 SHAP 分析
参考：火山引擎文章「多分类模型的 SHAP 特征贡献图」
  https://developer.volcengine.com/articles/7432210796618842162

协议对齐项目定稿：
  - 几何全量 + 折内风格 mRMR-FCQ（在训练集上选 k=12）
  - BalancedRF
  - 分层划分后在测试集上计算 SHAP
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.ensemble import BalancedRandomForestClassifier
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

PROJECT = Path(r"C:\Users\Junbo\PycharmProjects\nnUNet")
OUT = PROJECT / "test" / "difficulty_model_trial" / "shap_analysis"
OUT.mkdir(parents=True, exist_ok=True)

GEO_CSV = PROJECT / "test/difficulty_model_trial/scored_single_stone_geometry.csv"
RAD_CSV = PROJECT / "test/difficulty_model_trial/scored_single_stone_radiomics.csv"
DIFF = PROJECT / "asset/难度评分"
RANDOM_STATE = 42

GEO_FEATURE_COLS = [
    "volume_mm3", "surface_area_mm2", "equivalent_diameter_mm", "max_feret_diameter_mm",
    "major_axis_length_mm", "minor_axis_length_mm", "axis_ratio_major_minor",
    "bbox_length_x_mm", "bbox_length_y_mm", "bbox_length_z_mm", "bbox_diagonal_mm",
    "sphericity", "compactness", "centroid_x_mm", "centroid_y_mm", "centroid_z_mm",
    "extraction_distance_mm", "min_surface_dist_voxels", "max_surface_dist_voxels",
    "vertical_distance_mm", "lr_line_distance_mm", "foot_to_left_mm", "foot_to_right_mm",
    "foot_lr_mid_offset_ratio",
]
META = {
    "image_id", "case_id", "stone_id", "stone_count_in_image", "centroid_i", "centroid_j",
    "centroid_k", "volume_voxels", "radiomics_status", "difficulty", "relation",
}
PROCEDURE = {
    1: "1_直接口内切开",
    2: "2_内镜辅助口内",
    4: "4_碎石",
    5: "5_口外/未取出",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
})


def load_scores():
    s = {}
    for line in DIFF.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            p = line.split()
            s[p[0]] = int(p[1])
    return s


def build_df(scores):
    geo = pd.read_csv(GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    gcols = [c for c in GEO_FEATURE_COLS if c in geo.columns]
    rad = pd.read_csv(RAD_CSV)
    rad = rad[(rad.radiomics_status == "ok") & (rad.stone_count_in_image == 1)].copy()
    rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)
    rcols = [c for c in rad.columns if c not in META and c not in GEO_FEATURE_COLS]
    df = geo[["image_id", "case_id", "stone_id"] + gcols].merge(
        rad[["case_id", "stone_id"] + rcols], on=["case_id", "stone_id"]
    )
    df["difficulty"] = df["case_id"].map(scores)
    df = df[df.difficulty.notna()].copy()
    df["difficulty"] = df.difficulty.astype(int)
    return df, gcols, rcols


def select_mrmr_fcq(X, y, k=12, top=100):
    X = X.loc[:, X.std() > 1e-8].copy()
    scores = {c: abs(spearmanr(X[c], y)[0] or 0) for c in X.columns}
    ranked = sorted(scores, key=scores.get, reverse=True)[:top]
    X = X[ranked]
    rel = {c: scores[c] for c in ranked}
    remaining = list(ranked)
    selected = [max(remaining, key=lambda c: rel[c])]
    remaining.remove(selected[0])
    corr = X.corr().abs().fillna(0.0)
    while len(selected) < min(k, X.shape[1]) and remaining:
        best, best_s = None, -1e18
        for c in remaining:
            red = float(corr.loc[c, selected].mean())
            sc = rel[c] / (red + 1e-8)
            if sc > best_s:
                best_s, best = sc, c
        selected.append(best)
        remaining.remove(best)
    return selected


def short_name(feat: str, max_len: int = 40) -> str:
    if feat in GEO_FEATURE_COLS:
        return feat
    # keep last 2-3 tokens of radiomics name
    parts = feat.split("_")
    if len(parts) >= 3:
        s = "_".join(parts[-2:])
    else:
        s = feat
    return s if len(s) <= max_len else s[: max_len - 2] + ".."


def main():
    scores = load_scores()
    df, gcols, rcols = build_df(scores)
    y = df["difficulty"]
    print(f"n={len(df)} classes={sorted(y.unique())}")

    X_all = df[gcols + rcols]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
    )

    # 仅在训练集筛选组学（防泄漏）
    selected_rad = select_mrmr_fcq(X_tr[rcols].astype(float), y_tr.to_numpy(), k=12, top=100)
    feat = gcols + selected_rad
    print(f"n_feat={len(feat)} (geo={len(gcols)}, rad={len(selected_rad)})")

    X_train = X_tr[feat].astype(float)
    X_test = X_te[feat].astype(float)

    model = BalancedRandomForestClassifier(
        n_estimators=500,
        random_state=RANDOM_STATE,
        sampling_strategy="all",
        replacement=True,
        bootstrap=False,
        n_jobs=-1,
    )
    model.fit(X_train, y_tr)
    print("model classes_", list(model.classes_))

    # ---- SHAP (TreeExplainer) ----
    explainer = shap.TreeExplainer(model)
    shap_raw = explainer.shap_values(X_test)

    # 兼容不同 shap 版本输出
    # 新版常见: (n_samples, n_features, n_classes)
    # 旧版常见: list of (n_samples, n_features)
    if isinstance(shap_raw, list):
        # list aligned with model.classes_
        shap_by_class = {int(c): np.asarray(sv) for c, sv in zip(model.classes_, shap_raw)}
    else:
        arr = np.asarray(shap_raw)
        if arr.ndim == 3:
            # guess axis
            if arr.shape[1] == X_test.shape[1] and arr.shape[2] == len(model.classes_):
                shap_by_class = {int(c): arr[:, :, i] for i, c in enumerate(model.classes_)}
            elif arr.shape[0] == len(model.classes_) and arr.shape[2] == X_test.shape[1]:
                shap_by_class = {int(c): arr[i].T if arr[i].shape[0] == X_test.shape[1] else arr[i]
                                 for i, c in enumerate(model.classes_)}
            else:
                # try (n_class, n_sample, n_feat)
                shap_by_class = {int(c): arr[i] for i, c in enumerate(model.classes_)}
        else:
            raise RuntimeError(f"Unexpected shap shape: {arr.shape}")

    # 校验 shape
    for c, sv in shap_by_class.items():
        if sv.shape != X_test.shape:
            # try transpose
            if sv.T.shape == X_test.shape:
                shap_by_class[c] = sv.T
            else:
                raise RuntimeError(f"class {c} shap shape {sv.shape} vs X {X_test.shape}")

    classes = [int(c) for c in model.classes_]
    importance = {}
    for c in classes:
        importance[PROCEDURE.get(c, str(c))] = np.abs(shap_by_class[c]).mean(axis=0)

    importance_df = pd.DataFrame(importance, index=feat)
    importance_df["row_sum"] = importance_df.sum(axis=1)
    importance_df = importance_df.sort_values("row_sum", ascending=False)
    importance_df.to_csv(OUT / "shap_mean_abs_by_class.csv", encoding="utf-8-sig")
    pd.Series(selected_rad, name="selected_radiomics").to_csv(
        OUT / "selected_radiomics_for_shap.csv", index=False, encoding="utf-8-sig"
    )

    # ---- 图1：多分类堆叠条形图（文章同款思路）----
    plot_df = importance_df.drop(columns=["row_sum"]).copy()
    plot_df = plot_df.loc[plot_df.sum(axis=1).sort_values(ascending=True).index]
    # 缩短特征名便于显示
    plot_df.index = [short_name(i) for i in plot_df.index]

    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
    colors = sns.color_palette("Set2", n_colors=len(plot_df.columns))
    bottom = np.zeros(len(plot_df))
    for i, col in enumerate(plot_df.columns):
        ax.barh(plot_df.index, plot_df[col], left=bottom, color=colors[i], label=col, height=0.75)
        bottom += plot_df[col].to_numpy()
    ax.set_xlabel("mean(|SHAP value|)  对模型输出幅度的平均影响")
    ax.set_title("多分类特征贡献（按术式类别堆叠）\nBalancedRF + 几何 + mRMR-FCQ")
    ax.legend(title="类别", loc="lower right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "shap_multiclass_stacked_bar.png")
    fig.savefig(OUT / "shap_multiclass_stacked_bar.svg")
    plt.close(fig)

    # ---- 图2：总体 mean(|SHAP|) 条形图 ----
    overall = importance_df["row_sum"].sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 7), dpi=200)
    ax.barh([short_name(i) for i in overall.index], overall.values, color="#0072B2", alpha=0.85)
    ax.set_xlabel("Σ_c mean(|SHAP_c|)")
    ax.set_title("特征总体贡献排序（各类 |SHAP| 均值之和）")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "shap_overall_importance.png")
    fig.savefig(OUT / "shap_overall_importance.svg")
    plt.close(fig)

    # ---- 图3：对每一类做 summary beeswarm（取样本最多的两类 + 总体）----
    # 使用 shap.Explanation 更稳
    for c in classes:
        sv = shap_by_class[c]
        plt.figure(figsize=(8, 6), dpi=200)
        shap.summary_plot(
            sv,
            X_test,
            feature_names=[short_name(f, 35) for f in feat],
            show=False,
            max_display=15,
            plot_size=None,
        )
        plt.title(f"SHAP summary — 类别 {PROCEDURE.get(c, c)}")
        plt.tight_layout()
        plt.savefig(OUT / f"shap_summary_class_{c}.png")
        plt.savefig(OUT / f"shap_summary_class_{c}.svg")
        plt.close()

    # ---- 图4：全局（把各类 |SHAP| 平均后再 beeswarm 不太标准）；改为类间热图 ----
    heat = importance_df.drop(columns=["row_sum"])
    heat.index = [short_name(i, 35) for i in heat.index]
    # 取 top 20 by row_sum
    top_idx = importance_df.head(20).index
    heat20 = importance_df.loc[top_idx].drop(columns=["row_sum"])
    heat20.index = [short_name(i, 35) for i in heat20.index]
    fig, ax = plt.subplots(figsize=(7, 8), dpi=200)
    sns.heatmap(heat20, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax)
    ax.set_title("各类别 mean(|SHAP|) 热图（Top20 特征）")
    fig.tight_layout()
    fig.savefig(OUT / "shap_class_feature_heatmap.png")
    fig.savefig(OUT / "shap_class_feature_heatmap.svg")
    plt.close(fig)

    meta = {
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_geo": len(gcols),
        "n_rad_selected": len(selected_rad),
        "selected_radiomics": selected_rad,
        "classes": classes,
        "reference": "https://developer.volcengine.com/articles/7432210796618842162",
        "model": "BalancedRandomForestClassifier",
        "outputs": [
            "shap_multiclass_stacked_bar.png",
            "shap_overall_importance.png",
            "shap_class_feature_heatmap.png",
            "shap_summary_class_*.png",
            "shap_mean_abs_by_class.csv",
        ],
    }
    (OUT / "shap_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved ->", OUT)
    print(importance_df.head(10)[["row_sum"]])


if __name__ == "__main__":
    main()
