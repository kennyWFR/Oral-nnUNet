# -*- coding: utf-8 -*-
"""PPT distributions: 24 geometry + production 12 radiomics, by difficulty."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_feature_mode_model_sweep as base
import shap_figures_v2 as sv2

PROJECT = base.PROJECT
OUT = Path(r"C:\Users\Junbo\Desktop\0830 ppt图片")
DATA = PROJECT / "test" / "difficulty_model_trial" / "ppt_data"
LABELS = [1, 2, 4, 5]
CLASS_LAB = {1: "1 口内切开", 2: "2 内镜辅助", 4: "4 碎石", 5: "5 口外/未取"}
CLASS_COL = {1: "#0072B2", 2: "#E69F00", 4: "#009E73", 5: "#CC79A7"}

GEO_CN = {
    "volume_mm3": "体积 mm³",
    "surface_area_mm2": "表面积 mm²",
    "equivalent_diameter_mm": "等效直径 mm",
    "max_feret_diameter_mm": "最大径 mm",
    "major_axis_length_mm": "长轴 mm",
    "minor_axis_length_mm": "短轴 mm",
    "axis_ratio_major_minor": "长短轴比",
    "bbox_length_x_mm": "包围盒 X mm",
    "bbox_length_y_mm": "包围盒 Y mm",
    "bbox_length_z_mm": "包围盒 Z mm",
    "bbox_diagonal_mm": "包围盒对角线 mm",
    "sphericity": "球形度",
    "compactness": "紧密度",
    "centroid_x_mm": "质心 X mm",
    "centroid_y_mm": "质心 Y mm",
    "centroid_z_mm": "质心 Z mm",
    "extraction_distance_mm": "取出距离 mm",
    "min_surface_dist_voxels": "最近表面距（体素）",
    "max_surface_dist_voxels": "最远表面距（体素）",
    "vertical_distance_mm": "头尾侧高低 mm",
    "lr_line_distance_mm": "下颌角连线距 mm",
    "foot_to_left_mm": "垂足至左下颌角 mm",
    "foot_to_right_mm": "垂足至右下颌角 mm",
    "foot_lr_mid_offset_ratio": "左右偏中比",
}

for _fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"):
    if Path(_fp).exists():
        try:
            font_manager.fontManager.addfont(_fp)
        except Exception:
            pass

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "figure.dpi": 140,
    "savefig.dpi": 380,
})


def load_df():
    base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_模型识别单结石"
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    df = df[df["difficulty"].isin(LABELS)].reset_index(drop=True)
    return df, geo_cols, rad_cols


def fold_and_production(df, rad_cols):
    y = df["difficulty"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=base.RANDOM_STATE)
    freq = Counter()
    fold_lists = []
    for i, (tr, _) in enumerate(skf.split(df, y), start=1):
        sel = base.select_mrmr_fcq(df.iloc[tr][rad_cols].astype(float), y[tr])
        fold_lists.append(sel)
        freq.update(sel)
    prod = base.select_mrmr_fcq(df[rad_cols].astype(float), y)
    return prod, fold_lists, freq


def box_grid(df, cols, titles, stem: Path, suptitle: str, ncols: int, figsize):
    n = len(cols)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, facecolor="white")
    axes = np.atleast_1d(axes).ravel()
    xpos = np.arange(len(LABELS))
    for ax, col, title in zip(axes, cols, titles):
        data = [df.loc[df["difficulty"] == c, col].astype(float).dropna().to_numpy() for c in LABELS]
        bp = ax.boxplot(
            data, positions=xpos, widths=0.58, patch_artist=True, showfliers=False,
            medianprops=dict(color="#1F2A33", lw=1.2),
            whiskerprops=dict(color="#666666", lw=0.8),
            capprops=dict(color="#666666", lw=0.8),
            boxprops=dict(lw=0.7),
        )
        for patch, c in zip(bp["boxes"], LABELS):
            patch.set_facecolor(CLASS_COL[c])
            patch.set_alpha(0.35)
            patch.set_edgecolor(CLASS_COL[c])
        for i, (c, vals) in enumerate(zip(LABELS, data)):
            if len(vals) == 0:
                continue
            jitter = (np.random.default_rng(0).random(len(vals)) - 0.5) * 0.18
            ax.scatter(np.full(len(vals), xpos[i]) + jitter, vals, s=10, color=CLASS_COL[c],
                       alpha=0.75, zorder=3, linewidths=0)
        ax.set_xticks(xpos)
        ax.set_xticklabels(["1", "2", "4", "5"], fontsize=8)
        ax.set_title(title, fontsize=8.5, pad=3)
        ax.tick_params(labelsize=7, length=2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle(suptitle, fontsize=13, y=1.01)
    # legend
    handles = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=CLASS_COL[c],
                   markersize=8, label=CLASS_LAB[c], alpha=0.8)
        for c in LABELS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df, geo_cols, rad_cols = load_df()
    prod, fold_lists, freq = fold_and_production(df, rad_cols)
    labels = sv2.make_unique_labels(prod)

    size_shape = [
        "volume_mm3", "surface_area_mm2", "equivalent_diameter_mm", "max_feret_diameter_mm",
        "major_axis_length_mm", "minor_axis_length_mm", "axis_ratio_major_minor",
        "bbox_length_x_mm", "bbox_length_y_mm", "bbox_length_z_mm", "bbox_diagonal_mm",
        "sphericity", "compactness",
    ]
    pose_path = [
        "centroid_x_mm", "centroid_y_mm", "centroid_z_mm",
        "extraction_distance_mm", "min_surface_dist_voxels", "max_surface_dist_voxels",
        "vertical_distance_mm", "lr_line_distance_mm",
        "foot_to_left_mm", "foot_to_right_mm", "foot_lr_mid_offset_ratio",
    ]
    size_shape = [c for c in size_shape if c in geo_cols]
    pose_path = [c for c in pose_path if c in geo_cols]

    box_grid(
        df, size_shape, [GEO_CN[c] for c in size_shape],
        OUT / "几何特征分布_大小形态",
        f"几何特征分布（大小 / 形态）　n = {len(df)}　横轴为难度等级",
        ncols=5, figsize=(13.6, 7.2),
    )
    box_grid(
        df, pose_path, [GEO_CN[c] for c in pose_path],
        OUT / "几何特征分布_位置路径",
        f"几何特征分布（质心 / 取出路径 / 下颌角连线）　n = {len(df)}　横轴为难度等级",
        ncols=4, figsize=(12.4, 7.0),
    )
    box_grid(
        df, geo_cols, [GEO_CN.get(c, c) for c in geo_cols],
        OUT / "几何特征分布_24维总览",
        f"24 维几何特征按术式难度的分布　n = {len(df)}",
        ncols=6, figsize=(15.2, 8.4),
    )
    box_grid(
        df, prod, labels,
        OUT / "组学特征分布_投产12维",
        f"定稿组学（全队列 Spearman top100 → mRMR-FCQ k=12）按难度分布　n = {len(df)}",
        ncols=4, figsize=(13.2, 8.0),
    )

    freq_df = pd.DataFrame(
        [{"feature": f, "label": sv2.pretty_name(f), "n_folds": freq[f],
          "in_production": f in prod} for f in sorted(freq, key=lambda x: (-freq[x], x))]
    )
    DATA.mkdir(parents=True, exist_ok=True)
    freq_df.to_csv(DATA / "组学_各折入选频次.csv", index=False, encoding="utf-8-sig")
    pd.Series(prod, name="production_radiomics").to_csv(
        DATA / "组学_投产12维名单.csv", index=False, encoding="utf-8-sig"
    )
    meta = {
        "n": int(len(df)),
        "dist": {int(k): int(v) for k, v in df["difficulty"].value_counts().sort_index().items()},
        "production_12": prod,
        "fold_lists": fold_lists,
        "n_unique_across_folds": int(len(freq)),
        "n_in_at_least_2_folds": int(sum(v >= 2 for v in freq.values())),
        "n_in_all_5_folds": int(sum(v == 5 for v in freq.values())),
    }
    (DATA / "组学_折内与投产_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("n", len(df), meta["dist"])
    print("production 12:")
    for a, b in zip(prod, labels):
        print(f"  {b:40s}  folds={freq[a]}  {a}")
    print("unique across folds", len(freq), ">=2 folds", meta["n_in_at_least_2_folds"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
