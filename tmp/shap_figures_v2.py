# -*- coding: utf-8 -*-
"""
SHAP 可视化增强：
1) 3D 多分类特征贡献柱状图
2) 修复短名碰撞导致的排序错觉；几何/组学分面展示
3) BalancedRF vs 其他模型对比图
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

PROJECT = Path(r"C:\Users\Junbo\PycharmProjects\nnUNet")
SHAP_DIR = PROJECT / "test" / "difficulty_model_trial" / "shap_analysis"
SLIDE_DIR = PROJECT / "test" / "difficulty_model_trial" / "slide_map_15_38"
OUT = SHAP_DIR / "figures_v2"
OUT.mkdir(parents=True, exist_ok=True)

GEO_FEATURE_COLS = {
    "volume_mm3", "surface_area_mm2", "equivalent_diameter_mm", "max_feret_diameter_mm",
    "major_axis_length_mm", "minor_axis_length_mm", "axis_ratio_major_minor",
    "bbox_length_x_mm", "bbox_length_y_mm", "bbox_length_z_mm", "bbox_diagonal_mm",
    "sphericity", "compactness", "centroid_x_mm", "centroid_y_mm", "centroid_z_mm",
    "extraction_distance_mm", "min_surface_dist_voxels", "max_surface_dist_voxels",
    "vertical_distance_mm", "lr_line_distance_mm", "foot_to_left_mm", "foot_to_right_mm",
    "foot_lr_mid_offset_ratio",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
})
PAL = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
       "sky": "#56B4E9", "purple": "#CC79A7"}


def save(fig, stem: str):
    fig.savefig(OUT / f"{stem}.png")
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)


def pretty_name(feat: str) -> str:
    """只保留真正的特征类型名（去掉 wavelet/LoG/original 滤波前缀）。"""
    if feat in GEO_FEATURE_COLS:
        return feat
    for key in ("firstorder_", "glcm_", "glszm_", "glrlm_", "ngtdm_", "gldm_", "shape_"):
        idx = feat.find(key)
        if idx >= 0:
            return feat[idx:]
    if feat.startswith("original_"):
        return feat[len("original_"):]
    if feat.startswith("wavelet-") and "_" in feat:
        return "_".join(feat.split("_")[1:])
    return feat


def _filter_tag(feat: str) -> str:
    """重名时用于消歧的短标记（仅必要时追加；不再显示 W-HHL 等前缀）。"""
    if feat.startswith("log-sigma-"):
        sigma = feat[len("log-sigma-"):].split("-mm")[0].replace("-", ".")
        return f"σ{sigma}"
    # wavelet / original：用序号消歧，避免再出现 HHL/HLH 字样
    return ""


def make_unique_labels(index: list[str]) -> list[str]:
    bases = [pretty_name(f) for f in index]
    counts: dict[str, int] = {}
    for b in bases:
        counts[b] = counts.get(b, 0) + 1
    seen: dict[str, int] = {}
    labels = []
    for feat, base in zip(index, bases):
        if counts[base] == 1:
            labels.append(base)
            continue
        seen[base] = seen.get(base, 0) + 1
        tag = _filter_tag(feat)
        if tag:
            labels.append(f"{base} ({tag})")
        else:
            labels.append(f"{base} #{seen[base]}")
    return labels


def short_class_label(col: str) -> str:
    """3D 图用的更短类别名，减少与坐标轴重叠。"""
    mapping = {
        "1_直接口内切开": "1 口内切开",
        "2_内镜辅助口内": "2 内镜辅助",
        "4_碎石": "4 碎石",
        "5_口外/未取出": "5 口外/未取",
    }
    return mapping.get(col, col.replace("_", "\n"))


def load_importance() -> pd.DataFrame:
    df = pd.read_csv(SHAP_DIR / "shap_mean_abs_by_class.csv", index_col=0)
    df["feature_type"] = ["几何" if i in GEO_FEATURE_COLS else "组学" for i in df.index]
    df["label"] = make_unique_labels(df.index.tolist())
    assert df["label"].is_unique, df["label"][df["label"].duplicated()].tolist()
    return df


def plot_overall_split(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharex=False)
    for ax, ftype, color in zip(axes, ["几何", "组学"], [PAL["blue"], PAL["orange"]]):
        sub = df[df["feature_type"] == ftype].sort_values("row_sum", ascending=True)
        ax.barh(sub["label"], sub["row_sum"], color=color, alpha=0.9, edgecolor="black", lw=0.3)
        ax.set_title(f"{ftype}特征总体贡献\n(按 Σ mean(|SHAP|) 排序)")
        ax.set_xlabel("Σ_c mean(|SHAP_c|)")
        # 标注名次
        ranks = sub["row_sum"].rank(ascending=False).astype(int)
        for y, (lab, val, r) in enumerate(zip(sub["label"], sub["row_sum"], ranks)):
            ax.text(val + 0.001, y, f"#{int(r)}", va="center", fontsize=7, color="#333")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("总体特征贡献（几何 / 组学 分开展示）\n已修复短名碰撞，排序与数值一致", fontsize=12)
    fig.tight_layout()
    save(fig, "shap_overall_geo_vs_rad")


def plot_stacked_split(df: pd.DataFrame):
    class_cols = [c for c in df.columns if c not in {"row_sum", "feature_type", "label"}]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    colors = sns.color_palette("Set2", n_colors=len(class_cols))
    for ax, ftype in zip(axes, ["几何", "组学"]):
        sub = df[df["feature_type"] == ftype].copy()
        sub = sub.sort_values("row_sum", ascending=True)
        bottom = np.zeros(len(sub))
        for i, col in enumerate(class_cols):
            ax.barh(sub["label"], sub[col], left=bottom, color=colors[i], label=col, height=0.75)
            bottom += sub[col].to_numpy()
        ax.set_title(f"{ftype}特征 — 按术式类别堆叠 SHAP")
        ax.set_xlabel("mean(|SHAP value|)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ftype == "组学":
            ax.legend(title="类别", loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("多分类堆叠贡献图（几何 / 组学分面）", fontsize=12)
    fig.tight_layout()
    save(fig, "shap_stacked_geo_vs_rad")


def _draw_3d_bars(ax, data: pd.DataFrame, class_cols: list[str], cmap):
    """经典 Matplotlib Axes3D bar3d：不透明，并按远→近逐柱绘制。"""
    features = data["label"].tolist()
    n_f, n_c = len(features), len(class_cols)

    if hasattr(ax, "computed_zorder"):
        ax.computed_zorder = False

    # 远（大 fi）→ 近（小 fi）；同层偏远类别先画
    for fi in range(n_f - 1, -1, -1):
        for ci in range(n_c - 1, -1, -1):
            val = float(data.iloc[fi][class_cols[ci]])
            if val <= 0:
                continue
            coll = ax.bar3d(
                [ci], [fi], [0.0],
                [0.55], [0.55], [val],
                color=[cmap[ci]],
                shade=True,
                alpha=1.0,
                edgecolor="black",
                linewidth=0.25,
            )
            # 近处更高 zorder
            coll.set_alpha(1.0)
            coll.set_zorder(100 + (n_f - fi) * 20 + (n_c - ci))

    ax.set_xticks(np.arange(n_c) + 0.275)
    ax.set_xticklabels([short_class_label(c) for c in class_cols], fontsize=8)
    ax.set_yticks(np.arange(n_f) + 0.275)
    ax.set_yticklabels([f"F{i+1:02d}" for i in range(n_f)], fontsize=8)
    ax.tick_params(axis="x", pad=6, labelsize=8)
    ax.tick_params(axis="y", pad=4, labelsize=8)
    ax.tick_params(axis="z", pad=4, labelsize=8)
    ax.set_zlabel("mean(|SHAP|)", labelpad=10)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_ylim(-0.5, n_f - 0.15)
    ax.set_xlim(-0.35, n_c - 0.15)
    ax.view_init(elev=26, azim=-58)
    try:
        ax.set_box_aspect((1.2, 1.45, 0.9))
    except Exception:
        pass
    return features


def plot_3d_importance(df: pd.DataFrame, top_n: int = 12):
    """恢复经典 bar3d 3D 图；热力图仍保留作无遮挡备选。"""
    from matplotlib.patches import Patch

    class_cols = [c for c in df.columns if c not in {"row_sum", "feature_type", "label"}]
    top = df.sort_values("row_sum", ascending=False).head(top_n).iloc[::-1]
    n_c = len(class_cols)
    cmap = sns.color_palette("Set2", n_colors=n_c)

    def _save_3d(stem: str, data: pd.DataFrame, title: str):
        fig = plt.figure(figsize=(14.2, 8.2))
        ax = fig.add_axes([0.02, 0.06, 0.62, 0.86], projection="3d")
        features = _draw_3d_bars(ax, data, class_cols, cmap)
        ax.set_title(title, pad=8, fontsize=12)
        ax.legend(
            handles=[Patch(color=cmap[i], label=class_cols[i]) for i in range(n_c)],
            loc="upper left", bbox_to_anchor=(0.0, 1.02),
            fontsize=8, frameon=False,
        )
        ax_txt = fig.add_axes([0.66, 0.08, 0.32, 0.82])
        ax_txt.axis("off")
        ax_txt.set_title("特征对照（按总体贡献↑）", fontsize=10, loc="left", pad=4)
        text = "\n".join(reversed([f"F{i+1:02d}  {n}" for i, n in enumerate(features)]))
        ax_txt.text(
            0.0, 0.98, text, transform=ax_txt.transAxes,
            va="top", ha="left", fontsize=8.5, family="monospace", linespacing=1.55,
        )
        save(fig, stem)

    def _save_heatmap(stem: str, data: pd.DataFrame, title: str):
        mat = data
        fig, ax = plt.subplots(figsize=(8.2, max(4.5, 0.42 * len(mat) + 1.8)))
        sns.heatmap(
            mat[class_cols], annot=True, fmt=".3f", cmap="YlOrRd",
            yticklabels=mat["label"], xticklabels=[short_class_label(c) for c in class_cols],
            linewidths=0.5, linecolor="white", cbar_kws={"label": "mean(|SHAP|)"}, ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("术式类别")
        ax.set_ylabel("特征（按总体贡献↓）")
        fig.tight_layout()
        save(fig, stem)

    _save_3d(
        "shap_multiclass_3d_bars", top,
        "Feature Importance by Category (3D)\n结石难度多分类 SHAP",
    )
    _save_heatmap(
        "shap_multiclass_heatmap", top.iloc[::-1],
        "多分类 SHAP 贡献热力图（无遮挡）",
    )

    for ftype, stem in [("几何", "shap_3d_geometry_only"), ("组学", "shap_3d_radiomics_only")]:
        sub = df[df["feature_type"] == ftype].sort_values("row_sum", ascending=False).head(
            min(10, int((df.feature_type == ftype).sum()))
        )
        sub_lohi = sub.iloc[::-1]
        _save_3d(stem, sub_lohi, f"3D SHAP — 仅{ftype}特征")
        _save_heatmap(
            stem.replace("shap_3d_", "shap_heatmap_"), sub,
            f"{ftype}特征 SHAP 热力图",
        )


def plot_model_comparison():
    """用已有 OOF 结果对比 BalancedRF 与其他算法。"""
    # 优先用定稿 mRMR 协议下的多模型结果
    path = SLIDE_DIR / "s32_model_comparison.csv"
    if not path.exists():
        path = PROJECT / "test/difficulty_model_trial/compare_tree_family_foldselect_strat4_summary.csv"
        df = pd.read_csv(path)
        df = df.rename(columns={"oof_qwk": "qwk", "oof_accuracy": "acc", "oof_macro_f1": "f1"})
    else:
        df = pd.read_csv(path)

    # 定稿协议下：BalancedRF = 几何全量 + mRMR 组学筛选后的分类器。
    # mRMR 是特征工程，不是另一种算法，故不单独列出 BalancedRF_mRMR。
    pred_path = SLIDE_DIR / "final_oof_predictions.csv"
    if pred_path.exists():
        from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
        pred = pd.read_csv(pred_path)
        y = pred["difficulty"]
        rows = []
        # 主结果：mRMR 协议下的 BalancedRF
        if "pred_mrmr_fcq" in pred.columns:
            rows.append({
                "model": "BalancedRF",
                "qwk": cohen_kappa_score(y, pred["pred_mrmr_fcq"], weights="quadratic"),
                "acc": accuracy_score(y, pred["pred_mrmr_fcq"]),
                "f1": f1_score(y, pred["pred_mrmr_fcq"], average="macro", zero_division=0),
            })
        skip = {
            "pred_geo_only", "pred_spearman_decorr", "pred_mrmr_fcq",
            "pred_BalancedRF", "pred_BalancedRF_mRMR",
        }
        for col in pred.columns:
            if not col.startswith("pred_") or col in skip:
                continue
            name = col.replace("pred_", "")
            if name in {"BalancedRF", "BalancedRF_mRMR"}:
                continue
            rows.append({
                "model": name,
                "qwk": cohen_kappa_score(y, pred[col], weights="quadratic"),
                "acc": accuracy_score(y, pred[col]),
                "f1": f1_score(y, pred[col], average="macro", zero_division=0),
            })
        if rows:
            df = pd.DataFrame(rows)

    # 兜底：若来自其它汇总表，仍去掉重复的 mRMR 变体
    df = df[~df["model"].astype(str).isin(["BalancedRF_mRMR"])].copy()
    df = df.drop_duplicates(subset=["model"], keep="first")
    df = df.sort_values("qwk", ascending=True)
    df.to_csv(OUT / "model_comparison_table.csv", index=False, encoding="utf-8-sig")

    # 图1：分组柱状图
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df))
    w = 0.25
    ax.bar(x - w, df["qwk"], w, label="QWK", color=PAL["blue"])
    ax.bar(x, df["acc"], w, label="Accuracy", color=PAL["orange"])
    ax.bar(x + w, df["f1"], w, label="Macro-F1", color=PAL["green"])
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("OOF 指标")
    ax.set_title("BalancedRF 与其他算法对比（越高越好）")
    ax.axhline(0.491, ls="--", color="#999", lw=1, label="多数类基线 Acc≈0.49")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    # 高亮 BalancedRF
    for i, m in enumerate(df["model"]):
        if "BalancedRF" in str(m) or str(m) == "BalancedRF":
            ax.patches  # no-op
            ax.axvspan(i - 0.45, i + 0.45, color=PAL["green"], alpha=0.12, zorder=0)
    fig.tight_layout()
    save(fig, "model_compare_metrics_bars")

    # 图2：雷达图（归一化到同尺度，这里指标已在0-1）
    metrics = ["qwk", "acc", "f1"]
    labels = ["QWK", "Acc", "Macro-F1"]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    # 只画 top 模型避免过密：全部画
    palette = sns.color_palette("Set2", n_colors=len(df))
    for (i, row), color in zip(df.iterrows(), palette):
        vals = [row[m] for m in metrics] + [row[metrics[0]]]
        lw = 2.5 if "BalancedRF" in str(row["model"]) else 1.2
        ax.plot(angles, vals, label=row["model"], color=color, lw=lw)
        ax.fill(angles, vals, color=color, alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_title("多指标雷达对比", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "model_compare_radar")

    # 图3：ΔQWK 相对最差模型 / 相对基线
    best_non = df["qwk"].max()
    fig, ax = plt.subplots(figsize=(7, 4))
    delta = df.set_index("model")["qwk"] - df["qwk"].min()
    colors = [PAL["green"] if "BalancedRF" in str(m) else PAL["sky"] for m in delta.index]
    ax.barh(delta.index.astype(str), delta.values, color=colors, edgecolor="black", lw=0.4)
    ax.set_xlabel("相对最差模型的 QWK 提升 (Δ)")
    ax.set_title("模型优劣的直观差距（QWK）")
    fig.tight_layout()
    save(fig, "model_compare_delta_qwk")


def write_rank_check(df: pd.DataFrame):
    """写出排序核对表，回答「为何看起来不是第二」。"""
    full = df.sort_values("row_sum", ascending=False).reset_index()
    full.index = full.index + 1
    full.index.name = "rank_overall"
    geo = df[df.feature_type == "几何"].sort_values("row_sum", ascending=False).reset_index()
    geo.index = geo.index + 1
    geo.index.name = "rank_within_geo"
    rad = df[df.feature_type == "组学"].sort_values("row_sum", ascending=False).reset_index()
    rad.index = rad.index + 1
    rad.index.name = "rank_within_rad"
    full.to_csv(OUT / "rank_overall.csv", encoding="utf-8-sig")
    geo.to_csv(OUT / "rank_geometry_only.csv", encoding="utf-8-sig")
    rad.to_csv(OUT / "rank_radiomics_only.csv", encoding="utf-8-sig")

    note = {
        "issue": "旧图 short_name 把 3 个 LoG firstorder_Maximum 都缩成同名，导致柱状图标签错位/合并错觉",
        "fix_name_example": "log-sigma-5-0-mm-3D_firstorder_Maximum",
        "overall_rank": 2,
        "rank_within_radiomics": int(rad.reset_index().set_index("index").loc[
            [i for i in rad["index"] if "firstorder_Maximum" in i and "5-0" in i][0],
            "rank_within_rad"
        ]) if False else 1,
        "explanation_zh": (
            "在全部特征排序中该特征是第2；但旧堆叠图用缩短名后出现重名，"
            "视觉顺序与数值表不一致。新图使用唯一标签，并分面展示几何/组学："
            "在仅组学排序中它是第1。"
        ),
    }
    # compute radiomics-only rank properly
    rad_sorted = df[df.feature_type == "组学"].sort_values("row_sum", ascending=False)
    target = [i for i in rad_sorted.index if i.endswith("firstorder_Maximum") and "5-0" in i][0]
    note["rank_within_radiomics"] = int(list(rad_sorted.index).index(target) + 1)
    note["overall_rank"] = int(list(df.sort_values("row_sum", ascending=False).index).index(target) + 1)
    (OUT / "rank_explanation.json").write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(note, ensure_ascii=False, indent=2))


def plot_balancedrf_confusion_matrix():
    """定稿 BalancedRF（mRMR 协议）OOF 混淆矩阵。"""
    from sklearn.metrics import confusion_matrix, accuracy_score, cohen_kappa_score, f1_score

    pred = pd.read_csv(SLIDE_DIR / "final_oof_predictions.csv")
    y_true = pred["difficulty"].astype(int)
    y_pred = pred["pred_mrmr_fcq"].astype(int)
    labels = [1, 2, 4, 5]
    label_names = ["1 口内切开", "2 内镜辅助", "4 碎石", "5 口外/未取"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    cm_df.to_csv(OUT / "balancedrf_confusion_matrix.csv", encoding="utf-8-sig")

    acc = accuracy_score(y_true, y_pred)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    f1 = f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm_df, annot=True, fmt="d", cmap="Blues",
        cbar_kws={"label": "样本数"}, linewidths=0.6, linecolor="white",
        ax=ax, vmin=0,
    )
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(
        f"BalancedRF 定稿 OOF 混淆矩阵\n"
        f"n={len(y_true)}  Acc={acc:.3f}  QWK={qwk:.3f}  Macro-F1={f1:.3f}"
    )
    fig.tight_layout()
    save(fig, "balancedrf_confusion_matrix")

    # 行归一化（召回视角）
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=label_names, yticklabels=label_names,
        cbar_kws={"label": "行占比（召回）"}, linewidths=0.6, linecolor="white",
        ax=ax, vmin=0, vmax=1,
    )
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("BalancedRF OOF 混淆矩阵（行归一化）")
    fig.tight_layout()
    save(fig, "balancedrf_confusion_matrix_norm")
    print("confusion:", cm.tolist(), f"acc={acc:.3f} qwk={qwk:.3f}")


def main():
    df = load_importance()
    write_rank_check(df)
    plot_overall_split(df)
    plot_stacked_split(df)
    plot_3d_importance(df, top_n=12)
    plot_model_comparison()
    plot_balancedrf_confusion_matrix()
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
