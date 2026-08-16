# -*- coding: utf-8 -*-
"""重算上游指标 + 生成医学汇报配图（难度模型 PPT 用）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

PROJECT = Path(r"C:\Users\Junbo\PycharmProjects\nnUNet")
OUT = PROJECT / "test" / "difficulty_model_trial" / "ppt_assets"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    }
)
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "skyblue": "#56B4E9",
    "purple": "#CC79A7",
    "grey": "#999999",
    "black": "#000000",
}


def save(fig, stem: str):
    fig.savefig(OUT / f"{stem}.png", dpi=400)
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)


def recompute_upstream_metrics() -> dict:
    # Dice
    summary = json.loads(
        (
            PROJECT
            / "nnUNet_results/Dataset001_XXY/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/validation/summary.json"
        ).read_text(encoding="utf-8")
    )
    dice_rows = []
    for case in summary["metric_per_case"]:
        m = case["metrics"]
        cid = Path(case["prediction_file"]).stem
        dice_rows.append(
            {
                "case_id": cid,
                "Dice_stone": float(m["1"]["Dice"]),
                "Dice_gland": float(m["2"]["Dice"]),
            }
        )
    dice_df = pd.DataFrame(dice_rows)
    dice_df.to_csv(OUT / "dice_per_case.csv", index=False, encoding="utf-8-sig")

    # Landmark (strategy2 official eval CSV; exclude SUMMARY rows)
    lm_path = Path(
        r"C:\Users\Junbo\PycharmProjects\Medical-Detection3d-Toolkit\detection3d\saves\results\val_strategy2_eval.csv"
    )
    lm = pd.read_csv(lm_path)
    lm = lm[~lm["case_id"].astype(str).str.startswith("SUMMARY")].copy()
    lm.to_csv(OUT / "landmark_val_strategy2_cases.csv", index=False, encoding="utf-8-sig")

    metrics = {
        "segmentation": {
            "source": "nnUNet fold_0 validation/summary.json",
            "n_val_cases": int(len(dice_df)),
            "Dice_stone_mean": float(dice_df["Dice_stone"].mean()),
            "Dice_stone_std": float(dice_df["Dice_stone"].std(ddof=1)),
            "Dice_stone_median": float(dice_df["Dice_stone"].median()),
            "Dice_gland_mean": float(dice_df["Dice_gland"].mean()),
            "Dice_gland_std": float(dice_df["Dice_gland"].std(ddof=1)),
            "Dice_gland_median": float(dice_df["Dice_gland"].median()),
            "official_mean_label1": float(summary["mean"]["1"]["Dice"]),
            "official_mean_label2": float(summary["mean"]["2"]["Dice"]),
        },
        "landmark": {
            "source": str(lm_path),
            "strategy": "peak_cc_centroid (strategy2)",
            "labels": {
                "A": "左下颌角",
                "B": "右下颌角",
                "C": "颏点",
            },
            "n_val_cases": int(len(lm)),
            "err_A_mm_mean": float(lm["err_A_mm"].mean()),
            "err_A_mm_median": float(lm["err_A_mm"].median()),
            "err_A_mm_std": float(lm["err_A_mm"].std(ddof=1)),
            "err_B_mm_mean": float(lm["err_B_mm"].mean()),
            "err_B_mm_median": float(lm["err_B_mm"].median()),
            "err_B_mm_std": float(lm["err_B_mm"].std(ddof=1)),
            "err_C_mm_mean": float(lm["err_C_mm"].mean()),
            "err_C_mm_median": float(lm["err_C_mm"].median()),
            "err_C_mm_std": float(lm["err_C_mm"].std(ddof=1)),
            "genial_spine": "待补（尚未纳入本验证集系统评估）",
        },
    }
    (OUT / "upstream_metrics_recomputed.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics, dice_df, lm


def fig_dice(dice_df: pd.DataFrame, metrics: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    data = [dice_df["Dice_stone"], dice_df["Dice_gland"]]
    labels = ["结石 (label=1)", "腺体 (label=2)"]
    colors = [PALETTE["vermillion"], PALETTE["green"]]
    bp = axes[0].boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for i, series in enumerate(data, start=1):
        axes[0].scatter(
            np.full(len(series), i) + np.random.default_rng(0).normal(0, 0.04, len(series)),
            series,
            s=28,
            color=PALETTE["black"],
            alpha=0.65,
            zorder=3,
        )
    axes[0].set_ylim(0.4, 1.02)
    axes[0].set_ylabel("Dice")
    axes[0].set_title(f"验证集逐例 Dice（n={len(dice_df)}）")

    means = [
        metrics["segmentation"]["Dice_stone_mean"],
        metrics["segmentation"]["Dice_gland_mean"],
    ]
    stds = [
        metrics["segmentation"]["Dice_stone_std"],
        metrics["segmentation"]["Dice_gland_std"],
    ]
    axes[1].bar(
        labels,
        means,
        yerr=stds,
        color=colors,
        alpha=0.8,
        capsize=4,
        edgecolor="black",
        linewidth=0.6,
    )
    for i, (m, s) in enumerate(zip(means, stds)):
        axes[1].text(i, m + s + 0.02, f"{m:.3f}±{s:.3f}", ha="center", fontsize=9)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("Dice（均值±SD）")
    axes[1].set_title("类别平均 Dice")
    fig.tight_layout()
    save(fig, "fig_dice_validation")


def fig_landmark(lm: pd.DataFrame, metrics: dict):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    names = ["左下颌角 (A)", "右下颌角 (B)", "颏点 (C)"]
    cols = ["err_A_mm", "err_B_mm", "err_C_mm"]
    means = [
        metrics["landmark"]["err_A_mm_mean"],
        metrics["landmark"]["err_B_mm_mean"],
        metrics["landmark"]["err_C_mm_mean"],
    ]
    stds = [
        metrics["landmark"]["err_A_mm_std"],
        metrics["landmark"]["err_B_mm_std"],
        metrics["landmark"]["err_C_mm_std"],
    ]
    x = np.arange(3)
    ax.bar(x, means, yerr=stds, color=[PALETTE["blue"], PALETTE["skyblue"], PALETTE["orange"]],
           alpha=0.85, capsize=4, edgecolor="black", linewidth=0.6, width=0.65)
    for i, c in enumerate(cols):
        ax.scatter(np.full(len(lm), i) + np.random.default_rng(1).normal(0, 0.05, len(lm)),
                   lm[c], s=36, color=PALETTE["black"], zorder=3, alpha=0.75)
        ax.text(i, means[i] + stds[i] + 0.25, f"{means[i]:.2f} mm", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("欧氏误差 (mm)")
    ax.set_title(f"Landmark 验证集误差（strategy2，n={len(lm)}）")
    ax.set_ylim(0, max(lm[cols].max().max(), max(means) + max(stds)) + 1.2)
    fig.tight_layout()
    save(fig, "fig_landmark_errors")


def fig_label_dist():
    scores = {}
    for line in (PROJECT / "asset" / "难度评分").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            p = line.split()
            scores[p[0]] = int(p[1])
    df = pd.read_csv(OUT.parent / "single_stone_with_difficulty.csv")
    df["difficulty"] = df["case_id"].astype(str).map(scores)
    vc = df["difficulty"].value_counts().sort_index()
    labels = {
        1: "1 直接口内切开",
        2: "2 内镜辅助口内切口",
        3: "3 内镜+网篮",
        4: "4 碎石",
        5: "5 口外/未取出",
    }
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    xs = list(vc.index)
    ys = [int(vc[i]) for i in xs]
    bars = ax.bar([labels.get(i, str(i)) for i in xs], ys, color=PALETTE["blue"], alpha=0.85,
                  edgecolor="black", linewidth=0.6)
    for b, y in zip(bars, ys):
        ax.text(b.get_x() + b.get_width() / 2, y + 0.3, str(y), ha="center", fontsize=10)
    ax.set_ylabel("例数")
    ax.set_title(f"入模队列术式标签分布（单结石有难度分，n={len(df)}）")
    ax.set_ylim(0, max(ys) + 4)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    save(fig, "fig_label_distribution")


def fig_model_compare():
    s = pd.read_csv(OUT.parent / "compare_tree_family_foldselect_strat4_summary.csv")
    s = s.sort_values("oof_qwk", ascending=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    y = np.arange(len(s))
    ax.barh(y - 0.18, s["oof_qwk"], height=0.35, color=PALETTE["blue"], label="OOF QWK", alpha=0.9)
    ax.barh(y + 0.18, s["oof_accuracy"], height=0.35, color=PALETTE["orange"], label="OOF Acc", alpha=0.9)
    ax.axvline(0.4906, color=PALETTE["grey"], ls="--", lw=1, label="多数类基线 Acc≈0.491")
    ax.set_yticks(y)
    ax.set_yticklabels(s["model"])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("指标值")
    ax.set_title("模型比较（几何+折内组学，分层4折 OOF）")
    ax.legend(frameon=False, loc="lower right")
    for i, row in enumerate(s.itertuples()):
        ax.text(row.oof_qwk + 0.01, i - 0.18, f"{row.oof_qwk:.3f}", va="center", fontsize=8)
        ax.text(row.oof_accuracy + 0.01, i + 0.18, f"{row.oof_accuracy:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_model_comparison")


def fig_selection_compare():
    s = pd.read_csv(OUT.parent / "compare_rad_select_mrmr_lasso_strat4_summary.csv")
    s = s.sort_values("oof_qwk", ascending=True)
    name_map = {
        "spearman_decorr": "Spearman+去相关（现方案）",
        "spearman_lasso": "Spearman→去相关→LASSO",
        "lasso": "LASSO",
        "mrmr": "mRMR",
        "spearman_mrmr": "Spearman→去相关→mRMR",
    }
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    y = np.arange(len(s))
    colors = [PALETTE["green"] if m == "spearman_decorr" else PALETTE["blue"] for m in s["method"]]
    ax.barh(y, s["oof_qwk"], color=colors, alpha=0.9, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([name_map.get(m, m) for m in s["method"]])
    ax.set_xlabel("OOF QWK")
    ax.set_xlim(0, 0.85)
    ax.set_title("折内组学筛选策略对照（固定 BalancedRF）")
    for i, row in enumerate(s.itertuples()):
        ax.text(row.oof_qwk + 0.01, i, f"{row.oof_qwk:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_feature_selection_compare")


def fig_confusion():
    pred = pd.read_csv(OUT.parent / "compare_tree_family_foldselect_strat4_oof_predictions.csv")
    y_true = pred["difficulty"].to_numpy()
    y_pred = pred["pred_BalancedRF"].to_numpy()
    labels = [1, 2, 4, 5]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[f"预测{i}" for i in labels],
        yticklabels=[f"真实{i}" for i in labels],
        ax=ax,
        cbar_kws={"label": "例数"},
        linewidths=0.5,
        linecolor="white",
    )
    ax.set_title("主模型 OOF 混淆矩阵\nBalancedRF + 几何 + 折内组学")
    fig.tight_layout()
    save(fig, "fig_confusion_balancedrf")


def fig_recall():
    s = pd.read_csv(OUT.parent / "compare_tree_family_foldselect_strat4_summary.csv")
    row = s[s["model"] == "BalancedRF"].iloc[0]
    labs = ["1", "2", "4", "5"]
    vals = [row[f"recall_{i}"] for i in labs]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bars = ax.bar(labs, vals, color=PALETTE["blue"], alpha=0.85, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center")
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("术式类别")
    ax.set_ylabel("召回率 (Recall)")
    ax.set_title("主模型各类召回率（OOF）")
    fig.tight_layout()
    save(fig, "fig_class_recall")


def fig_geo_vs_georad():
    s = pd.read_csv(OUT.parent / "ppt_geo_vs_georad_summary.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    modes = s["mode"].tolist()
    x = np.arange(len(modes))
    w = 0.22
    metrics = [("qwk", "QWK"), ("acc", "Acc"), ("f1", "Macro-F1")]
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"]]
    for i, (k, lab) in enumerate(metrics):
        ax.bar(x + (i - 1) * w, s[k], width=w, label=lab, color=colors[i], alpha=0.9,
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["仅几何", "几何+折内组学"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("OOF 指标")
    ax.set_title("消融：仅几何 vs 几何+组学（BalancedRF）")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    save(fig, "fig_geo_vs_georad")


def fig_fold_stability():
    f = pd.read_csv(OUT.parent / "compare_tree_family_foldselect_strat4_fold_metrics.csv")
    f = f[f["model"] == "BalancedRF"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(f["fold"], f["val_qwk"], "o-", color=PALETTE["blue"], label="QWK")
    ax.plot(f["fold"], f["val_accuracy"], "s--", color=PALETTE["orange"], label="Acc")
    ax.set_xticks(f["fold"])
    ax.set_xlabel("折次")
    ax.set_ylabel("验证集指标")
    ax.set_ylim(0, 1.05)
    ax.set_title("主模型折间稳定性（BalancedRF）")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_fold_stability")


def main():
    metrics, dice_df, lm = recompute_upstream_metrics()
    fig_dice(dice_df, metrics)
    fig_landmark(lm, metrics)
    fig_label_dist()
    fig_model_compare()
    fig_selection_compare()
    fig_confusion()
    fig_recall()
    fig_geo_vs_georad()
    fig_fold_stability()
    print("assets ->", OUT)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
