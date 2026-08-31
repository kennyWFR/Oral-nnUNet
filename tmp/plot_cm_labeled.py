# -*- coding: utf-8 -*-
"""Redraw exp_fix_45 4-class OOF confusion matrices with Chinese class labels."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

PROJECT = Path(r"C:\Users\Junbo\PycharmProjects\nnUNet")
OOF = PROJECT / "test" / "difficulty_model_trial" / "exp_fix_45" / "best_4class_oof.csv"
EXP_DIR = PROJECT / "test" / "difficulty_model_trial" / "exp_fix_45"
PPT_DIR = Path(r"C:\Users\Junbo\Desktop\0830 ppt图片")
OUT_DIRS = [EXP_DIR, PPT_DIR]

LABELS = [1, 2, 4, 5]
LABEL_NAMES = ["1 口内切开", "2 内镜辅助", "3 钬激光碎石", "4 口外切开法"]
TICK_NAMES = ["1 口内切开", "2 内镜辅助", "3 钬激光\n碎石", "4 口外\n切开法"]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "figure.dpi": 150,
    "font.size": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def save(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    if stem.parent.resolve() != PPT_DIR.resolve():
        fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def style_axes(ax) -> None:
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.tick_params(axis="x", labelrotation=0, length=0)
    ax.tick_params(axis="y", length=0)
    ax.set_xticklabels(TICK_NAMES)
    ax.set_yticklabels(TICK_NAMES)


def plot_counts(cm: np.ndarray, stem: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=TICK_NAMES,
        yticklabels=TICK_NAMES,
        cbar_kws={"label": "样本数"},
        linewidths=0.8,
        linecolor="white",
        ax=ax,
        vmin=0,
        annot_kws={"size": 12},
    )
    style_axes(ax)
    fig.tight_layout()
    save(fig, stem)


def plot_recall(cm_norm: np.ndarray, stem: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=TICK_NAMES,
        yticklabels=TICK_NAMES,
        cbar_kws={"label": "行占比 (召回)"},
        linewidths=0.8,
        linecolor="white",
        ax=ax,
        vmin=0,
        vmax=1,
        annot_kws={"size": 12},
    )
    style_axes(ax)
    fig.tight_layout()
    save(fig, stem)


def plot_combined(cm: np.ndarray, cm_norm: np.ndarray, stem: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=TICK_NAMES,
        yticklabels=TICK_NAMES,
        cbar_kws={"label": "样本数"},
        linewidths=0.8,
        linecolor="white",
        ax=axes[0],
        vmin=0,
        annot_kws={"size": 11},
    )
    style_axes(axes[0])
    axes[0].set_title("A  样本数", loc="left", fontsize=11)

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=TICK_NAMES,
        yticklabels=TICK_NAMES,
        cbar_kws={"label": "行占比 (召回)"},
        linewidths=0.8,
        linecolor="white",
        ax=axes[1],
        vmin=0,
        vmax=1,
        annot_kws={"size": 11},
    )
    style_axes(axes[1])
    axes[1].set_title("B  行占比 (召回)", loc="left", fontsize=11)
    fig.tight_layout()
    save(fig, stem)


def plot_count_and_ratio_cells(cm: np.ndarray, cm_norm: np.ndarray, stem: Path) -> None:
    annot = np.empty(cm.shape, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{int(cm[i, j])}\n({cm_norm[i, j]:.2f})"
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=TICK_NAMES,
        yticklabels=TICK_NAMES,
        cbar_kws={"label": "行占比 (召回)"},
        linewidths=0.8,
        linecolor="white",
        ax=ax,
        vmin=0,
        vmax=1,
        annot_kws={"size": 10},
    )
    style_axes(ax)
    fig.tight_layout()
    save(fig, stem)


def main() -> None:
    pred = pd.read_csv(OOF)
    y_true = pred["y_true"].astype(int)
    y_pred = pred["y_pred"].astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)

    cm_df = pd.DataFrame(cm, index=LABEL_NAMES, columns=LABEL_NAMES)
    norm_df = pd.DataFrame(cm_norm, index=LABEL_NAMES, columns=LABEL_NAMES).round(4)
    f1 = f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")

    for out in OUT_DIRS:
        out.mkdir(parents=True, exist_ok=True)
        if out.resolve() != PPT_DIR.resolve():
            cm_df.to_csv(out / "best_4class_confusion_counts_labeled.csv", encoding="utf-8-sig")
            norm_df.to_csv(out / "best_4class_confusion_recall.csv", encoding="utf-8-sig")
        plot_counts(cm, out / "best_4class_confusion")
        plot_recall(cm_norm, out / "best_4class_confusion_recall")
        plot_combined(cm, cm_norm, out / "best_4class_confusion_panel")
        plot_count_and_ratio_cells(cm, cm_norm, out / "best_4class_confusion_count_ratio")
        plot_counts(cm, out / "混淆矩阵_样本数")
        plot_recall(cm_norm, out / "混淆矩阵_行占比召回")

    print("cm =", cm.tolist())
    print("recall =", np.round(cm_norm, 2).tolist())
    print(f"n={len(y_true)}  Macro-F1={f1:.3f}  QWK={qwk:.3f}")
    print("labels", LABEL_NAMES)


if __name__ == "__main__":
    main()
