# -*- coding: utf-8 -*-
"""Train geo / rad / geo+rad models on n=60 and export PPT tables + bar charts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_feature_mode_model_sweep as base

PROJECT = base.PROJECT
OUT = Path(r"C:\Users\Junbo\Desktop\0830 ppt图片")
DATA = PROJECT / "test" / "difficulty_model_trial" / "ppt_data"
LABELS = [1, 2, 4, 5]
EXPERIMENTS = [
    ("geo_only", "仅几何特征"),
    ("rad_only", "仅组学特征"),
    ("geo_rad", "几何特征+组学特征"),
]
COMPARE_LABELS = [
    ("仅几何特征", "仅几何特征"),
    ("仅组学特征", "仅影像组学特征"),
    ("几何特征+组学特征", "几何+组学混合特征"),
]
HEADER = "#7EB6D9"
ROW_TRAIN = "#EEF4F8"
ROW_TEST = "#FFFFFF"
EDGE = "#C5D0DC"
INK = "#1B2A3A"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
})


def save(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    plt.close(fig)


def plot_table(df_train: pd.DataFrame, df_test: pd.DataFrame, stem: Path) -> None:
    ordered = []
    for m in base.MODELS:
        for src, group in ((df_train, "训练集"), (df_test, "测试集")):
            r = src.set_index("模型").loc[m]
            ordered.append([m] + [float(r[k]) for k in base.METRIC_ORDER] + [group])
    col_labels = ["模型名称"] + base.METRIC_ORDER + ["组别"]
    cell = [[r[0]] + [f"{v:.3f}" for v in r[1:5]] + [r[5]] for r in ordered]

    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    ax.axis("off")
    table = ax.table(cellText=cell, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.05, 1.42)
    col_w = [0.20, 0.15, 0.15, 0.15, 0.15, 0.20]
    f1_col = 1 + base.METRIC_ORDER.index("Macro-F1")
    for (row, col), cell_obj in table.get_celld().items():
        cell_obj.set_width(col_w[col])
        cell_obj.set_edgecolor(EDGE)
        cell_obj.set_linewidth(0.6)
        cell_obj.PAD = 0.04
        if row == 0:
            cell_obj.set_facecolor(HEADER)
            cell_obj.set_text_props(weight="bold", color="white")
        else:
            cell_obj.set_facecolor(ROW_TRAIN if cell[row - 1][5] == "训练集" else ROW_TEST)
            cell_obj.set_text_props(color=INK)
            if col == f1_col:
                cell_obj.set_text_props(weight="bold", color=INK)
    save(fig, stem)


def plot_mode_compare(summary: pd.DataFrame, stem: Path) -> None:
    brf = summary[summary["模型"] == "BalancedRF"]
    rows = []
    for group in ("训练集", "测试集"):
        for csv_name, show_name in COMPARE_LABELS:
            r = brf[(brf["实验"] == csv_name) & (brf["组别"] == group)].iloc[0]
            rows.append([show_name] + [float(r[k]) for k in base.METRIC_ORDER] + [group])
    col_labels = ["模型"] + base.METRIC_ORDER + ["组别"]
    cell = [[r[0]] + [f"{v:.3f}" for v in r[1:5]] + [r[5]] for r in rows]

    fig, ax = plt.subplots(figsize=(8.8, 2.6))
    ax.axis("off")
    table = ax.table(cellText=cell, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.05, 1.55)
    col_w = [0.20, 0.15, 0.15, 0.15, 0.15, 0.20]
    f1_col = 1 + base.METRIC_ORDER.index("Macro-F1")
    for (row, col), cell_obj in table.get_celld().items():
        cell_obj.set_width(col_w[col])
        cell_obj.set_edgecolor(EDGE)
        cell_obj.set_linewidth(0.6)
        cell_obj.PAD = 0.04
        if row == 0:
            cell_obj.set_facecolor(HEADER)
            cell_obj.set_text_props(weight="bold", color="white")
        else:
            cell_obj.set_facecolor(ROW_TRAIN if cell[row - 1][5] == "训练集" else ROW_TEST)
            cell_obj.set_text_props(color=INK)
            if col == f1_col:
                cell_obj.set_text_props(weight="bold", color=INK)
    save(fig, stem)


def plot_bar(df_test: pd.DataFrame, stem: Path) -> None:
    models = base.MODELS
    x = np.arange(len(models), dtype=float)
    n_m = len(base.METRIC_ORDER)
    width = 0.18
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    te = df_test.set_index("模型").loc[models]
    for i, metric in enumerate(base.METRIC_ORDER):
        offset = (i - (n_m - 1) / 2) * width
        ax.bar(
            x + offset,
            te[metric].to_numpy(),
            width,
            label=metric,
            color=base.BAR_COLORS[metric],
            zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("OOF 指标", fontsize=10)
    leg = ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8, borderaxespad=0.2)
    for txt in leg.get_texts():
        txt.set_fontweight("bold" if txt.get_text() == "Macro-F1" else "normal")
    ax.yaxis.grid(True, ls=":", color="#B0B7C0", alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    save(fig, stem)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_模型识别单结石"
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    df = df[df["difficulty"].isin(LABELS)].reset_index(drop=True)
    y = df["difficulty"].to_numpy()
    present = np.sort(np.unique(y))
    class_to_idx = {int(c): i for i, c in enumerate(present)}
    idx_to_class = {i: int(c) for c, i in class_to_idx.items()}
    n_splits, split_note = base.choose_n_splits(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=base.RANDOM_STATE)
    print(f"n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))} {split_note}", flush=True)

    all_rows = []
    for mode, title in EXPERIMENTS:
        print(f"== {mode} {title} ==", flush=True)
        df_tr, df_te, _oof, _sel = base.run_experiment(
            mode, df, geo_cols, rad_cols, y, skf, class_to_idx, idx_to_class
        )
        plot_table(df_tr, df_te, OUT / f"指标表_{title}")
        plot_bar(df_te, OUT / f"指标柱状_{title}")
        a = df_tr.copy(); a["组别"] = "训练集"; a["实验"] = title
        b = df_te.copy(); b["组别"] = "测试集"; b["实验"] = title
        all_rows.append(pd.concat([a, b], ignore_index=True))

    DATA.mkdir(parents=True, exist_ok=True)
    summary = pd.concat(all_rows, ignore_index=True)[["实验", "模型", "组别"] + base.METRIC_ORDER]
    summary.to_csv(DATA / "三特征模式_模型指标.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    meta = {
        "n": int(len(df)),
        "dist": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "n_splits": n_splits,
        "split_note": split_note,
        "cohort": "模型识别单结石，去掉难度3",
        "train_row": "各折训练集预测的指标均值",
        "test_row": "pooled OOF",
        "radiomics_select": "fold-internal Spearman top100 → mRMR-FCQ k=12",
    }
    (DATA / "三特征模式_模型指标_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_mode_compare(summary, OUT / "指标表_三特征方案对比")
    print(summary.to_string(index=False))
    print("wrote", OUT)


def redraw_from_csv() -> None:
    csv_path = DATA / "三特征模式_模型指标.csv"
    summary = pd.read_csv(csv_path)
    for _mode, title in EXPERIMENTS:
        sub = summary[summary["实验"] == title]
        df_tr = sub[sub["组别"] == "训练集"][["模型"] + base.METRIC_ORDER].copy()
        df_te = sub[sub["组别"] == "测试集"][["模型"] + base.METRIC_ORDER].copy()
        plot_table(df_tr, df_te, OUT / f"指标表_{title}")
        plot_bar(df_te, OUT / f"指标柱状_{title}")
    plot_mode_compare(summary, OUT / "指标表_三特征方案对比")
    print("redrawn", OUT)


if __name__ == "__main__":
    if "--plots-only" in sys.argv:
        redraw_from_csv()
    else:
        main()
