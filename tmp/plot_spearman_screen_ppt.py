# -*- coding: utf-8 -*-
"""PPT figure: Spearman |ρ| ranking (top 100) with p-value volcano as companion."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

OUT = Path(r"C:\Users\Junbo\Desktop\0830 ppt图片")
DATA = Path(r"C:\Users\Junbo\PycharmProjects\nnUNet\test\difficulty_model_trial\ppt_data")
CSV = DATA / "Spearman_FDR_组学全表.csv"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREY = "#9AA3AB"
INK = "#1F2A33"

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
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3)


def main() -> None:
    tab = pd.read_csv(CSV)
    tab = tab.sort_values("abs_rho", ascending=False).reset_index(drop=True)
    n = len(tab)
    ranks = np.arange(1, n + 1)
    rho_cut = float(tab.loc[99, "abs_rho"])
    p_cut = float(tab.loc[99, "p"])
    keep = tab.index < 100

    # --- single-panel rank plot (主配图) ---
    fig, ax = plt.subplots(figsize=(10.2, 5.4), facecolor="white")
    ax.fill_between(ranks[:100], tab["abs_rho"].iloc[:100], color=ORANGE, alpha=0.22, linewidth=0)
    ax.plot(ranks, tab["abs_rho"], color=BLUE, lw=2.0, zorder=3)
    ax.axvline(100, color=ORANGE, ls="--", lw=1.4)
    ax.axhline(rho_cut, color=ORANGE, ls=":", lw=1.0, alpha=0.85)
    ax.scatter([100], [rho_cut], s=42, color=ORANGE, zorder=4, edgecolors="white", linewidths=0.6)
    ax.annotate(
        f"top 100\n|ρ| = {rho_cut:.2f}",
        xy=(100, rho_cut),
        xytext=(220, rho_cut + 0.07),
        fontsize=11,
        color=ORANGE,
        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.1),
    )
    ax.set_xlim(1, n)
    ax.set_ylim(0, 0.46)
    ax.set_xlabel("组学特征秩次（按 |ρ| 降序）")
    ax.set_ylabel("斯皮尔曼 |ρ|")
    ax.set_title("折内初筛：按与术式难度的斯皮尔曼 |ρ| 保留前 100 个", pad=10)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "Spearman筛选.png", facecolor="white")
    plt.close(fig)

    # --- 16:9 two-panel (秩次 + p 火山图) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.6), facecolor="white")

    ax = axes[0]
    ax.fill_between(ranks[:100], tab["abs_rho"].iloc[:100], color=ORANGE, alpha=0.22, linewidth=0)
    ax.plot(ranks, tab["abs_rho"], color=BLUE, lw=2.0, zorder=3)
    ax.axvline(100, color=ORANGE, ls="--", lw=1.3)
    ax.scatter([100], [rho_cut], s=40, color=ORANGE, zorder=4, edgecolors="white", linewidths=0.6)
    ax.text(115, rho_cut + 0.025, f"top 100　|ρ| = {rho_cut:.2f}", fontsize=10, color=ORANGE)
    ax.set_xlim(1, n)
    ax.set_ylim(0, 0.46)
    ax.set_xlabel("组学特征秩次（按 |ρ| 降序）")
    ax.set_ylabel("斯皮尔曼 |ρ|")
    ax.set_title("A  按 |ρ| 排序保留前 100", pad=8)
    style(ax)

    ax = axes[1]
    logp = -np.log10(np.clip(tab["p"].to_numpy(), 1e-12, 1))
    ax.scatter(tab.loc[~keep, "rho"], logp[~keep], s=12, c=GREY, alpha=0.45, linewidths=0, zorder=2)
    ax.scatter(tab.loc[keep, "rho"], logp[keep], s=22, c=ORANGE, alpha=0.9, linewidths=0, zorder=3)
    ax.axvline(0, color="#CCCCCC", lw=0.8)
    ax.set_xlabel("斯皮尔曼 ρ")
    ax.set_ylabel(r"$-\log_{10}(p)$")
    ax.set_title("B  对应的相关显著性", pad=8)
    style(ax)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markersize=7, label="进入 top 100"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=GREY, markersize=7, label="未进入"),
        ],
        frameon=False, loc="upper right", fontsize=9,
    )

    fig.suptitle(
        f"斯皮尔曼等级相关初筛　n = 60　组学 1 316 维　门槛 |ρ| = {rho_cut:.2f}（对应 p = {p_cut:.3f}）",
        fontsize=13, color=INK, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT / "Spearman筛选_双联.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"n={n}  |rho|_100={rho_cut:.4f}  p_100={p_cut:.4f}")
    print("wrote", OUT / "Spearman筛选.png")


if __name__ == "__main__":
    main()
