# -*- coding: utf-8 -*-
"""Architecture diagrams for BalancedRF and HistGBDT, following published algorithms only."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, FancyBboxPatch as Box
from matplotlib.patches import Circle

OUT = Path(r"C:\Users\Junbo\Desktop\0830 ppt图片")
INK = "#1F2A33"
BLUE = "#1E5F8A"
ORANGE = "#C47B17"
GREEN = "#2E7D4F"
GREY = "#5A6570"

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
})


def box(ax, xy, w, h, text, fc="#F4F7FA", ec="#4A5A68", fs=8.5, fw="normal", tc=INK):
    p = FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.04",
        facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=2,
    )
    ax.add_patch(p)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=fw, color=tc, zorder=3, wrap=True)
    return p


def arrow(ax, x0, y0, x1, y1, color=INK):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.25,
                        mutation_scale=10, shrinkA=0, shrinkB=0),
        zorder=1,
    )


def mini_tree(ax, cx, cy, s=0.11, root="#1E5F8A", leaf="#7EB6D9"):
    ax.add_patch(Circle((cx, cy + 0.9 * s), 0.28 * s, facecolor=root, edgecolor="none", zorder=4))
    ax.plot([cx, cx - 0.55 * s], [cy + 0.65 * s, cy + 0.15 * s], color="#C0392B", lw=1.2, zorder=3)
    ax.plot([cx, cx + 0.55 * s], [cy + 0.65 * s, cy + 0.15 * s], color="#C0392B", lw=1.2, zorder=3)
    ax.add_patch(Circle((cx - 0.55 * s, cy), 0.24 * s, facecolor=leaf, edgecolor="none", zorder=4))
    ax.add_patch(Circle((cx + 0.55 * s, cy), 0.24 * s, facecolor=leaf, edgecolor="none", zorder=4))


def save(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig_balanced_rf() -> None:
    """Chen, Liaw, Breiman 2004, UC Berkeley TR 666, §2.2 algorithm."""
    fig, ax = plt.subplots(figsize=(13.4, 6.6), facecolor="white")
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ax.set_title("Balanced Random Forest 架构", fontsize=16, fontweight="bold", color=INK, pad=8)
    ax.text(
        6.7, 6.22,
        "依据 Chen, Liaw, Breiman. Using Random Forest to Learn Imbalanced Data. "
        "UC Berkeley Tech Report 666, 2004, §2.2",
        ha="center", fontsize=8.2, color=GREY,
    )

    box(ax, (0.25, 2.55), 2.15, 1.55,
        "训练数据\n类别不平衡\n（本课题 26/17/10/7）",
        fc="#E8F1F8", ec=BLUE, fs=8.5, fw="bold")

    box(ax, (2.85, 4.55), 2.55, 1.15,
        "① 从少数类做 bootstrap\n再从多数类有放回抽取\n同样例数",
        fc="#FFF4E0", ec=ORANGE, fs=8)
    box(ax, (2.85, 2.75), 2.55, 1.15,
        "①′ 第 t 棵树的\n平衡自助样本",
        fc="#FFF4E0", ec=ORANGE, fs=8)
    box(ax, (2.85, 0.95), 2.55, 1.15,
        "①″ …… 共 T 棵\n（本课题 T = 500）",
        fc="#FFF4E0", ec=ORANGE, fs=8)

    arrow(ax, 2.40, 3.32, 2.85, 5.12)
    arrow(ax, 2.40, 3.32, 2.85, 3.32)
    arrow(ax, 2.40, 3.32, 2.85, 1.52)

    for y, tag in ((4.55, "树 1"), (2.75, "树 t"), (0.95, "树 T")):
        box(ax, (5.80, y), 2.35, 1.15,
            f"② {tag}\nCART 长到最大、不剪枝\n每节点只试 mtry 个随机特征",
            fc="#E8F5E9", ec=GREEN, fs=7.8)
        mini_tree(ax, 7.55, y + 0.22, s=0.22)
        arrow(ax, 5.40, y + 0.58, 5.80, y + 0.58)

    box(ax, (8.55, 2.45), 2.35, 1.75,
        "③ 集成\n对各树预测\n多数投票\n（或概率平均）",
        fc="#F3E5F5", ec="#7B1FA2", fs=9, fw="bold")
    arrow(ax, 8.15, 5.12, 9.70, 4.20)
    arrow(ax, 8.15, 3.32, 8.55, 3.32)
    arrow(ax, 8.15, 1.52, 9.70, 2.45)

    box(ax, (11.20, 2.65), 1.95, 1.35,
        "输出\n术式难度\n1 / 2 / 4 / 5",
        fc=BLUE, ec=BLUE, fs=9, fw="bold", tc="white")
    arrow(ax, 10.90, 3.32, 11.20, 3.32)

    ax.text(
        6.7, 0.28,
        "实现：imbalanced-learn BalancedRandomForestClassifier"
        "（sampling_strategy='all', replacement=True, bootstrap=False，与 2004 原文一致）。"
        "与普通 RF 的差别仅在①：每棵树看到的是类间例数配平的自助样本；②③ 与 Breiman 2001 RF 相同。",
        ha="center", fontsize=7.6, color=GREY,
    )
    save(fig, OUT / "架构_BalancedRF")


def fig_hist_gbdt() -> None:
    """sklearn HistGradientBoosting + LightGBM Ke et al. NeurIPS 2017 Alg. 1."""
    fig, ax = plt.subplots(figsize=(13.4, 6.8), facecolor="white")
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    ax.set_title("HistGBDT 架构（直方图梯度提升树）", fontsize=16, fontweight="bold", color=INK, pad=8)
    ax.text(
        6.7, 6.38,
        "依据 scikit-learn User Guide §1.11（HistGradientBoosting，inspired by LightGBM）；"
        "直方图分裂见 Ke et al., LightGBM, NeurIPS 2017, Algorithm 1",
        ha="center", fontsize=8.0, color=GREY,
    )

    box(ax, (0.22, 2.70), 2.05, 1.50,
        "连续特征 X\n（几何+组学）",
        fc="#E8F1F8", ec=BLUE, fs=9, fw="bold")

    box(ax, (2.55, 2.55), 2.35, 1.80,
        "一次分箱（仅开头）\n每个连续特征 →\n整数 bin\nmax_bins ≈ 255",
        fc="#FFF4E0", ec=ORANGE, fs=8.5, fw="bold")
    arrow(ax, 2.27, 3.45, 2.55, 3.45)

    # histogram sketch
    box(ax, (5.15, 4.55), 2.55, 1.55,
        "节点上建直方图 H\n对每个 bin：累加梯度 / 计数\n在 #bins 上找最佳切分",
        fc="#E8F5E9", ec=GREEN, fs=8)
    # tiny hist bars
    for i, h in enumerate([0.18, 0.32, 0.46, 0.28, 0.14]):
        ax.add_patch(plt.Rectangle((5.35 + i * 0.42, 4.68), 0.30, h, facecolor=GREEN, alpha=0.45, zorder=4))

    box(ax, (8.00, 4.70), 2.40, 1.25,
        "树 1\n拟合当前残差",
        fc="#E3F2FD", ec=BLUE, fs=8.5)
    mini_tree(ax, 10.05, 5.00, s=0.20)
    box(ax, (8.00, 2.85), 2.40, 1.25,
        "树 2\n拟合更新后的残差",
        fc="#E3F2FD", ec=BLUE, fs=8.5)
    mini_tree(ax, 10.05, 3.15, s=0.20)
    box(ax, (8.00, 1.00), 2.40, 1.25,
        "树 M …\n顺序相加（boosting）",
        fc="#E3F2FD", ec=BLUE, fs=8.5)
    mini_tree(ax, 10.05, 1.30, s=0.20)

    arrow(ax, 4.90, 3.45, 5.15, 5.20)
    arrow(ax, 7.70, 5.32, 8.00, 5.32)
    arrow(ax, 9.20, 4.70, 9.20, 4.10)
    arrow(ax, 9.20, 2.85, 9.20, 2.25)

    box(ax, (10.75, 2.55), 2.40, 1.80,
        "加法模型\nF(x) = F0 + eta * sum Tm(x)\nNewton boosting\n（用到二阶 Hessian）",
        fc="#F3E5F5", ec="#7B1FA2", fs=8.2, fw="bold")
    arrow(ax, 10.40, 5.32, 11.95, 4.35)
    arrow(ax, 10.40, 3.47, 10.75, 3.47)
    arrow(ax, 10.40, 1.62, 11.95, 2.55)

    ax.text(
        6.7, 0.22,
        "sklearn：分箱只在提升开始时做一次，之后用整数直方图找分裂，复杂度按特征×样本建直方图、按 bin 数选切点。"
        "本课题 HistGradientBoostingClassifier（max_iter=300, learning_rate=0.05, max_depth=3）。"
        "官方实现不含 LightGBM 的 GOSS / EFB。",
        ha="center", fontsize=7.5, color=GREY,
    )
    save(fig, OUT / "架构_HistGBDT")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_balanced_rf()
    fig_hist_gbdt()
    print("wrote", OUT / "架构_BalancedRF.png")
    print("wrote", OUT / "架构_HistGBDT.png")


if __name__ == "__main__":
    main()
