# -*- coding: utf-8 -*-
"""Project-specific explain figures: 24 geometry + radiomics protocol."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, FancyArrowPatch, Arc

OUT = Path(r"C:\Users\Junbo\Desktop\0830 ppt图片")
INK = "#1B2A3A"
GREY = "#5A6570"
EDGE = "#C5D0DC"
BLUE = "#3D7EAE"
ORANGE = "#C47B17"
GREEN = "#2E7D4F"
PURPLE = "#8B4E7A"
TEAL = "#1B6B6B"
CARD = "#F4F7FA"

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
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
})


def card(ax, xy, w, h, fc=CARD, ec=EDGE, lw=1.0):
    p = FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.01,rounding_size=0.04",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(p)
    return p


def save(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    plt.close(fig)


def fig_geometry() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), gridspec_kw={"width_ratios": [1.05, 1.15]})
    ax, bx = axes
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9)
    ax.axis("off")
    bx.set_xlim(0, 10)
    bx.set_ylim(0, 9)
    bx.axis("off")

    # mandible schematic
    ax.add_patch(Arc((5.0, 5.6), 7.2, 5.4, theta1=200, theta2=340, color="#8AA4B8", lw=7, capstyle="round"))
    ax.add_patch(Arc((5.0, 5.6), 5.4, 3.8, theta1=205, theta2=335, color="#C5D4DE", lw=3.5))
    ax.plot([1.55, 1.35], [4.55, 3.15], color="#8AA4B8", lw=7, solid_capstyle="round")
    ax.plot([8.45, 8.65], [4.55, 3.15], color="#8AA4B8", lw=7, solid_capstyle="round")

    a = (1.45, 3.15)
    b = (8.55, 3.15)
    c = (5.0, 3.55)
    stone = (6.55, 5.35)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=BLUE, lw=1.4, ls="--", zorder=3)
    ax.add_patch(Circle(a, 0.16, facecolor=BLUE, edgecolor="white", lw=0.8, zorder=5))
    ax.add_patch(Circle(b, 0.16, facecolor=BLUE, edgecolor="white", lw=0.8, zorder=5))
    ax.add_patch(Circle(c, 0.16, facecolor=GREEN, edgecolor="white", lw=0.8, zorder=5))
    ax.add_patch(Ellipse(stone, 0.95, 0.72, angle=-18, facecolor="#E07A5F", edgecolor="#9B3B2A", lw=1.1, zorder=5))
    foot = (6.55, 3.15)
    ax.plot([stone[0], foot[0]], [stone[1], foot[1]], color=ORANGE, lw=1.5, zorder=4)
    ax.add_patch(Circle(foot, 0.10, facecolor=ORANGE, edgecolor="white", zorder=5))
    ax.annotate("", xy=c, xytext=stone, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.4), zorder=4)
    ax.annotate("", xy=(6.55, 6.55), xytext=stone, arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=1.2))

    ax.text(a[0] - 0.15, a[1] - 0.42, "左下颌角 A", ha="center", fontsize=8.5, color=BLUE)
    ax.text(b[0] + 0.15, b[1] - 0.42, "右下颌角 B", ha="center", fontsize=8.5, color=BLUE)
    ax.text(c[0], c[1] - 0.48, "颏点 C", ha="center", fontsize=8.5, color=GREEN)
    ax.text(stone[0] + 0.85, stone[1] + 0.15, "结石", ha="left", fontsize=9, color="#9B3B2A", fontweight="bold")
    ax.text(7.55, 4.15, "下颌角连线距\n垂足左右偏", ha="left", fontsize=7.8, color=ORANGE)
    ax.text(3.15, 4.55, "取出距离\n朝颏方向", ha="center", fontsize=7.8, color=GREEN)
    ax.text(7.35, 6.7, "头尾侧高度", ha="left", fontsize=7.8, color=PURPLE)
    ax.text(5.0, 8.45, "几何特征：从分割掩膜和骨性锚点算出", ha="center", fontsize=11, color=INK)

    groups = [
        (0.25, 6.55, 4.6, 2.15, BLUE, "大小  10 维",
         "体积 · 表面积 · 等效直径 · 最大径\n长轴 / 短轴 · 包围盒 XYZ · 对角线"),
        (5.15, 6.55, 4.6, 2.15, ORANGE, "形态  5 维",
         "球形度 · 紧密度 · 长短轴比\n最近 / 最远表面距（体素）"),
        (0.25, 3.55, 4.6, 2.55, GREEN, "位置  8 维",
         "质心 XYZ · 头尾侧高低\n下颌角连线距 · 垂足至左 / 右下颌角\n左右偏中比"),
        (5.15, 3.55, 4.6, 2.55, PURPLE, "路径  1 维",
         "取出距离（朝颏平面投影）\nouter 为正、相交为 0、inner 为负\n与下颌角连线一起描述取出路径"),
    ]
    for x, y, w, h, col, title, body in groups:
        card(bx, (x, y), w, h, fc="#F7FAFC", ec=col, lw=1.2)
        bx.add_patch(FancyBboxPatch((x, y + h - 0.48), w, 0.48, boxstyle="round,pad=0.004,rounding_size=0.03",
                                    facecolor=col, edgecolor=col, zorder=3))
        bx.text(x + w / 2, y + h - 0.24, title, ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=4)
        bx.text(x + 0.18, y + h - 0.72, body, ha="left", va="top", fontsize=8.6, color=INK, linespacing=1.45)

    bx.text(5.0, 2.85, "入模：24 维全部保留，不做筛选", ha="center", fontsize=10, color=INK)
    bx.text(5.0, 2.25, "高度 height_along_s_mm 另作 4/5 残差头，不在这 24 维名单里", ha="center", fontsize=8.2, color=GREY)
    save(fig, OUT / "配图_几何特征")


def fig_radiomics() -> None:
    fig, ax = plt.subplots(figsize=(12.4, 5.6))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    stages = [
        (0.25, 3.55, 2.15, 1.55, BLUE, "CT + 结石掩膜", "binWidth = 25 HU\n只在单结石 ROI"),
        (2.85, 4.35, 2.35, 0.85, TEAL, "Original", "一阶 / 形态 / 纹理  107"),
        (2.85, 3.25, 2.35, 0.85, TEAL, "Wavelet", "8 子带 × 纹理     744"),
        (2.85, 2.15, 2.35, 0.85, TEAL, "LoG", "5 个 σ 尺度         465"),
        (5.65, 2.15, 2.55, 3.05, ORANGE, "特征家族",
         "First-order\nShape\nGLCM  共生\nGLRLM 游程\nGLSZM 区域\nGLDM  依赖\nNGTDM 邻域"),
        (8.65, 3.85, 3.45, 1.35, PURPLE, "1316 维", "全队列提取，不直接入模"),
        (8.65, 2.15, 3.45, 1.45, GREEN, "折内筛选 → 12 维", "Spearman |ρ| top100\n→ mRMR-FCQ k=12"),
    ]
    for x, y, w, h, col, title, body in stages:
        card(ax, (x, y), w, h, fc="#F7FAFC", ec=col, lw=1.15)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=col)
        ax.text(x + w / 2, y + 0.22, body, ha="center", va="bottom", fontsize=8.4, color=INK, linespacing=1.35)

    def arr(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#8A97A3", lw=1.4, mutation_scale=11))

    arr(2.40, 4.25, 2.85, 4.70)
    arr(2.40, 4.10, 2.85, 3.65)
    arr(2.40, 3.95, 2.85, 2.55)
    arr(5.20, 4.75, 5.65, 4.20)
    arr(5.20, 3.65, 5.65, 3.85)
    arr(5.20, 2.55, 5.65, 3.20)
    arr(8.20, 3.70, 8.65, 4.45)
    arr(10.35, 3.85, 10.35, 3.60)

    notes = [
        (0.25, 1.35, "和 IBSI / PyRadiomics 对齐：纹理先离散化，再算矩阵特征。"),
        (0.25, 0.85, "Wavelet、LoG 是滤波图像后再提同样家族，所以维数从 107 扩到 1316。"),
        (0.25, 0.35, "正式入模不把 1316 维一次性丢进模型；每一折重新筛 12 个，验证折不参与。"),
    ]
    for x, y, t in notes:
        ax.text(x, y, t, ha="left", va="center", fontsize=9, color=GREY)
    save(fig, OUT / "配图_影像组学")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_geometry()
    fig_radiomics()
    print("wrote", OUT / "配图_几何特征.png")
    print("wrote", OUT / "配图_影像组学.png")
