# -*- coding: utf-8 -*-
"""Project feature-engineering roadmap (slide-style), using this study's real protocol."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Polygon, Wedge
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_feature_mode_model_sweep as base

PROJECT = base.PROJECT
OUT_DIRS = [
    PROJECT / "tmp" / "tech_scheme_figures",
    PROJECT / "test" / "difficulty_model_trial" / "figures",
]

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
GREY = "#666666"
INK = "#1F2A33"
CARD = "#F7F9FB"
TEAL = "#1B6B6B"
TEAL_SOFT = "#E6F2F2"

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


def load_spearman_abs() -> np.ndarray:
    base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_模型识别单结石"
    scores = base.load_scores()
    df, _geo, rad_cols = base.build_dataset(scores)
    df = df[df["difficulty"].isin([1, 2, 4, 5])].reset_index(drop=True)
    y = df["difficulty"].to_numpy()
    X = df[rad_cols].astype(float)
    X = X.loc[:, X.std() > 1e-8]
    vals = []
    for c in X.columns:
        rho, _ = spearmanr(X[c].to_numpy(), y)
        vals.append(float(abs(rho)) if np.isfinite(rho) else 0.0)
    return np.sort(np.asarray(vals))[::-1]


def rounded(ax, xy, w, h, fc, ec="#C5CED6", lw=0.9, rs=0.02):
    p = FancyBboxPatch(
        xy, w, h,
        boxstyle=f"round,pad=0.008,rounding_size={rs}",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes, zorder=2,
    )
    ax.add_patch(p)
    return p


def badge(ax, x, y, n, color):
    ax.add_patch(Circle((x, y), 0.018, transform=ax.transAxes, facecolor=color,
                        edgecolor="none", zorder=5, clip_on=False))
    ax.text(x, y, str(n), transform=ax.transAxes, ha="center", va="center",
            color="white", fontsize=10, fontweight="bold", zorder=6)


def thumb_geo(ax):
    cats = ["大小尺度", "形态", "质心", "路径 / 解剖"]
    vals = [10, 3, 3, 8]
    colors = [BLUE, SKY, PURPLE, GREEN]
    y = np.arange(len(cats))[::-1]
    ax.barh(y, vals, color=colors, height=0.62, edgecolor="white", linewidth=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.15, yi, str(v), va="center", fontsize=7, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=7)
    ax.set_xlim(0, 13)
    ax.set_xticks([])
    ax.set_title("几何 24 维构成", fontsize=7.5, color=GREY, pad=2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor("white")


def thumb_rad_pie(ax):
    sizes = [107, 744, 465]
    colors = [BLUE, ORANGE, GREEN]
    ax.pie(
        sizes, colors=colors, startangle=90,
        wedgeprops=dict(width=0.46, linewidth=0.8, edgecolor="white"),
    )
    ax.text(0, 0, "1316", ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(-1.15, -1.22, "Original 107", fontsize=6.2, color=BLUE, ha="left")
    ax.text(0.05, -1.22, "Wavelet 744", fontsize=6.2, color=ORANGE, ha="left")
    ax.text(1.05, -1.22, "LoG 465", fontsize=6.2, color=GREEN, ha="left")
    ax.set_title("组学图像类型", fontsize=7.5, color=GREY, pad=1)


def thumb_spearman(ax, rho_sorted: np.ndarray):
    ranks = np.arange(1, len(rho_sorted) + 1)
    ax.fill_between(ranks, rho_sorted, color=SKY, alpha=0.35, linewidth=0)
    ax.plot(ranks, rho_sorted, color=BLUE, lw=1.2)
    ax.axvline(100, color=ORANGE, ls="--", lw=1.0)
    ax.axhline(rho_sorted[99], color=ORANGE, ls=":", lw=0.8, alpha=0.8)
    ax.scatter([100], [rho_sorted[99]], s=16, color=ORANGE, zorder=3)
    ax.text(115, rho_sorted[99] + 0.03, "top 100", fontsize=6.5, color=ORANGE)
    ax.set_xlim(1, len(rho_sorted))
    ax.set_ylim(0, 0.45)
    ax.set_xlabel("组学秩次", fontsize=6.5, labelpad=1)
    ax.set_ylabel("|ρ|", fontsize=6.5, labelpad=1)
    ax.tick_params(labelsize=6, length=2)
    ax.set_title("与标签的 Spearman |ρ|（全队列示意）", fontsize=7.2, color=GREY, pad=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def thumb_mrmr(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    c1 = Circle((0.38, 0.48), 0.30, facecolor="#B8D4EA", edgecolor=BLUE, lw=1.2, alpha=0.85)
    c2 = Circle((0.62, 0.48), 0.30, facecolor="#F3D9A2", edgecolor=ORANGE, lw=1.2, alpha=0.75)
    ax.add_patch(c1)
    ax.add_patch(c2)
    ax.text(0.22, 0.50, "相关\nI(f; y)", ha="center", va="center", fontsize=6.5, color=BLUE)
    ax.text(0.78, 0.50, "冗余\nI(f; S)", ha="center", va="center", fontsize=6.5, color="#8A5A00")
    ax.text(0.50, 0.48, "FCQ", ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
    ax.text(0.50, 0.08, r"$|\rho|\,/\,\mathrm{mean}|r|$", ha="center", fontsize=7, color=GREY)
    ax.set_title("mRMR-FCQ", fontsize=7.5, color=GREY, pad=-2)


def _trap(ax, x0, x1, y0, y1, fc, ec):
    mid_in = 0.03
    poly = Polygon(
        [(x0, y1), (x1, y1), (x1 - mid_in, y0), (x0 + mid_in, y0)],
        closed=True, facecolor=fc, edgecolor=ec, lw=1.15, zorder=2,
    )
    ax.add_patch(poly)


def draw_funnel(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.50, 0.965, "双源漏斗", ha="center", va="center",
            fontsize=12, fontweight="bold", color=TEAL)

    ax.text(0.30, 0.915, "组学支路（筛选）", ha="center", fontsize=8, color=ORANGE)
    ax.text(0.78, 0.915, "几何支路", ha="center", fontsize=8, color=GREEN)

    # Radiomics: left column
    rad = [
        (0.78, 0.88, "提取", "1316", ORANGE, "#FFF4E0"),
        (0.58, 0.68, "Spearman", "100", BLUE, "#E8F1F8"),
        (0.38, 0.48, "mRMR-FCQ", "12", PURPLE, "#F3E5F5"),
    ]
    pads = [0.04, 0.07, 0.10]
    for (y0, y1, title, nlab, ec, fc), pad in zip(rad, pads):
        _trap(ax, 0.06 + pad, 0.54 - pad * 0.3, y0, y1, fc, ec)
        ax.text(0.30, (y0 + y1) / 2 + 0.016, title, ha="center", va="center",
                fontsize=8, color=INK)
        ax.text(0.30, (y0 + y1) / 2 - 0.016, f"{nlab} 维", ha="center", va="center",
                fontsize=10, fontweight="bold", color=ec)
    for y in (0.73, 0.53):
        ax.annotate(
            "", xy=(0.30, y - 0.045), xytext=(0.30, y),
            arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.15),
        )

    # Geometry: right column, all kept
    ax.add_patch(FancyBboxPatch(
        (0.60, 0.38), 0.36, 0.50,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        facecolor="#E8F5E9", edgecolor=GREEN, linewidth=1.15, zorder=2,
    ))
    ax.text(0.78, 0.80, "解剖先验", ha="center", va="center", fontsize=8.5, color=INK)
    ax.text(0.78, 0.73, "24 维", ha="center", va="center",
            fontsize=16, fontweight="bold", color=GREEN)
    ax.text(0.78, 0.64, "全部保留", ha="center", va="center", fontsize=9, color=GREEN)
    ax.text(0.78, 0.52, "体积 / 形态 / 质心\n取出距离\n下颌角连线",
            ha="center", va="center", fontsize=7.2, color=GREY, linespacing=1.35)

    # merge arrows
    ax.annotate(
        "", xy=(0.42, 0.30), xytext=(0.30, 0.38),
        arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.2),
    )
    ax.annotate(
        "", xy=(0.58, 0.30), xytext=(0.78, 0.38),
        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.2),
    )

    ax.add_patch(FancyBboxPatch(
        (0.10, 0.04), 0.80, 0.22,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=GREEN, edgecolor=GREEN, linewidth=0, zorder=2,
    ))
    ax.text(0.50, 0.195, "拼接入模", ha="center", va="center",
            fontsize=9, color="white")
    ax.text(0.50, 0.135, "24 + 12 = 36 维", ha="center", va="center",
            fontsize=13, fontweight="bold", color="white")
    ax.text(0.50, 0.075, "BalancedRF  ·  分层 OOF", ha="center", va="center",
            fontsize=7.5, color="#E8F5E9")


def main() -> None:
    rho = load_spearman_abs()

    fig = plt.figure(figsize=(16.0, 9.0), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # left rail
    ax.add_patch(Polygon([(0, 0), (0.028, 0), (0.028, 1), (0, 1)],
                         closed=True, facecolor=TEAL, edgecolor="none"))
    ax.text(0.014, 0.50, "材料与方法", rotation=90, ha="center", va="center",
            color="white", fontsize=11)

    # header
    ax.text(0.045, 0.945, "取石难度分类模型建立：特征工程", ha="left", va="center",
            fontsize=20, fontweight="bold", color=INK)
    ax.text(
        0.045, 0.898,
        "模型识别单结石 · 去掉难度 3 · 几何+组学齐全  n = 60（1/2/4/5 = 26/17/10/7）"
        "    筛选只在训练折内，验证折不参与",
        ha="left", va="center", fontsize=9.5, color=GREY,
    )
    ax.plot([0.045, 0.68], [0.872, 0.872], color="#D5DEE4", lw=0.8)

    steps = [
        {
            "n": 1, "color": GREEN, "title": "几何特征（解剖先验，不筛选）",
            "lines": [
                "由结石掩膜 + 下颌角 / 颏点等 Landmark 计算",
                "体积、形态、质心、取出距离、头尾侧高低、下颌角连线偏移",
                "24 维全部保留，不进入后面的组学筛选，以免被统计方法误删",
            ],
        },
        {
            "n": 2, "color": ORANGE, "title": "影像组学提取（PyRadiomics）",
            "lines": [
                "ROI = 结石掩膜；binWidth = 25 HU；启用全部特征类",
                "图像类型：Original（107）+ Wavelet（744）+ LoG σ=1–5 mm（465）",
                "共 1316 维强度 / 纹理特征；本队列无近零方差列、无缺失",
            ],
        },
        {
            "n": 3, "color": BLUE, "title": "折内 Spearman 初筛（仅组学）",
            "lines": [
                "在每一折训练集内计算特征与难度标签的 Spearman |ρ|",
                "按 |ρ| 降序保留 top 100；几何 24 维不走这一步",
                "难度为有序等级，用名次相关，避免离群点把 Pearson 拉歪",
            ],
        },
        {
            "n": 4, "color": PURPLE, "title": "mRMR-FCQ（k = 12）后拼接入模",
            "lines": [
                r"FCQ = |Spearman(f, y)|  /  mean |Pearson(f, 已选)|",
                "贪心选出 12 个「高相关、低冗余」组学；不做 |r|>0.9 预删",
                "与几何拼接为 36 维，交给 BalancedRF；各折 12 个名字可以不同",
            ],
        },
    ]

    # row geometry
    y_top = [0.655, 0.455, 0.255, 0.055]
    row_h = 0.175
    thumb_x, thumb_w = 0.048, 0.195
    card_x, card_w = 0.258, 0.425

    thumb_fns = [thumb_geo, thumb_rad_pie, lambda a: thumb_spearman(a, rho), thumb_mrmr]

    for i, (step, y0, fn) in enumerate(zip(steps, y_top, thumb_fns)):
        rounded(ax, (thumb_x, y0), thumb_w, row_h, "white", "#D5DEE4", 0.8, 0.018)
        tax = fig.add_axes([thumb_x + 0.012, y0 + 0.018, thumb_w - 0.022, row_h - 0.032])
        fn(tax)

        rounded(ax, (card_x, y0), card_w, row_h, CARD, "#D5DEE4", 0.8, 0.018)
        badge(ax, card_x + 0.022, y0 + row_h - 0.028, step["n"], step["color"])
        ax.text(card_x + 0.045, y0 + row_h - 0.028, step["title"],
                ha="left", va="center", fontsize=12, fontweight="bold", color=INK)
        for j, line in enumerate(step["lines"]):
            ax.text(
                card_x + 0.028, y0 + row_h - 0.062 - j * 0.032,
                "·  " + line, ha="left", va="center", fontsize=8.8, color="#33404A",
            )

    # right funnel panel
    rounded(ax, (0.700, 0.055), 0.275, 0.775, TEAL_SOFT, "#B7D4D4", 0.9, 0.02)
    fax = fig.add_axes([0.712, 0.070, 0.252, 0.745])
    draw_funnel(fax)

    ax.text(
        0.045, 0.022,
        "说明：左侧 Spearman 曲线用全队列 n=60 仅作示意。正式入模时每一折重新筛选，验证折不参与。"
        "网格对照中 LASSO 未优于本协议，故不定稿。"
        "当前最佳主干另加 height_along_s_mm，并以朝颏 / 高度残差头纠正相邻类，不改变上图组学筛选。",
        ha="left", va="center", fontsize=7.4, color=GREY,
    )

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = out_dir / "feature_engineering_roadmap"
        fig.savefig(stem.with_suffix(".png"), dpi=400, facecolor="white")
        fig.savefig(stem.with_suffix(".svg"), facecolor="white")
        print("wrote", stem.with_suffix(".png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
