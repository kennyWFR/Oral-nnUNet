# -*- coding: utf-8 -*-
"""Unscreened radiomics class composition: pie / table / countplot."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

PROJECT = Path(__file__).resolve().parents[1]
RAD_CSV = PROJECT / "test" / "difficulty_model_trial" / "scored_single_stone_radiomics.csv"
OUT = PROJECT / "test" / "difficulty_model_trial" / "exp_geo_rad_hybrid"
DESKTOP = Path(r"C:\Users\Junbo\Desktop\part3实验结果")

META = {
    "image_id", "case_id", "stone_id", "stone_count_in_image",
    "centroid_i", "centroid_j", "centroid_k", "volume_voxels",
    "radiomics_status", "difficulty", "relation",
}
GEO_HINT = {
    "volume_mm3", "surface_area_mm2", "equivalent_diameter_mm",
    "max_feret_diameter_mm", "sphericity", "compactness",
}

CLASS_ORDER = ["firstorder", "glcm", "gldm", "glrlm", "glszm", "ngtdm", "shape"]
PIE_LABEL = {
    "glcm": "glcm",
    "firstorder": "一阶特性",
    "glrlm": "glrlm",
    "glszm": "glszm",
    "gldm": "gldm",
    "ngtdm": "ngtdm",
    "shape": "形状",
}
TABLE_LABEL = {
    "firstorder": "一阶特征",
    "glcm": "灰度共生矩阵特征",
    "gldm": "灰度依赖矩阵特征",
    "glrlm": "灰度游程矩阵特征",
    "glszm": "灰度级大小区域矩阵特征",
    "ngtdm": "相邻灰度差矩阵特征",
    "shape": "形状特征",
}
TABLE_LABEL_EN = {
    "firstorder": "First-order features",
    "glcm": "Gray Level Co-occurrence Matrix, GLCM",
    "gldm": "Gray Level Dependence Matrix, GLDM",
    "glrlm": "Gray Level Run Length Matrix, GLRLM",
    "glszm": "Gray Level Size Zone Matrix, GLSZM",
    "ngtdm": "Neighbouring Gray Tone Difference Matrix, NGTDM",
    "shape": "Shape features",
}
# Match the uploaded example palette (tab10-like).
COLORS = {
    "firstorder": "#1f77b4",
    "glcm": "#ff7f0e",
    "gldm": "#2ca02c",
    "glrlm": "#d62728",
    "glszm": "#9467bd",
    "ngtdm": "#8c564b",
    "shape": "#e377c2",
    "other": "#7f7f7f",
}

PAT = re.compile(
    r"^(?:original|wavelet-[A-Z]+|log-sigma-[\d\-]+-mm-3D|"
    r"square|squareroot|logarithm|exponential|gradient|lbp-2D)_"
    r"(?P<cls>firstorder|shape|glcm|glrlm|glszm|gldm|ngtdm)_"
)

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
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def savefig(fig, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def radiomics_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if c in META or c in GEO_HINT:
            continue
        if str(c).startswith("diagnostics_"):
            continue
        cols.append(c)
    return cols


def classify(cols: list[str]) -> pd.DataFrame:
    counts = Counter()
    rows = []
    for c in cols:
        m = PAT.search(c)
        fc = m.group("cls") if m else "other"
        counts[fc] += 1
        rows.append({"feature": c, "feature_class": fc})
    return pd.DataFrame(rows), counts


def plot_pie(counts: Counter, out: Path):
    keys = [k for k in ["glcm", "firstorder", "glrlm", "glszm", "gldm", "ngtdm", "shape"] if counts.get(k)]
    if counts.get("other"):
        keys.append("other")
    sizes = [counts[k] for k in keys]
    labels = [PIE_LABEL.get(k, k) for k in keys]
    colors = [COLORS.get(k, "#7f7f7f") for k in keys]
    total = sum(sizes)

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct=lambda p: f"{p:.1f}%",
        startangle=90,
        pctdistance=0.62,
        labeldistance=1.12,
        wedgeprops=dict(linewidth=0.8, edgecolor="white"),
        textprops={"fontsize": 10},
    )
    for t in texts:
        t.set_fontsize(10)
    for t in autotexts:
        t.set_fontsize(9)
        t.set_color("black")
    ax.set_title(f"未筛选影像组学特征类别构成（n={total}）", fontsize=12, pad=10)
    savefig(fig, out)


def plot_table(counts: Counter, out: Path):
    keys = [k for k in CLASS_ORDER if counts.get(k)]
    if counts.get("other"):
        keys.append("other")
    names = []
    for k in keys:
        zh = TABLE_LABEL.get(k, k)
        en = TABLE_LABEL_EN.get(k, k)
        names.append(f"{zh}\n({en})")
    nums = [int(counts[k]) for k in keys]

    n_row = 1 + len(keys)
    row_h = 0.92
    col_w = [5.35, 1.35]
    fig_w = sum(col_w) + 0.35
    fig_h = n_row * row_h + 0.55
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, sum(col_w))
    ax.set_ylim(0, n_row * row_h)
    ax.axis("off")
    ax.set_title("未筛选影像组学特征组别统计", fontsize=13, pad=6, fontweight="bold")

    header_c = "#b2ebf2"
    alt_c = "#e0f7fa"
    line_c = "#00796b"
    xs = [0.0, col_w[0], sum(col_w)]

    def y_top(r):
        return (n_row - r) * row_h

    # header + data rectangles, no internal grid
    for r in range(n_row):
        y0 = y_top(r + 1)
        color = header_c if r == 0 else (alt_c if r % 2 == 1 else "white")
        ax.add_patch(plt.Rectangle((0, y0), sum(col_w), row_h, facecolor=color, edgecolor="none", zorder=0))

    ax.plot([0, sum(col_w)], [n_row * row_h, n_row * row_h], color=line_c, lw=2.4, solid_capstyle="butt", zorder=2)
    ax.plot([0, sum(col_w)], [0, 0], color=line_c, lw=2.4, solid_capstyle="butt", zorder=2)

    ax.text(xs[0] + col_w[0] / 2, y_top(0) - row_h / 2, "特征组别", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.text(xs[1] + col_w[1] / 2, y_top(0) - row_h / 2, "数量", ha="center", va="center", fontsize=12, fontweight="bold")
    for i, (name, num) in enumerate(zip(names, nums), start=1):
        yc = y_top(i) - row_h / 2
        ax.text(xs[0] + col_w[0] / 2, yc, name, ha="center", va="center", fontsize=10, linespacing=1.35)
        ax.text(xs[1] + col_w[1] / 2, yc, str(num), ha="center", va="center", fontsize=12)

    fig.tight_layout(pad=0.35)
    savefig(fig, out)


def plot_countplot(counts: Counter, out: Path):
    keys = [k for k in CLASS_ORDER if counts.get(k)]
    if counts.get("other"):
        keys.append("other")
    vals = [counts[k] for k in keys]
    colors = [COLORS.get(k, "#7f7f7f") for k in keys]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = range(len(keys))
    bars = ax.bar(x, vals, color=colors, width=0.72, edgecolor="none")
    ax.set_xticks(list(x))
    ax.set_xticklabels(keys, fontsize=10)
    ax.set_xlabel("feature_group")
    ax.set_ylabel("count")
    ymax = max(vals) * 1.12
    ax.set_ylim(0, ymax)
    ax.set_title("未筛选影像组学特征类别计数", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", length=3)
    ax.tick_params(axis="x", length=0)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.015, str(v),
                ha="center", va="bottom", fontsize=8, color="#444444")
    fig.tight_layout()
    savefig(fig, out)


def main():
    df = pd.read_csv(RAD_CSV)
    cols = radiomics_columns(df)
    tax, counts = classify(cols)
    n = sum(counts.values())
    print("n_features", n)
    print(dict(counts))

    tab = pd.DataFrame({
        "feature_class": CLASS_ORDER + (["other"] if counts.get("other") else []),
        "特征组别": [TABLE_LABEL.get(k, k) for k in CLASS_ORDER] + (["其他"] if counts.get("other") else []),
        "English": [TABLE_LABEL_EN.get(k, k) for k in CLASS_ORDER] + (["other"] if counts.get("other") else []),
        "数量": [int(counts.get(k, 0)) for k in CLASS_ORDER] + ([int(counts["other"])] if counts.get("other") else []),
    })
    tab = tab[tab["数量"] > 0].copy()
    tab["占比%"] = (100.0 * tab["数量"] / n).round(1)
    tab.to_csv(OUT / "radiomics_unselected_class_counts.csv", index=False, encoding="utf-8-sig")
    tax.to_csv(OUT / "radiomics_unselected_taxonomy.csv", index=False, encoding="utf-8-sig")

    plot_pie(counts, OUT / "fig1_radiomics_class_pie")
    plot_table(counts, OUT / "fig2_radiomics_class_table")
    plot_countplot(counts, OUT / "fig3_radiomics_class_countplot")

    DESKTOP.mkdir(parents=True, exist_ok=True)
    for stem in (
        "fig1_radiomics_class_pie.png",
        "fig2_radiomics_class_table.png",
        "fig3_radiomics_class_countplot.png",
    ):
        src = OUT / stem
        if src.exists():
            (DESKTOP / stem).write_bytes(src.read_bytes())
    print("done", OUT)


if __name__ == "__main__":
    main()
