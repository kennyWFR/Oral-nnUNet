# -*- coding: utf-8 -*-
"""Spearman–BH-FDR supplementary table for n=60 radiomics (not the entry filter)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_feature_mode_model_sweep as base
import shap_figures_v2 as sv2

PROJECT = base.PROJECT
OUT = Path(r"C:\Users\Junbo\Desktop\0830 ppt图片")
DATA = PROJECT / "test" / "difficulty_model_trial" / "ppt_data"
LABELS = [1, 2, 4, 5]
TOP_N = 15
HEADER = "#7EB6D9"
PASS_BG = "#E8F5E9"
FAIL_BG = "#FFFFFF"
EDGE = "#C5D0DC"
INK = "#1B2A3A"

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
    "savefig.bbox": "tight",
})


def bh_qvalues(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values; monotone, clipped to [0, 1]."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def short_label(name: str, full: str, max_len: int = 42) -> str:
    if len(name) <= max_len:
        return name
    tag = ""
    if full.startswith("log-sigma-"):
        sigma = full[len("log-sigma-"):].split("-mm")[0].replace("-", ".")
        tag = f" σ{sigma}"
    elif full.startswith("wavelet-"):
        tag = " #" + full.split("_")[0].split("-")[-1]
    core = name[: max_len - len(tag) - 1] + "…"
    return core + tag


def compute() -> tuple[pd.DataFrame, dict]:
    base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_模型识别单结石"
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    df = df[df["difficulty"].isin(LABELS)].reset_index(drop=True)
    y = df["difficulty"].to_numpy()
    X = df[rad_cols].astype(float)
    keep = [c for c in rad_cols if X[c].std() > 1e-8]
    rows = []
    for c in keep:
        rho, p = spearmanr(X[c].to_numpy(), y)
        rho = float(rho) if np.isfinite(rho) else 0.0
        p = float(p) if np.isfinite(p) else 1.0
        rows.append({"feature": c, "rho": rho, "abs_rho": abs(rho), "p": p})
    tab = pd.DataFrame(rows)
    tab["q_bh"] = bh_qvalues(tab["p"].to_numpy())
    tab["pass_p05"] = tab["p"] < 0.05
    tab["pass_fdr05"] = tab["q_bh"] < 0.05
    tab["label"] = sv2.make_unique_labels(tab["feature"].tolist())
    tab = tab.sort_values(["abs_rho", "p"], ascending=[False, True]).reset_index(drop=True)
    meta = {
        "n": int(len(df)),
        "n_tests": int(len(tab)),
        "n_dropped_constant": int(len(rad_cols) - len(keep)),
        "n_p_lt_05": int(tab["pass_p05"].sum()),
        "n_fdr_lt_05": int(tab["pass_fdr05"].sum()),
        "method": "Spearman rank correlation vs ordinal difficulty {1,2,4,5}; BH-FDR over all radiomics tests",
        "note": "全队列补充表，非正式入模门槛。正式筛选仍是折内 Spearman top100 → mRMR-FCQ k=12。",
        "dist": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
    }
    return tab, meta


def plot_table(tab: pd.DataFrame, meta: dict, stem: Path) -> None:
    show = tab.head(TOP_N).copy()
    col_labels = ["秩", "特征（短名）", "ρ", "|ρ|", "p", "q (BH-FDR)", "FDR<0.05"]
    cell = []
    for i, r in show.iterrows():
        cell.append([
            str(int(i) + 1),
            short_label(str(r["label"]), str(r["feature"])),
            f"{r['rho']:+.3f}",
            f"{r['abs_rho']:.3f}",
            fmt_p(r["p"]),
            fmt_p(r["q_bh"]),
            "是" if r["pass_fdr05"] else "否",
        ])

    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    ax.axis("off")
    ax.set_title(
        "组学 × 难度  Spearman 相关的 BH-FDR 表（按 |ρ| 列前 15）",
        fontsize=14, color=INK, pad=18, fontweight="bold",
    )
    ax.text(
        0.5, 0.965,
        f"n={meta['n']}（1/2/4/5 = 26/17/10/7）  ·  检验家族 = {meta['n_tests']} 个组学  ·  "
        f"裸 p<0.05：{meta['n_p_lt_05']} 个  ·  BH-FDR<0.05：{meta['n_fdr_lt_05']} 个",
        transform=ax.transAxes, ha="center", va="top", fontsize=9.2, color="#555555",
    )
    table = ax.table(
        cellText=cell, colLabels=col_labels, loc="center", cellLoc="center",
        bbox=[0.01, 0.08, 0.98, 0.82],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.auto_set_column_width(list(range(len(col_labels))))
    for (row, col), cell_obj in table.get_celld().items():
        cell_obj.set_edgecolor(EDGE)
        cell_obj.set_linewidth(0.55)
        cell_obj.PAD = 0.04
        if row == 0:
            cell_obj.set_facecolor(HEADER)
            cell_obj.set_text_props(weight="bold", color="white")
            continue
        passed = cell[row - 1][6] == "是"
        cell_obj.set_facecolor(PASS_BG if passed else (ROW := FAIL_BG if row % 2 else "#F4F8FB"))
        if col in (3, 5):
            cell_obj.set_text_props(weight="bold", color=INK)
        else:
            cell_obj.set_text_props(color=INK)
        if col == 1:
            cell_obj.set_text_props(ha="left")
    ax.text(
        0.5, 0.02,
        "补充表，非正式入模门槛。ρ 为 Spearman 等级相关；q 为 Benjamini-Hochberg FDR。"
        "正式协议仍是折内 |ρ| top100 → mRMR-FCQ k=12。",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=8.2, color="#666666",
    )
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tab, meta = compute()
    DATA.mkdir(parents=True, exist_ok=True)
    tab.to_csv(DATA / "Spearman_FDR_组学全表.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
    (DATA / "Spearman_FDR_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_table(tab, meta, OUT / "Spearman_FDR表")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(tab.head(15)[["label", "rho", "p", "q_bh", "pass_fdr05"]].to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
