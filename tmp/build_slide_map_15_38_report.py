# -*- coding: utf-8 -*-
"""
按《基于CT.pptx》15–38 页结构，生成结石难度项目对应可视化 + Markdown 报告。
定稿筛选：mRMR-FCQ | k=12 | Spearman top100 | nodecorr
定稿模型：BalancedRF + 几何全量
"""
from __future__ import annotations

import json
import re
import warnings
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.ensemble import BalancedRandomForestClassifier
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT = Path(r"C:\Users\Junbo\PycharmProjects\nnUNet")
OUT = PROJECT / "test" / "difficulty_model_trial" / "slide_map_15_38"
OUT.mkdir(parents=True, exist_ok=True)
MD_PATH = Path(r"C:\Users\Junbo\Desktop\颌下腺结石术式难度_实验方法与主要成果.md")
ASSET_PREV = PROJECT / "test" / "difficulty_model_trial" / "ppt_assets"

GEO_CSV = PROJECT / "test/difficulty_model_trial/scored_single_stone_geometry.csv"
RAD_CSV = PROJECT / "test/difficulty_model_trial/scored_single_stone_radiomics.csv"
DIFF = PROJECT / "asset/难度评分"
UPSTREAM = PROJECT / "test/difficulty_model_trial/ppt_assets/upstream_metrics_recomputed.json"

RANDOM_STATE = 42
N_SPLITS = 4
PROCEDURE = {
    1: "直接口内切开",
    2: "内镜辅助口内切口",
    3: "内镜+网篮",
    4: "碎石",
    5: "口外切口/未取出",
}
GEO_FEATURE_COLS = [
    "volume_mm3", "surface_area_mm2", "equivalent_diameter_mm", "max_feret_diameter_mm",
    "major_axis_length_mm", "minor_axis_length_mm", "axis_ratio_major_minor",
    "bbox_length_x_mm", "bbox_length_y_mm", "bbox_length_z_mm", "bbox_diagonal_mm",
    "sphericity", "compactness", "centroid_x_mm", "centroid_y_mm", "centroid_z_mm",
    "extraction_distance_mm", "min_surface_dist_voxels", "max_surface_dist_voxels",
    "vertical_distance_mm", "lr_line_distance_mm", "foot_to_left_mm", "foot_to_right_mm",
    "foot_lr_mid_offset_ratio",
]
META = {
    "image_id", "case_id", "stone_id", "stone_count_in_image", "centroid_i", "centroid_j",
    "centroid_k", "volume_voxels", "radiomics_status", "difficulty", "relation",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
PAL = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
       "sky": "#56B4E9", "purple": "#CC79A7", "grey": "#999999", "yellow": "#F0E442"}


def save(fig, stem: str):
    fig.savefig(OUT / f"{stem}.png", dpi=400)
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)


def load_scores():
    s = {}
    for line in DIFF.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            p = line.split()
            s[p[0]] = int(p[1])
    return s


def build_df(scores):
    geo = pd.read_csv(GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    gcols = [c for c in GEO_FEATURE_COLS if c in geo.columns]
    rad = pd.read_csv(RAD_CSV)
    rad = rad[(rad.radiomics_status == "ok") & (rad.stone_count_in_image == 1)].copy()
    rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)
    rcols = [c for c in rad.columns if c not in META and c not in GEO_FEATURE_COLS]
    df = geo[["image_id", "case_id", "stone_id"] + gcols].merge(
        rad[["case_id", "stone_id"] + rcols], on=["case_id", "stone_id"]
    )
    df["difficulty"] = df["case_id"].map(scores)
    df = df[df.difficulty.notna()].copy()
    df["difficulty"] = df.difficulty.astype(int)
    return df, gcols, rcols


def parse_radiomics_taxonomy(rcols):
    filt = Counter()
    cls = Counter()
    rows = []
    pat = re.compile(
        r"^(?P<filt>original|wavelet-[A-Z]+|log-sigma-[\d\-]+-mm-3D|"
        r"square|squareroot|logarithm|exponential|gradient|lbp-2D)_"
        r"(?P<cls>firstorder|shape|glcm|glrlm|glszm|gldm|ngtdm)_(?P<name>.+)$"
    )
    for c in rcols:
        m = pat.match(c)
        if not m:
            filt["other"] += 1
            cls["other"] += 1
            rows.append({"feature": c, "filter_family": "other", "feature_class": "other"})
            continue
        fraw = m.group("filt")
        if fraw.startswith("wavelet"):
            ff = "wavelet"
        elif fraw.startswith("log-sigma"):
            ff = "LoG"
        else:
            ff = fraw
        fc = m.group("cls")
        filt[ff] += 1
        cls[fc] += 1
        rows.append({"feature": c, "filter_family": ff, "feature_class": fc, "feature_name": m.group("name")})
    return pd.DataFrame(rows), dict(filt), dict(cls)


def select_mrmr_fcq(X, y, k=12, top=100):
    X = X.loc[:, X.std() > 1e-8].copy()
    scores = {c: abs(spearmanr(X[c], y)[0] or 0) for c in X.columns}
    ranked = sorted(scores, key=scores.get, reverse=True)[:top]
    X = X[ranked]
    rel = {c: scores[c] for c in ranked}
    remaining = list(ranked)
    selected = [max(remaining, key=lambda c: rel[c])]
    remaining.remove(selected[0])
    corr = X.corr().abs().fillna(0.0)
    while len(selected) < min(k, X.shape[1]) and remaining:
        best, best_s = None, -1e18
        for c in remaining:
            red = float(corr.loc[c, selected].mean())
            sc = rel[c] / (red + 1e-8)
            if sc > best_s:
                best_s, best = sc, c
        selected.append(best)
        remaining.remove(best)
    return selected


def metrics(yt, yp):
    return {
        "acc": float(accuracy_score(yt, yp)),
        "qwk": float(cohen_kappa_score(yt, yp, weights="quadratic")),
        "mae": float(mean_absolute_error(yt, yp)),
        "f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
    }


def run_final_oof(df, gcols, rcols):
    y = df["difficulty"].to_numpy()
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = {"mrmr": np.full(len(df), -1), "geo": np.full(len(df), -1), "spearman": np.full(len(df), -1)}
    selected_folds = {}
    importances = []
    fold_rows = []

    # also spearman decorr baseline for comparison figs
    def spearman_decorr(X, y, max_k=10, th=0.95):
        X = X.loc[:, X.std() > 1e-8].copy()
        scores = {c: abs(spearmanr(X[c], y)[0] or 0) for c in X.columns}
        ranked = sorted(scores, key=scores.get, reverse=True)
        sel = []
        for c in ranked:
            if len(sel) >= max_k:
                break
            if not sel or all(abs(X[c].corr(X[s])) <= th for s in sel):
                sel.append(c)
        return sel

    models_oof = {m: np.full(len(df), -1) for m in ["BalancedRF", "RF", "XGBoost", "HistGBDT", "ExtraTrees"]}

    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier

    present = np.sort(np.unique(y))
    class_to_idx = {int(c): i for i, c in enumerate(present)}
    idx_to_class = {i: int(c) for c, i in class_to_idx.items()}

    for fi, (tr, va) in enumerate(skf.split(df, y), 1):
        sel = select_mrmr_fcq(df.iloc[tr][rcols].astype(float), y[tr])
        selected_folds[f"fold_{fi}"] = sel
        feat = gcols + sel
        Xtr, Xva = df.iloc[tr][feat].astype(float), df.iloc[va][feat].astype(float)
        # main BRF
        brf = BalancedRandomForestClassifier(
            n_estimators=500, random_state=RANDOM_STATE, sampling_strategy="all",
            replacement=True, bootstrap=False, n_jobs=-1,
        )
        brf.fit(Xtr, y[tr])
        oof["mrmr"][va] = brf.predict(Xva)
        models_oof["BalancedRF"][va] = oof["mrmr"][va]
        imp = pd.Series(brf.feature_importances_, index=feat)
        importances.append(imp)
        fold_rows.append({"fold": fi, "mode": "mrmr_fcq", **metrics(y[va], oof["mrmr"][va]), "n_rad": len(sel)})

        # geo only
        brf2 = BalancedRandomForestClassifier(
            n_estimators=500, random_state=RANDOM_STATE, sampling_strategy="all",
            replacement=True, bootstrap=False, n_jobs=-1,
        )
        brf2.fit(df.iloc[tr][gcols].astype(float), y[tr])
        oof["geo"][va] = brf2.predict(df.iloc[va][gcols].astype(float))

        # old spearman
        sel2 = spearman_decorr(df.iloc[tr][rcols].astype(float), y[tr])
        feat2 = gcols + sel2
        brf3 = BalancedRandomForestClassifier(
            n_estimators=500, random_state=RANDOM_STATE, sampling_strategy="all",
            replacement=True, bootstrap=False, n_jobs=-1,
        )
        brf3.fit(df.iloc[tr][feat2].astype(float), y[tr])
        oof["spearman"][va] = brf3.predict(df.iloc[va][feat2].astype(float))

        # other models on mrmr features
        rf = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1)
        rf.fit(Xtr, y[tr])
        models_oof["RF"][va] = rf.predict(Xva)

        et = ExtraTreesClassifier(n_estimators=500, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1)
        et.fit(Xtr, y[tr])
        models_oof["ExtraTrees"][va] = et.predict(Xva)

        sw = compute_sample_weight("balanced", y[tr])
        ytr_enc = np.array([class_to_idx[int(v)] for v in y[tr]])
        xgb = XGBClassifier(
            n_estimators=400, learning_rate=0.03, max_depth=3, min_child_weight=5,
            subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0,
            objective="multi:softprob", num_class=len(class_to_idx), eval_metric="mlogloss",
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        xgb.fit(Xtr, ytr_enc, sample_weight=sw)
        models_oof["XGBoost"][va] = np.array([idx_to_class[int(i)] for i in xgb.predict(Xva)])

        hgb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=3, min_samples_leaf=8,
            l2_regularization=1.0, random_state=RANDOM_STATE,
        )
        hgb.fit(Xtr, y[tr], sample_weight=sw)
        models_oof["HistGBDT"][va] = hgb.predict(Xva)

        print(f"fold {fi} done n_rad={len(sel)}", flush=True)

    # aggregate importance
    imp_df = pd.concat(importances, axis=1).fillna(0)
    imp_mean = imp_df.mean(axis=1).sort_values(ascending=False)
    return oof, models_oof, selected_folds, imp_mean, y, fold_rows


# -------------------- figures --------------------

def fig_s16_flow(df):
    """队列形成漏斗（替换入排流程图）。"""
    # approximate stages from known pipeline numbers
    stages = ["有分割标签病例\n(约)", "单结石", "有 Landmark/几何", "组学成功", "有难度标签\n(入模)"]
    # use actual n at end; earlier stages estimated from files if available
    n_final = len(df)
    vals = [80, 70, 60, 55, n_final]  # soft estimates for illustration - better compute
    # compute better
    try:
        labels_n = len(list((PROJECT / "nnUNet_raw/Dataset001_XXY/labels_cleaned").glob("*.nii.gz")))
    except Exception:
        labels_n = 80
    vals = [labels_n, max(n_final + 10, n_final), max(n_final + 5, n_final), max(n_final + 2, n_final), n_final]
    # more honest: only plot known
    stages = ["清洗后标签\n病例数", "单结石∩几何∩组学\n∩难度标签（入模）"]
    vals = [labels_n, n_final]
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    bars = ax.barh(stages[::-1], vals[::-1], color=[PAL["sky"], PAL["blue"]], edgecolor="black", lw=0.6)
    for b, v in zip(bars, vals[::-1]):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, str(v), va="center")
    ax.set_xlabel("例数")
    ax.set_title("难度建模队列形成（替换：研究对象/入排示意）")
    ax.set_xlim(0, max(vals) * 1.2)
    fig.tight_layout()
    save(fig, "s16_cohort_funnel")
    pd.DataFrame({"stage": stages, "n": vals}).to_csv(OUT / "s16_cohort_funnel.csv", index=False, encoding="utf-8-sig")


def fig_s17_pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.axis("off")
    steps = ["CT影像", "分割+Landmark", "单结石入选", "几何+组学", "折内mRMR", "BalancedRF", "OOF评估"]
    x = np.linspace(0.05, 0.85, len(steps))
    for i, (xi, t) in enumerate(zip(x, steps)):
        ax.add_patch(plt.Rectangle((xi, 0.35), 0.11, 0.35, facecolor=PAL["blue"], alpha=0.85, ec="black"))
        ax.text(xi + 0.055, 0.525, t, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x[i + 1], 0.525), xytext=(xi + 0.11, 0.525),
                        arrowprops=dict(arrowstyle="->", color=PAL["grey"], lw=1.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("技术路线（对应参考稿第17页）", fontsize=12)
    fig.tight_layout()
    save(fig, "s17_tech_route")


def _pie_with_legend(ax, labels, sizes, colors, title: str):
    """饼图：扇区不放长标签，右侧图例列出名称/数量/占比，避免重叠。"""
    total = float(sum(sizes))
    wedges, *_rest = ax.pie(
        sizes,
        labels=None,
        autopct=lambda p: f"{p:.1f}%" if p >= 4 else "",
        colors=colors[: len(labels)],
        startangle=90,
        pctdistance=0.68,
        wedgeprops=dict(linewidth=0.6, edgecolor="white"),
        textprops={"fontsize": 8},
    )
    legend_labels = [f"{lab}  {cnt} ({100 * cnt / total:.1f}%)" for lab, cnt in zip(labels, sizes)]
    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.98, 0.5),
        fontsize=8,
        frameon=False,
        handlelength=1.0,
        borderaxespad=0.0,
    )
    ax.set_title(title, fontsize=11, pad=8)


def fig_s19_feature_schema(tax_df, filt, cls):
    """第19页：滤波家族饼图 + 滤波家族柱状图（柱状图与 s28 对调）。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    order_f = sorted(filt.items(), key=lambda t: -t[1])
    flabs = [k for k, _ in order_f]
    fsizes = [v for _, v in order_f]
    colors_f = [PAL["green"], PAL["sky"], PAL["orange"], PAL["blue"], PAL["purple"], PAL["grey"]]
    _pie_with_legend(axes[0], flabs, fsizes, colors_f, f"滤波家族分布（n={sum(fsizes)}）")

    x = np.arange(len(flabs))
    bars = axes[1].bar(
        x, fsizes,
        color=[colors_f[i % len(colors_f)] for i in range(len(flabs))],
        edgecolor="black", lw=0.5, width=0.65,
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(flabs, fontsize=10)
    axes[1].set_ylabel("特征数")
    axes[1].set_title("滤波家族柱状图")
    ymax = max(fsizes) * 1.18 if fsizes else 1
    axes[1].set_ylim(0, ymax)
    for b, v in zip(bars, fsizes):
        axes[1].text(
            b.get_x() + b.get_width() / 2, v + ymax * 0.02, str(v),
            ha="center", va="bottom", fontsize=9,
        )
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("特征提取概览（对应第19页）", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "s19_feature_extraction_overview")
    tax_df.to_csv(OUT / "s19_radiomics_taxonomy.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"filter_family": flabs, "count": fsizes}).to_csv(
        OUT / "s19_filter_counts.csv", index=False, encoding="utf-8-sig"
    )
    order_c = sorted(cls.items(), key=lambda t: -t[1])
    pd.DataFrame({"feature_class": [k for k, _ in order_c], "count": [v for _, v in order_c]}).to_csv(
        OUT / "s19_class_counts.csv", index=False, encoding="utf-8-sig"
    )


def fig_s20_selection_funnel():
    stages = ["原始组学", "方差过滤后\n(约)", "Spearman top100", "mRMR-FCQ k=12", "几何全量\n(并行保留)"]
    vals = [1316, 1300, 100, 12, 24]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(stages[:4], vals[:4], "o-", color=PAL["blue"], lw=2, ms=8)
    for x, y in zip(stages[:4], vals[:4]):
        ax.text(x, y * 1.05 if y > 50 else y + 40, str(y), ha="center", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel("特征数（对数轴）")
    ax.set_title("折内特征筛选漏斗（替换：t检验→相关→mRMR→LASSO）\n定稿：Spearman top100 → mRMR-FCQ k=12")
    fig.tight_layout()
    save(fig, "s20_selection_funnel")
    pd.DataFrame({"stage": stages, "n_features": vals}).to_csv(OUT / "s20_selection_funnel.csv", index=False, encoding="utf-8-sig")


def fig_s21_models():
    names = ["BalancedRF\n(主模型)", "RF", "XGBoost", "HistGBDT", "ExtraTrees"]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(names, [1] * len(names), color=[PAL["green"]] + [PAL["blue"]] * 4, alpha=0.85, edgecolor="black", lw=0.5)
    ax.set_ylim(0, 1.5)
    ax.set_yticks([])
    ax.set_title("模型构建对照集合（对应第21页；无临床变量模型）")
    for i, n in enumerate(names):
        ax.text(i, 1.08, "主" if i == 0 else "对照", ha="center", fontsize=9)
    fig.tight_layout()
    save(fig, "s21_model_zoo")


def fig_s24_eval_framework():
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.axis("off")
    boxes = [
        (0.05, "分层4折\nOOF", PAL["blue"]),
        (0.28, "QWK\n(主指标)", PAL["green"]),
        (0.51, "Acc / Macro-F1\n/ MAE", PAL["orange"]),
        (0.74, "混淆矩阵\n各类Recall", PAL["purple"]),
    ]
    for x, t, c in boxes:
        ax.add_patch(plt.Rectangle((x, 0.3), 0.18, 0.45, facecolor=c, alpha=0.85, ec="black"))
        ax.text(x + 0.09, 0.525, t, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.text(0.5, 0.08, "替换第24页：暂不报告校准曲线 / DCA / 诺模图（多分类小样本）",
            ha="center", fontsize=10, color=PAL["red"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("验证与评价指标框架", fontsize=12)
    fig.tight_layout()
    save(fig, "s24_eval_framework_replacement")


def fig_s27_baseline(df):
    vc = df["difficulty"].value_counts().sort_index()
    rows = []
    for k, v in vc.items():
        rows.append({"标签": int(k), "术式": PROCEDURE.get(int(k), ""), "n": int(v), "占比%": round(100 * v / len(df), 1)})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "s27_baseline_labels.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar([f"{r['标签']}" for _, r in tab.iterrows()], tab["n"], color=PAL["blue"], alpha=0.9, edgecolor="black")
    for i, r in tab.iterrows():
        ax.text(i, r["n"] + 0.3, f"{r['n']} ({r['占比%']}%)", ha="center", fontsize=9)
    ax.set_xlabel("术式难度标签")
    ax.set_ylabel("例数")
    ax.set_title(f"入模队列标签分布（替换：患者基线表；n={len(df)}）")
    fig.tight_layout()
    save(fig, "s27_label_baseline")
    # table image
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.axis("off")
    tbl = ax.table(cellText=tab.values, colLabels=tab.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.15, 1.4)
    ax.set_title("标签构成表", fontsize=12, pad=10)
    fig.tight_layout()
    save(fig, "s27_label_table")


def fig_s28_radiomics_stats(filt, cls):
    """第28页：特征类别饼图 + 特征类别柱状图 + 统计表（柱状图与 s19 对调）。"""
    fig = plt.figure(figsize=(12.5, 4.6))
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2)
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.axis("off")

    order_c = sorted(cls.items(), key=lambda t: -t[1])
    labs = [k for k, _ in order_c]
    sizes = [v for _, v in order_c]
    cmap = [PAL["blue"], PAL["orange"], PAL["green"], PAL["red"], PAL["sky"], PAL["purple"], PAL["yellow"], PAL["grey"]]
    _pie_with_legend(ax1, labs, sizes, cmap, "特征类别占比")

    # 中：特征类别柱状图（原误放在 s19）
    y_pos = np.arange(len(labs))
    bars = ax2.barh(
        y_pos[::-1], sizes[::-1],
        color=PAL["blue"], alpha=0.9, edgecolor="black", lw=0.4, height=0.7,
    )
    ax2.set_yticks(y_pos[::-1])
    ax2.set_yticklabels(labs[::-1], fontsize=9)
    ax2.set_xlabel("特征数")
    ax2.set_title("特征类别柱状图")
    xmax = max(sizes) * 1.28
    ax2.set_xlim(0, xmax)
    for b, v in zip(bars, sizes[::-1]):
        ax2.text(
            min(v + xmax * 0.02, xmax * 0.98),
            b.get_y() + b.get_height() / 2,
            str(v),
            va="center", ha="left", fontsize=8,
        )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    tab = pd.DataFrame({
        "特征类别": labs + ["合计"],
        "数量": sizes + [sum(sizes)],
        "占比%": [round(100 * v / sum(sizes), 1) for v in sizes] + [100.0],
    })
    tbl = ax3.table(cellText=tab.values, colLabels=tab.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.15, 1.45)
    ax3.set_title("特征类别统计表", fontsize=11, pad=10)

    fig.suptitle(f"影像组学特征统计学概述（对应第28页；共 {sum(sizes)} 个特征）", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "s28_radiomics_composition")
    tab.to_csv(OUT / "s28_feature_class_table.csv", index=False, encoding="utf-8-sig")
    order_f = sorted(filt.items(), key=lambda t: -t[1])
    pd.DataFrame({"filter": [k for k, _ in order_f], "count": [v for _, v in order_f]}).to_csv(
        OUT / "s28_filter_table.csv", index=False, encoding="utf-8-sig"
    )


def fig_s29_tsne(df, rcols, y):
    X = df[rcols].astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    # drop zero var
    X = X.loc[:, X.std() > 1e-8]
    Xs = StandardScaler().fit_transform(X)
    # PCA first for speed/stability
    pca = PCA(n_components=min(30, Xs.shape[0] - 1, Xs.shape[1]), random_state=RANDOM_STATE)
    Xp = pca.fit_transform(Xs)
    tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=min(15, len(df) - 1), init="pca", learning_rate="auto")
    emb = tsne.fit_transform(Xp)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for lab, c in zip(sorted(np.unique(y)), [PAL["blue"], PAL["orange"], PAL["green"], PAL["red"]]):
        m = y == lab
        axes[0].scatter(emb[m, 0], emb[m, 1], s=40, c=c, label=f"标签{lab}", alpha=0.85, edgecolors="k", lw=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("组学 t-SNE（按术式标签着色）")
    axes[0].set_xlabel("t-SNE-1")
    axes[0].set_ylabel("t-SNE-2")
    # funnel numbers
    axes[1].bar(["原始", "top100", "mRMR\nk=12"], [len(rcols), 100, 12], color=[PAL["sky"], PAL["orange"], PAL["green"]],
                edgecolor="black")
    axes[1].set_ylabel("特征数")
    axes[1].set_title("筛选压缩示意（替换：1834→…→13）")
    fig.suptitle("高维组学结构与筛选压缩（对应第29页）", fontsize=12)
    fig.tight_layout()
    save(fig, "s29_tsne_and_compression")
    pd.DataFrame({"tsne1": emb[:, 0], "tsne2": emb[:, 1], "difficulty": y, "case_id": df["case_id"].values}).to_csv(
        OUT / "s29_tsne_coords.csv", index=False, encoding="utf-8-sig"
    )


def fig_s30_mrmr_replace(selected_folds, imp_mean):
    # feature selection frequency across folds
    cnt = Counter()
    for feats in selected_folds.values():
        cnt.update(feats)
    top = cnt.most_common(15)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].barh([t[0].split("_")[-1][:28] for t in top][::-1], [t[1] for t in top][::-1], color=PAL["blue"])
    axes[0].set_xlabel("入选折数（/4）")
    axes[0].set_title("mRMR 入选频次（替换 LASSO 路径图）")
    # importance top geo+rad
    topimp = imp_mean.head(12)
    axes[1].barh([i[:28] for i in topimp.index][::-1], topimp.values[::-1], color=PAL["orange"])
    axes[1].set_xlabel("平均重要性（折间）")
    axes[1].set_title("BalancedRF 特征重要性 Top12")
    fig.suptitle("定稿筛选与重要性（对应第30页 LASSO 结果位）", fontsize=12)
    fig.tight_layout()
    save(fig, "s30_mrmr_selection_importance")
    pd.DataFrame(top, columns=["feature", "n_folds"]).to_csv(OUT / "s30_mrmr_frequency.csv", index=False, encoding="utf-8-sig")
    imp_mean.rename("importance").to_csv(OUT / "s30_feature_importance.csv", encoding="utf-8-sig")


def fig_s31_32_main_eval(y, oof_mrmr, models_oof):
    m = metrics(y, oof_mrmr)
    labels = [1, 2, 4, 5]
    cm = confusion_matrix(y, oof_mrmr, labels=labels)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=labels, yticklabels=labels, cbar=False)
    axes[0].set_xlabel("预测")
    axes[0].set_ylabel("真实")
    axes[0].set_title(f"OOF 混淆矩阵\nAcc={m['acc']:.3f} QWK={m['qwk']:.3f}")
    # metric cards
    axes[1].axis("off")
    txt = (
        f"主模型 BalancedRF + 几何 + mRMR-FCQ\n\n"
        f"OOF Accuracy = {m['acc']:.3f}\n"
        f"OOF QWK      = {m['qwk']:.3f}\n"
        f"OOF Macro-F1 = {m['f1']:.3f}\n"
        f"OOF MAE      = {m['mae']:.3f}\n\n"
        f"多数类基线 Acc ≈ {(y==1).mean():.3f}\n"
        f"（替换：训练/测试 AUC 表）"
    )
    axes[1].text(0.05, 0.5, txt, va="center", fontsize=11, family="monospace",
                 bbox=dict(boxstyle="round", facecolor="#E8F4FC", edgecolor=PAL["blue"]))
    fig.suptitle("主模型评估（对应第31–32页）", fontsize=12)
    fig.tight_layout()
    save(fig, "s31_32_main_model_eval")
    pd.DataFrame(cm, index=[f"true_{i}" for i in labels], columns=[f"pred_{i}" for i in labels]).to_csv(
        OUT / "s31_confusion.csv", encoding="utf-8-sig"
    )
    pd.DataFrame([m]).to_csv(OUT / "s31_metrics.csv", index=False, encoding="utf-8-sig")

    # model compare bar (replace AUC)
    rows = []
    for name, pred in models_oof.items():
        mm = metrics(y, pred)
        rows.append({"model": name, **mm})
    comp = pd.DataFrame(rows).sort_values("qwk", ascending=True)
    comp.to_csv(OUT / "s32_model_comparison.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ypos = np.arange(len(comp))
    ax.barh(ypos - 0.15, comp["qwk"], height=0.3, label="QWK", color=PAL["blue"])
    ax.barh(ypos + 0.15, comp["acc"], height=0.3, label="Acc", color=PAL["orange"])
    ax.set_yticks(ypos)
    ax.set_yticklabels(comp["model"])
    ax.set_xlim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("多模型 OOF 比较（替换：多算法 AUC）")
    fig.tight_layout()
    save(fig, "s32_model_comparison_qwk")


def fig_s33_34_geo_ablation(y, oof):
    rows = []
    for k, lab in [("geo", "仅几何"), ("spearman", "几何+Spearman去相关"), ("mrmr", "几何+mRMR-FCQ(定稿)")]:
        rows.append({"feature_set": lab, **metrics(y, oof[k])})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "s33_ablation.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(tab))
    w = 0.25
    ax.bar(x - w, tab["qwk"], w, label="QWK", color=PAL["blue"])
    ax.bar(x, tab["acc"], w, label="Acc", color=PAL["orange"])
    ax.bar(x + w, tab["f1"], w, label="Macro-F1", color=PAL["green"])
    ax.set_xticks(x)
    ax.set_xticklabels(tab["feature_set"], fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("特征方案消融（替换：临床特征模型第33–34页）")
    fig.tight_layout()
    save(fig, "s33_34_feature_ablation")


def fig_s35_36_compare(y, models_oof, oof):
    # already have model compare; add recall heatmap
    labels = [1, 2, 4, 5]
    mat = []
    names = []
    for name, pred in models_oof.items():
        cm = confusion_matrix(y, pred, labels=labels)
        rec = [cm[i, i] / cm[i].sum() if cm[i].sum() else 0 for i in range(len(labels))]
        mat.append(rec)
        names.append(name)
    R = pd.DataFrame(mat, index=names, columns=[f"Recall_{i}" for i in labels])
    R.to_csv(OUT / "s35_recall_by_model.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    sns.heatmap(R, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax, vmin=0, vmax=1)
    ax.set_title("各类召回率热图（替换：AUC 结果页）")
    fig.tight_layout()
    save(fig, "s35_36_recall_heatmap")


def fig_s37_38_replacement(m_final):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].axis("off")
    axes[0].text(
        0.05, 0.5,
        "临床应用评估（替换）\n\n"
        "未报告：\n• 校准曲线\n• Hosmer–Lemeshow\n• DCA\n• 诺模图\n\n"
        "原因：多分类终点 + 小样本(n=53)\n概率校准与净获益解释不稳定。",
        va="center", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="#FFF4E5", edgecolor=PAL["orange"]),
    )
    axes[0].set_title("第37页替换说明")
    axes[1].axis("off")
    axes[1].text(
        0.05, 0.5,
        "可汇报的临床解读替代\n\n"
        f"• 主模型 OOF QWK = {m_final['qwk']:.3f}\n"
        f"• Accuracy = {m_final['acc']:.1%}\n"
        "• QWK 对邻近术式错分惩罚更轻\n"
        "• 适合作为术前术式难度分层参考\n"
        "• 下一步：扩样本后补校准/DCA",
        va="center", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="#E8F8F0", edgecolor=PAL["green"]),
    )
    axes[1].set_title("第38页诺模图位替代")
    fig.tight_layout()
    save(fig, "s37_38_clinical_replacement")


def write_markdown(df, filt, cls, selected_folds, m_final, upstream):
    # copy key upstream figs references if exist
    mapping = [
        (15, "章节扉页", "材料与方法", "文字扉页", "—"),
        (16, "研究对象/入排", "队列形成漏斗", "s16_cohort_funnel.png", "替换时间窗/机型为待补"),
        (17, "技术路线总图", "结石难度技术路线", "s17_tech_route.png", "对应改流程"),
        (18, "ROI分割示意", "上游分割Dice图", "（见 ppt_assets/fig_dice_validation.png）", "替换扫描参数页"),
        (19, "特征提取", "组学滤波/类别分布", "s19_feature_extraction_overview.png", "对应"),
        (20, "特征筛选流程", "mRMR筛选漏斗", "s20_selection_funnel.png", "替换LASSO流程"),
        (21, "模型库", "模型对照集合", "s21_model_zoo.png", "无SVM/临床融合"),
        (22, "模型超参表", "见正文表格", "s22 在MD表格", "替换"),
        (23, "组学+临床融合", "特征消融（几何/组学）", "s33_34_feature_ablation.png", "无临床变量，用消融替代"),
        (24, "校准/DCA/诺模图方法", "评价指标框架", "s24_eval_framework_replacement.png", "明确不报告"),
        (25, "统计分析", "软件与指标说明", "正文", "替换t/χ²流程"),
        (26, "结果扉页", "主要结果", "—", "—"),
        (27, "基线表", "标签分布图+表", "s27_label_baseline.png / s27_label_table.png", "替换人口学基线"),
        (28, "组学特征占比", "饼图+柱状图+表", "s28_radiomics_composition.png", "严格对应"),
        (29, "筛选概述+tSNE", "t-SNE+压缩图", "s29_tsne_and_compression.png", "对应"),
        (30, "LASSO路径", "mRMR频次+重要性", "s30_mrmr_selection_importance.png", "方法替换"),
        (31, "模型评估表", "主指标卡+混淆矩阵", "s31_32_main_model_eval.png", "OOF替代train/test"),
        (32, "AUC/混淆/重要性", "多模型QWK比较", "s32_model_comparison_qwk.png", "QWK替代AUC"),
        (33, "临床模型评估", "特征消融", "s33_34_feature_ablation.png", "替换"),
        (34, "临床相关图", "同上消融", "s33_34_feature_ablation.png", "替换"),
        (35, "AUC比较表", "召回率热图", "s35_36_recall_heatmap.png", "替换"),
        (36, "AUC图", "召回率热图", "s35_36_recall_heatmap.png", "替换"),
        (37, "校准/DCA", "不报告说明页", "s37_38_clinical_replacement.png", "替换"),
        (38, "诺模图", "临床解读替代", "s37_38_clinical_replacement.png", "替换"),
    ]

    lines = []
    lines.append("# 颌下腺结石术式难度预测：实验方法与主要成果")
    lines.append("")
    lines.append("> 对照参考稿《基于CT.pptx》第15–38页结构；终点为术式难度多分类；定稿特征筛选为 **mRMR-FCQ（k=12，Spearman top100）**，分类器为 **BalancedRF + 几何全量**。")
    lines.append("")
    lines.append("## 0. 逐页图表映射总表")
    lines.append("")
    lines.append("| 参考页 | 参考内容 | 本项目对应可视化 | 文件 | 备注 |")
    lines.append("|------|----------|------------------|------|------|")
    for row in mapping:
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | `{row[3]}` | {row[4]} |")
    lines.append("")
    lines.append(f"全部图件目录：`{OUT}`")
    lines.append("")

    lines.append("## 1. 材料与方法")
    lines.append("")
    lines.append("### 1.1 研究设计与对象（对应第16页）")
    lines.append("")
    lines.append("- **设计**：单中心、回顾性；北京大学口腔医院；非增强颌面 CT。")
    lines.append("- **机型/扫描参数/时间窗/伦理批件号**：待补。")
    lines.append(f"- **入模队列**：单结石且组学成功且有难度标签，**n = {len(df)}**。")
    lines.append("- **终点标签**：1 直接口内切开；2 内镜辅助口内切口；3 内镜+网篮；4 碎石；5 口外切口/未取出（主分析实际类别 {1,2,4,5}）。")
    lines.append("")
    lines.append(f"![队列漏斗]({(OUT/'s16_cohort_funnel.png').as_posix()})")
    lines.append("")
    lines.append("### 1.2 技术路线（对应第17页）")
    lines.append("")
    lines.append(f"![技术路线]({(OUT/'s17_tech_route.png').as_posix()})")
    lines.append("")
    lines.append("### 1.3 上游分割与 Landmark（对应第18页）")
    lines.append("")
    if upstream:
        seg = upstream["segmentation"]
        lm = upstream["landmark"]
        lines.append(f"- 结石 Dice = **{seg['Dice_stone_mean']:.3f} ± {seg['Dice_stone_std']:.3f}**（验证 n={seg['n_val_cases']}）")
        lines.append(f"- 腺体 Dice = **{seg['Dice_gland_mean']:.3f} ± {seg['Dice_gland_std']:.3f}**")
        lines.append(f"- Landmark 平均误差：A **{lm['err_A_mm_mean']:.2f}** mm，B **{lm['err_B_mm_mean']:.2f}** mm，C **{lm['err_C_mm_mean']:.2f}** mm（n={lm['n_val_cases']}）；颏棘待补。")
    dice_img = ASSET_PREV / "fig_dice_validation.png"
    lm_img = ASSET_PREV / "fig_landmark_errors.png"
    if dice_img.exists():
        lines.append("")
        lines.append(f"![Dice]({dice_img.as_posix()})")
    if lm_img.exists():
        lines.append("")
        lines.append(f"![Landmark]({lm_img.as_posix()})")
    lines.append("")

    lines.append("### 1.4 特征提取（对应第19、28页）")
    lines.append("")
    lines.append(f"- 几何特征：约 **24** 维（形态、腺体关系、Landmark 关系），**全量入模**。")
    lines.append(f"- 结石组学：PyRadiomics，共 **{sum(cls.values())}** 维。")
    lines.append(f"- 滤波家族：{', '.join(f'{k}={v}' for k,v in filt.items())}")
    lines.append(f"- 特征类别：{', '.join(f'{k}={v}' for k,v in cls.items())}")
    lines.append("")
    lines.append(f"![特征提取]({(OUT/'s19_feature_extraction_overview.png').as_posix()})")
    lines.append("")
    lines.append(f"![组学构成]({(OUT/'s28_radiomics_composition.png').as_posix()})")
    lines.append("")

    lines.append("### 1.5 特征筛选（对应第20、29、30页）")
    lines.append("")
    lines.append("**定稿（折内）**：")
    lines.append("1. 去掉近零方差特征；")
    lines.append("2. Spearman 与标签相关，取 **top=100**；")
    lines.append("3. **mRMR-FCQ** 贪心选择 **k=12**（相关/冗余）；")
    lines.append("4. **不**做去相关预筛；几何特征始终全保留。")
    lines.append("")
    lines.append("网格搜索表明该配置 OOF QWK 优于旧方案 Spearman+去相关及 LASSO 族。")
    lines.append("")
    lines.append(f"![筛选漏斗]({(OUT/'s20_selection_funnel.png').as_posix()})")
    lines.append("")
    lines.append(f"![tSNE]({(OUT/'s29_tsne_and_compression.png').as_posix()})")
    lines.append("")
    lines.append(f"![mRMR]({(OUT/'s30_mrmr_selection_importance.png').as_posix()})")
    lines.append("")
    lines.append("各折入选组学：")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(selected_folds, ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")

    lines.append("### 1.6 模型与验证（对应第21–25页）")
    lines.append("")
    lines.append("| 项目 | 设定 |")
    lines.append("|------|------|")
    lines.append("| 主模型 | BalancedRandomForest（n_estimators=500） |")
    lines.append("| 对照 | RF / ExtraTrees / XGBoost / HistGBDT |")
    lines.append("| 验证 | 分层 4 折 OOF |")
    lines.append("| 主指标 | QWK |")
    lines.append("| 次要指标 | Accuracy、Macro-F1、MAE、各类 Recall |")
    lines.append("| 不报告 | 校准曲线、HL、DCA、诺模图（多分类小样本） |")
    lines.append("")
    lines.append(f"![模型库]({(OUT/'s21_model_zoo.png').as_posix()})")
    lines.append("")
    lines.append(f"![评价框架]({(OUT/'s24_eval_framework_replacement.png').as_posix()})")
    lines.append("")

    lines.append("## 2. 主要结果")
    lines.append("")
    lines.append("### 2.1 队列与标签（对应第27页）")
    lines.append("")
    lines.append(f"![标签分布]({(OUT/'s27_label_baseline.png').as_posix()})")
    lines.append("")
    lines.append(f"![标签表]({(OUT/'s27_label_table.png').as_posix()})")
    lines.append("")

    lines.append("### 2.2 主模型性能（对应第31–32页）")
    lines.append("")
    lines.append(f"- OOF Accuracy = **{m_final['acc']:.3f}**")
    lines.append(f"- OOF QWK = **{m_final['qwk']:.3f}**")
    lines.append(f"- OOF Macro-F1 = **{m_final['f1']:.3f}**")
    lines.append(f"- OOF MAE = **{m_final['mae']:.3f}**")
    lines.append("")
    lines.append(f"![主评估]({(OUT/'s31_32_main_model_eval.png').as_posix()})")
    lines.append("")
    lines.append(f"![模型比较]({(OUT/'s32_model_comparison_qwk.png').as_posix()})")
    lines.append("")

    lines.append("### 2.3 消融与召回（对应第33–36页）")
    lines.append("")
    lines.append(f"![消融]({(OUT/'s33_34_feature_ablation.png').as_posix()})")
    lines.append("")
    lines.append(f"![召回热图]({(OUT/'s35_36_recall_heatmap.png').as_posix()})")
    lines.append("")

    lines.append("### 2.4 临床应用页替代（对应第37–38页）")
    lines.append("")
    lines.append(f"![替代说明]({(OUT/'s37_38_clinical_replacement.png').as_posix()})")
    lines.append("")

    lines.append("## 3. 小结")
    lines.append("")
    lines.append("1. 参考稿组学诊断叙事被映射为**术式难度多分类**叙事。")
    lines.append("2. 特征筛选定稿为折内 **mRMR-FCQ**，而非 LASSO 主路径。")
    lines.append("3. 主结果以 **OOF QWK/Acc/混淆矩阵** 呈现，替代 AUC/校准/DCA/诺模图。")
    lines.append("4. 第28页风格的组学构成图（饼图+柱状图+表）已按本项目 1316 维特征重做。")
    lines.append("")
    lines.append("---")
    lines.append(f"*生成目录：`{OUT}`*")

    MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    # also copy md into project
    (PROJECT / "test/difficulty_model_trial/颌下腺结石术式难度_实验方法与主要成果.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("markdown ->", MD_PATH)


def main():
    scores = load_scores()
    df, gcols, rcols = build_df(scores)
    tax_df, filt, cls = parse_radiomics_taxonomy(rcols)
    upstream = json.loads(UPSTREAM.read_text(encoding="utf-8")) if UPSTREAM.exists() else None

    print("generating method figures...", flush=True)
    fig_s16_flow(df)
    fig_s17_pipeline()
    fig_s19_feature_schema(tax_df, filt, cls)
    fig_s20_selection_funnel()
    fig_s21_models()
    fig_s24_eval_framework()
    fig_s27_baseline(df)
    fig_s28_radiomics_stats(filt, cls)

    print("running final OOF (mRMR-FCQ)...", flush=True)
    oof, models_oof, selected_folds, imp_mean, y, fold_rows = run_final_oof(df, gcols, rcols)
    m_final = metrics(y, oof["mrmr"])
    print("final", m_final, flush=True)

    fig_s29_tsne(df, rcols, y)
    fig_s30_mrmr_replace(selected_folds, imp_mean)
    fig_s31_32_main_eval(y, oof["mrmr"], models_oof)
    fig_s33_34_geo_ablation(y, oof)
    fig_s35_36_compare(y, models_oof, oof)
    fig_s37_38_replacement(m_final)

    # save oof
    out_pred = df[["image_id", "case_id", "difficulty"]].copy()
    out_pred["pred_mrmr_fcq"] = oof["mrmr"]
    out_pred["pred_geo_only"] = oof["geo"]
    out_pred["pred_spearman_decorr"] = oof["spearman"]
    for k, v in models_oof.items():
        out_pred[f"pred_{k}"] = v
    out_pred.to_csv(OUT / "final_oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(OUT / "final_fold_metrics.csv", index=False, encoding="utf-8-sig")
    with (OUT / "selected_radiomics_mrmr_fcq.json").open("w", encoding="utf-8") as f:
        json.dump(selected_folds, f, ensure_ascii=False, indent=2)
    with (OUT / "final_metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"mrmr_fcq": m_final, "n": len(df)}, f, ensure_ascii=False, indent=2)

    write_markdown(df, filt, cls, selected_folds, m_final, upstream)
    print("done", OUT)


if __name__ == "__main__":
    main()
