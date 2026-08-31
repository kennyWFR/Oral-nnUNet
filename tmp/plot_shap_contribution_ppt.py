# -*- coding: utf-8 -*-
"""Dual-panel SHAP contribution figure (geo / radiomics) for 0830 PPT."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.ensemble import BalancedRandomForestClassifier
from matplotlib import font_manager
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_feature_mode_model_sweep as base
import shap_figures_v2 as sv2

PROJECT = base.PROJECT
OUT = Path(r"C:\Users\Junbo\Desktop\0830 ppt图片")
DATA = PROJECT / "test" / "difficulty_model_trial" / "ppt_data"
LABELS = [1, 2, 4, 5]
CLASS_NAME = {
    1: "1 口内切开",
    2: "2 内镜辅助",
    4: "4 碎石",
    5: "5 口外/未取",
}
BLUE = "#0072B2"
ORANGE = "#E69F00"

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


def shap_by_class(model, X_test) -> dict[int, np.ndarray]:
    explainer = shap.TreeExplainer(model)
    shap_raw = explainer.shap_values(X_test)
    if isinstance(shap_raw, list):
        out = {int(c): np.asarray(sv) for c, sv in zip(model.classes_, shap_raw)}
    else:
        arr = np.asarray(shap_raw)
        if arr.ndim != 3:
            raise RuntimeError(f"Unexpected shap shape: {arr.shape}")
        if arr.shape[1] == X_test.shape[1] and arr.shape[2] == len(model.classes_):
            out = {int(c): arr[:, :, i] for i, c in enumerate(model.classes_)}
        elif arr.shape[0] == len(model.classes_):
            out = {int(c): arr[i] for i, c in enumerate(model.classes_)}
        else:
            raise RuntimeError(f"Unexpected shap shape: {arr.shape}")
    for c, sv in list(out.items()):
        if sv.shape != X_test.shape:
            if sv.T.shape == X_test.shape:
                out[c] = sv.T
            else:
                raise RuntimeError(f"class {c} shap {sv.shape} vs X {X_test.shape}")
    return out


def compute_importance() -> tuple[pd.DataFrame, dict]:
    base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_模型识别单结石"
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    df = df[df["difficulty"].isin(LABELS)].reset_index(drop=True)
    y = df["difficulty"]
    X_all = df[geo_cols + rad_cols]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y, test_size=0.3, stratify=y, random_state=base.RANDOM_STATE
    )
    selected_rad = base.select_mrmr_fcq(X_tr[rad_cols].astype(float), y_tr.to_numpy())
    feat = geo_cols + selected_rad
    X_train = X_tr[feat].astype(float)
    X_test = X_te[feat].astype(float)
    model = BalancedRandomForestClassifier(
        n_estimators=500,
        random_state=base.RANDOM_STATE,
        sampling_strategy="all",
        replacement=True,
        bootstrap=False,
        n_jobs=-1,
    )
    model.fit(X_train, y_tr)
    by_c = shap_by_class(model, X_test)
    cols = {CLASS_NAME[int(c)]: np.abs(by_c[int(c)]).mean(axis=0) for c in model.classes_}
    imp = pd.DataFrame(cols, index=feat)
    imp["row_sum"] = imp.sum(axis=1)
    imp["feature_type"] = ["几何" if i in set(geo_cols) else "组学" for i in imp.index]
    imp["label"] = sv2.make_unique_labels(imp.index.tolist())
    meta = {
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "dist": {int(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "n_geo": len(geo_cols),
        "n_rad_selected": len(selected_rad),
        "selected_radiomics": selected_rad,
        "model": "BalancedRandomForestClassifier",
        "cohort": "模型识别单结石，去掉难度3",
        "metric": "sum over classes of mean(|SHAP|) on held-out test",
    }
    return imp.sort_values("row_sum", ascending=False), meta


def style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel(r"$\sum_c\,\mathrm{mean}(|\mathrm{SHAP}_c|)$", fontsize=10)


def plot_split(imp: pd.DataFrame, stem: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 7.2), sharex=False)
    specs = [
        ("几何", "几何特征总体贡献", BLUE),
        ("组学", "组学特征总体贡献", ORANGE),
    ]
    for ax, (ftype, title, color) in zip(axes, specs):
        sub = imp[imp["feature_type"] == ftype].sort_values("row_sum", ascending=True)
        ax.barh(sub["label"], sub["row_sum"], color=color, height=0.72, zorder=2)
        ranks = sub["row_sum"].rank(ascending=False).astype(int)
        pad = 0.012 * max(sub["row_sum"].max(), 1e-6)
        for y, val, r in zip(range(len(sub)), sub["row_sum"], ranks):
            ax.text(val + pad, y, f"#{int(r)}", va="center", ha="left", fontsize=7.5, color="#333333")
        ax.set_title(title, fontsize=12, pad=8)
        style_ax(ax)
        ax.set_xlim(0, sub["row_sum"].max() * 1.18)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    plt.close(fig)


def plot_stacked(imp: pd.DataFrame, stem: Path) -> None:
    class_cols = [c for c in imp.columns if c not in {"row_sum", "feature_type", "label"}]
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 7.2))
    for ax, ftype, title in zip(
        axes, ["几何", "组学"], ["几何特征（按术式堆叠）", "组学特征（按术式堆叠）"]
    ):
        sub = imp[imp["feature_type"] == ftype].sort_values("row_sum", ascending=True)
        bottom = np.zeros(len(sub))
        for i, col in enumerate(class_cols):
            ax.barh(sub["label"], sub[col], left=bottom, color=palette[i],
                    label=col, height=0.72)
            bottom += sub[col].to_numpy()
        ax.set_title(title, fontsize=12, pad=8)
        style_ax(ax)
        ax.set_xlabel("mean(|SHAP value|)", fontsize=10)
        if ftype == "组学":
            ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout(w_pad=2.4)
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    imp, meta = compute_importance()
    imp.to_csv(DATA / "shap_mean_abs_by_class.csv", encoding="utf-8-sig")
    (DATA / "shap_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_split(imp, OUT / "特征贡献_几何组学")
    plot_stacked(imp, OUT / "特征贡献_按术式堆叠")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(imp[["label", "feature_type", "row_sum"]].head(12).to_string())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
