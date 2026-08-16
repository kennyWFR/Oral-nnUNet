# -*- coding: utf-8 -*-
"""
折内 mRMR / LASSO 参数网格 vs 现方案（Spearman+去相关）。

协议固定：
  BalancedRF + 几何全量 + 分层 4 折 OOF
主指标：OOF QWK
不做 1vs2。
"""
from __future__ import annotations

import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "test" / "difficulty_model_trial"
DIFFICULTY_FILE = PROJECT / "asset" / "难度评分"
GEO_CSV = OUT / "scored_single_stone_geometry.csv"
RAD_CSV = OUT / "scored_single_stone_radiomics.csv"
RANDOM_STATE = 42
N_SPLITS = 4
PREFIX = "grid_rad_select_mrmr_lasso_strat4"

GEO_FEATURE_COLS = [
    "volume_mm3",
    "surface_area_mm2",
    "equivalent_diameter_mm",
    "max_feret_diameter_mm",
    "major_axis_length_mm",
    "minor_axis_length_mm",
    "axis_ratio_major_minor",
    "bbox_length_x_mm",
    "bbox_length_y_mm",
    "bbox_length_z_mm",
    "bbox_diagonal_mm",
    "sphericity",
    "compactness",
    "centroid_x_mm",
    "centroid_y_mm",
    "centroid_z_mm",
    "extraction_distance_mm",
    "min_surface_dist_voxels",
    "max_surface_dist_voxels",
    "vertical_distance_mm",
    "lr_line_distance_mm",
    "foot_to_left_mm",
    "foot_to_right_mm",
    "foot_lr_mid_offset_ratio",
]
META = {
    "image_id",
    "case_id",
    "stone_id",
    "stone_count_in_image",
    "centroid_i",
    "centroid_j",
    "centroid_k",
    "volume_voxels",
    "radiomics_status",
    "difficulty",
    "relation",
}


def load_scores() -> dict[str, int]:
    scores: dict[str, int] = {}
    for line in DIFFICULTY_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            scores[parts[0]] = int(parts[1])
    return scores


def build_dataset(scores: dict[str, int]):
    geo = pd.read_csv(GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    geo_cols = [c for c in GEO_FEATURE_COLS if c in geo.columns]
    rad = pd.read_csv(RAD_CSV)
    rad = rad[(rad["radiomics_status"] == "ok") & (rad["stone_count_in_image"] == 1)].copy()
    rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)
    rad_cols = [c for c in rad.columns if c not in META and c not in GEO_FEATURE_COLS]
    df = geo[["image_id", "case_id", "stone_id"] + geo_cols].merge(
        rad[["case_id", "stone_id"] + rad_cols], on=["case_id", "stone_id"], how="inner"
    )
    df["difficulty"] = df["case_id"].map(scores)
    df = df[df["difficulty"].notna()].copy()
    df["difficulty"] = df["difficulty"].astype(int)
    return df, geo_cols, rad_cols


def _drop_constant(X: pd.DataFrame) -> pd.DataFrame:
    return X.loc[:, X.std(numeric_only=True) > 1e-8].copy()


def _spearman_scores(X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for col in X.columns:
        rho, _ = spearmanr(X[col].to_numpy(), y)
        out[col] = float(abs(rho)) if np.isfinite(rho) else 0.0
    return out


def _decorr_greedy(X: pd.DataFrame, ranked: list[str], max_k: int, corr_th: float) -> list[str]:
    selected: list[str] = []
    for col in ranked:
        if len(selected) >= max_k:
            break
        if not selected or all(abs(X[col].corr(X[s])) <= corr_th for s in selected):
            selected.append(col)
    return selected


def _pad(selected: list[str], ranked: list[str], min_k: int) -> list[str]:
    out = list(selected)
    for c in ranked:
        if c not in out:
            out.append(c)
        if len(out) >= min_k:
            break
    return out


def _prefilter(X: pd.DataFrame, y: np.ndarray, top_n: int | None) -> tuple[pd.DataFrame, list[str]]:
    X = _drop_constant(X)
    scores = _spearman_scores(X, y)
    ranked = [c for c, _ in sorted(scores.items(), key=lambda t: t[1], reverse=True)]
    if top_n is not None and X.shape[1] > top_n:
        ranked = ranked[:top_n]
        X = X[ranked]
    return X, ranked


def select_spearman_decorr(X, y, max_k=10, min_k=5, corr_th=0.95, prefilter_top=None):
    X, ranked = _prefilter(X, y, prefilter_top)
    if X.shape[1] == 0:
        return []
    min_k = min(min_k, max_k, X.shape[1])
    selected = _decorr_greedy(X, ranked, max_k, corr_th)
    if len(selected) < min_k:
        selected = _pad(selected, ranked, min_k)
    return selected[:max_k]


def select_mrmr(X, y, k=10, min_k=5, variant="fcd", prefilter_top=200, decorr_max=None, corr_th=0.95):
    X, ranked = _prefilter(X, y, prefilter_top)
    if X.shape[1] == 0:
        return []
    if decorr_max is not None:
        keep = _decorr_greedy(X, ranked, decorr_max, corr_th)
        if len(keep) < min_k:
            keep = _pad(keep, ranked, min_k)
        X = X[keep]
        ranked = [c for c in ranked if c in keep]
    rel = _spearman_scores(X, y)
    k = min(k, X.shape[1])
    min_k = min(min_k, k)
    remaining = list(X.columns)
    selected: list[str] = []
    first = max(remaining, key=lambda c: rel[c])
    selected.append(first)
    remaining.remove(first)
    corr = X.corr().abs().fillna(0.0)
    while len(selected) < k and remaining:
        best, best_score = None, -1e18
        for c in remaining:
            red = float(corr.loc[c, selected].mean()) if selected else 0.0
            if variant == "fcq":
                score = rel[c] / (red + 1e-8)
            else:
                score = rel[c] - red
            if score > best_score:
                best_score = score
                best = c
        selected.append(best)
        remaining.remove(best)
    if len(selected) < min_k:
        selected = _pad(selected, ranked, min_k)
    return selected[:k]


def select_lasso(
    X,
    y,
    max_k=10,
    min_k=5,
    prefilter_top=200,
    decorr_max=None,
    corr_th=0.95,
    Cs=None,
    cv_inner=None,
):
    X, ranked = _prefilter(X, y, prefilter_top)
    if X.shape[1] == 0:
        return []
    if decorr_max is not None:
        keep = _decorr_greedy(X, ranked, decorr_max, corr_th)
        if len(keep) < min_k:
            keep = _pad(keep, ranked, min_k)
        X = X[keep]
        ranked = [c for c in ranked if c in keep]

    Xn = X.replace([np.inf, -np.inf], np.nan).fillna(X.median(numeric_only=True))
    Xs = StandardScaler().fit_transform(Xn.to_numpy(dtype=float))
    _, counts = np.unique(y, return_counts=True)
    inner_cv = cv_inner if cv_inner is not None else max(2, min(3, int(counts.min())))
    if Cs is None:
        Cs = np.logspace(-3, 1, 8)

    clf = LogisticRegressionCV(
        Cs=Cs,
        cv=inner_cv,
        penalty="l1",
        solver="saga",
        scoring="neg_log_loss",
        max_iter=4000,
        tol=1e-3,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
    )
    clf.fit(Xs, y)
    importance = np.abs(clf.coef_).sum(axis=0)
    order = np.argsort(-importance)
    nz = [Xn.columns[i] for i in order if importance[i] > 1e-8]
    if len(nz) >= min_k:
        return nz[:max_k]
    return ranked[:max_k]


def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def fit_brf(X_tr, y_tr, X_va):
    m = BalancedRandomForestClassifier(
        n_estimators=500,
        random_state=RANDOM_STATE,
        sampling_strategy="all",
        replacement=True,
        bootstrap=False,
        n_jobs=-1,
    )
    m.fit(X_tr, y_tr)
    return m.predict(X_va).astype(int)


def build_grid() -> list[dict]:
    configs: list[dict] = []

    # ---- baseline family: Spearman + decorr ----
    for max_k, corr_th in itertools.product([5, 8, 10, 12, 15], [0.90, 0.95]):
        configs.append(
            {
                "family": "spearman_decorr",
                "name": f"spearman_decorr|k{max_k}|th{corr_th:.2f}",
                "params": {
                    "max_k": max_k,
                    "min_k": min(5, max_k),
                    "corr_th": corr_th,
                    "prefilter_top": None,
                },
            }
        )
    # current default explicit alias
    configs.append(
        {
            "family": "spearman_decorr",
            "name": "spearman_decorr|CURRENT_k10_th0.95",
            "params": {"max_k": 10, "min_k": 5, "corr_th": 0.95, "prefilter_top": None},
            "is_current": True,
        }
    )

    # ---- mRMR grid ----
    for k, variant, top, decorr_max, corr_th in itertools.product(
        [5, 8, 10, 12, 15],
        ["fcd", "fcq"],
        [100, 200, 300],
        [None, 40],
        [0.95],
    ):
        # skip redundant decorr×corr when decorr is None
        tag_d = "nodecorr" if decorr_max is None else f"decorr{decorr_max}"
        configs.append(
            {
                "family": "mrmr",
                "name": f"mrmr|{variant}|k{k}|top{top}|{tag_d}|th{corr_th:.2f}",
                "params": {
                    "k": k,
                    "min_k": min(5, k),
                    "variant": variant,
                    "prefilter_top": top,
                    "decorr_max": decorr_max,
                    "corr_th": corr_th,
                },
            }
        )

    # ---- LASSO grid ----
    cs_grids = {
        "Cs_fine_neg3_1": list(np.logspace(-3, 1, 8)),
        "Cs_wide_neg4_2": list(np.logspace(-4, 2, 10)),
        "Cs_tight_neg2_0": list(np.logspace(-2, 0, 6)),
    }
    for max_k, top, decorr_max, cs_name in itertools.product(
        [5, 8, 10, 12, 15],
        [100, 200, 300],
        [None, 40],
        list(cs_grids.keys()),
    ):
        # prune: only run wide Cs on top=200 to limit cost
        if cs_name == "Cs_wide_neg4_2" and top != 200:
            continue
        if cs_name == "Cs_tight_neg2_0" and top == 300 and decorr_max is None:
            continue
        tag_d = "nodecorr" if decorr_max is None else f"decorr{decorr_max}"
        configs.append(
            {
                "family": "lasso",
                "name": f"lasso|k{max_k}|top{top}|{tag_d}|{cs_name}",
                "params": {
                    "max_k": max_k,
                    "min_k": min(5, max_k),
                    "prefilter_top": top,
                    "decorr_max": decorr_max,
                    "corr_th": 0.95,
                    "Cs": cs_grids[cs_name],
                    "cs_name": cs_name,
                },
            }
        )

    # deduplicate by name
    seen = set()
    uniq = []
    for c in configs:
        if c["name"] in seen:
            continue
        seen.add(c["name"])
        uniq.append(c)
    return uniq


def select_for_config(cfg: dict, X: pd.DataFrame, y: np.ndarray) -> list[str]:
    fam = cfg["family"]
    p = cfg["params"]
    if fam == "spearman_decorr":
        return select_spearman_decorr(X, y, **{k: v for k, v in p.items() if k != "cs_name"})
    if fam == "mrmr":
        return select_mrmr(X, y, **p)
    if fam == "lasso":
        kw = {k: v for k, v in p.items() if k != "cs_name"}
        return select_lasso(X, y, **kw)
    raise ValueError(fam)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    df, geo_cols, rad_cols = build_dataset(scores)
    y = df["difficulty"].to_numpy()
    configs = build_grid()
    print(f"入模 n={len(df)}  dist={dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"网格配置数: {len(configs)}")
    print("协议: BalancedRF + geo + 折内筛选 | Stratified 4-fold | 主指标 OOF QWK", flush=True)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(skf.split(df, y))

    # Precompute nothing heavy; run config loop
    summary_rows = []
    fold_rows = []
    t0 = time.time()

    for ci, cfg in enumerate(configs, start=1):
        oof = np.full(len(df), -1, dtype=int)
        n_rads = []
        fold_qwks = []
        t_cfg = time.time()
        try:
            for fold_idx, (tr, va) in enumerate(folds, start=1):
                selected = select_for_config(cfg, df.iloc[tr][rad_cols].astype(float), y[tr])
                n_rads.append(len(selected))
                feat = geo_cols + selected
                pred = fit_brf(
                    df.iloc[tr][feat].astype(float),
                    y[tr],
                    df.iloc[va][feat].astype(float),
                )
                oof[va] = pred
                m = metrics(y[va], pred)
                fold_qwks.append(m["qwk"])
                fold_rows.append(
                    {
                        "config": cfg["name"],
                        "family": cfg["family"],
                        "fold": fold_idx,
                        "n_rad": len(selected),
                        "val_qwk": m["qwk"],
                        "val_accuracy": m["accuracy"],
                        "val_macro_f1": m["macro_f1"],
                    }
                )
            m = metrics(y, oof)
            row = {
                "config": cfg["name"],
                "family": cfg["family"],
                "is_current": bool(cfg.get("is_current", False)),
                "oof_qwk": m["qwk"],
                "oof_accuracy": m["accuracy"],
                "oof_macro_f1": m["macro_f1"],
                "oof_mae": m["mae"],
                "mean_n_rad": float(np.mean(n_rads)),
                "mean_fold_qwk": float(np.mean(fold_qwks)),
                "elapsed_sec": round(time.time() - t_cfg, 2),
                "params_json": json.dumps(cfg["params"], ensure_ascii=False, default=float),
            }
            summary_rows.append(row)
            print(
                f"[{ci}/{len(configs)}] {cfg['name']}: "
                f"QWK={m['qwk']:.4f} Acc={m['accuracy']:.4f} "
                f"n_rad≈{np.mean(n_rads):.1f} ({row['elapsed_sec']}s)",
                flush=True,
            )
        except Exception as e:
            print(f"[{ci}/{len(configs)}] FAIL {cfg['name']}: {e}", flush=True)
            summary_rows.append(
                {
                    "config": cfg["name"],
                    "family": cfg["family"],
                    "is_current": bool(cfg.get("is_current", False)),
                    "oof_qwk": np.nan,
                    "oof_accuracy": np.nan,
                    "oof_macro_f1": np.nan,
                    "oof_mae": np.nan,
                    "mean_n_rad": np.nan,
                    "mean_fold_qwk": np.nan,
                    "elapsed_sec": round(time.time() - t_cfg, 2),
                    "params_json": json.dumps(cfg["params"], ensure_ascii=False, default=float),
                    "error": str(e),
                }
            )

    summary = pd.DataFrame(summary_rows).sort_values(
        ["oof_qwk", "oof_accuracy"], ascending=False
    )
    summary.to_csv(OUT / f"{PREFIX}_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(
        OUT / f"{PREFIX}_fold_metrics.csv", index=False, encoding="utf-8-sig"
    )

    # family best + vs current
    current = summary[summary["is_current"] == True]
    if len(current) == 0:
        current = summary[summary["config"].str.contains("CURRENT", na=False)]
    current_qwk = float(current.iloc[0]["oof_qwk"]) if len(current) else np.nan
    current_name = str(current.iloc[0]["config"]) if len(current) else "N/A"

    best_overall = summary.dropna(subset=["oof_qwk"]).iloc[0]
    family_best = (
        summary.dropna(subset=["oof_qwk"])
        .sort_values(["family", "oof_qwk"], ascending=[True, False])
        .groupby("family", as_index=False)
        .first()
    )
    family_best.to_csv(OUT / f"{PREFIX}_family_best.csv", index=False, encoding="utf-8-sig")

    verdict = {
        "n_configs": len(configs),
        "n_samples": int(len(df)),
        "current_config": current_name,
        "current_oof_qwk": current_qwk,
        "best_config": best_overall["config"],
        "best_family": best_overall["family"],
        "best_oof_qwk": float(best_overall["oof_qwk"]),
        "best_oof_accuracy": float(best_overall["oof_accuracy"]),
        "delta_qwk_vs_current": float(best_overall["oof_qwk"] - current_qwk)
        if np.isfinite(current_qwk)
        else None,
        "recommend": str(best_overall["config"])
        if float(best_overall["oof_qwk"]) > current_qwk + 1e-6
        else current_name,
        "elapsed_total_sec": round(time.time() - t0, 1),
        "family_best": family_best[
            ["family", "config", "oof_qwk", "oof_accuracy"]
        ].to_dict(orient="records"),
    }
    (OUT / f"{PREFIX}_verdict.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n===== 各族最佳（按 OOF QWK）=====")
    print(family_best[["family", "config", "oof_qwk", "oof_accuracy", "mean_n_rad"]].to_string(index=False))
    print("\n===== TOP 10 =====")
    print(
        summary.head(10)[
            ["config", "family", "oof_qwk", "oof_accuracy", "oof_macro_f1", "is_current"]
        ].to_string(index=False)
    )
    print("\n===== 结论 =====")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(f"\n写入: {OUT / (PREFIX + '_summary.csv')}")


if __name__ == "__main__":
    main()
