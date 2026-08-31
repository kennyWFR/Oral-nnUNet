# -*- coding: utf-8 -*-
"""Grouped training on model-single stones, classes 1/2/4/5 only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_difficulty_optimization_sweep as opt
import run_drop_class3 as d3
import run_feature_mode_model_sweep as base

base.DIFFICULTY_FILE = base.PROJECT / "asset" / "难度评分_模型识别单结石"
OUT = base.PROJECT / "test" / "difficulty_model_trial" / "exp_model_single_no3_groups"
LABELS = [1, 2, 4, 5]
RANK = {1: 0, 2: 1, 4: 2, 5: 3}
PARAMS = opt.DEFAULT_PARAMS
RANDOM_STATE = 42


def rank_qwk(y, pred) -> float:
    yr = np.array([RANK[int(v)] for v in y])
    pr = np.array([RANK[int(v)] for v in pred])
    return float(cohen_kappa_score(yr, pr, weights="quadratic"))


def pack(y, pred, tag, architecture, extra=None):
    row = d3.extra4(y, pred)
    row["QWK_raw_labels"] = row["QWK"]
    row["QWK_rank"] = rank_qwk(y, pred)
    row["tag"] = tag
    row["architecture"] = architecture
    if extra:
        row.update(extra)
    return row


def oof_need_more(df, y, skf, geo_cols, rad_cols, mode, model_name, params):
    """1 vs {2,4,5}; then 2 vs {4,5}; then 4 vs 5."""
    pred = np.full(len(df), -1)
    for tr, va in skf.split(df, y):
        y1 = np.array([1 if y[i] == 1 else 0 for i in tr])
        feat = opt.stage_features(df, tr, y1, geo_cols, rad_cols, mode)
        p1 = opt.fit_predict(model_name, params, df.iloc[tr][feat].astype(float), y1, df.iloc[va][feat].astype(float))

        tr245 = [i for i in tr if y[i] in (2, 4, 5)]
        if tr245:
            y2 = np.array([2 if y[i] == 2 else 4 for i in tr245])
            feat2 = opt.stage_features(df, tr245, y2, geo_cols, rad_cols, mode)
            p2 = opt.fit_predict(
                model_name, params,
                df.iloc[tr245][feat2].astype(float), y2,
                df.iloc[va][feat2].astype(float),
            )
        else:
            p2 = np.full(len(va), 2)

        tr45 = [i for i in tr if y[i] in (4, 5)]
        if tr45:
            feat3 = opt.stage_features(df, tr45, y[tr45], geo_cols, rad_cols, mode)
            p3 = opt.fit_predict(
                model_name, params,
                df.iloc[tr45][feat3].astype(float), y[tr45],
                df.iloc[va][feat3].astype(float),
            )
        else:
            p3 = np.full(len(va), 4)

        for j, idx in enumerate(va):
            if p1[j] == 1:
                pred[idx] = 1
            elif p2[j] == 2:
                pred[idx] = 2
            else:
                pred[idx] = int(p3[j])
    return pred


def oof_binary_low_high(df, y, skf, geo_cols, rad_cols, mode, model_name, params):
    """Only {1,2} vs {4,5}; map back to majority of each bucket for 4-class report."""
    pred = np.full(len(df), -1)
    y_c = np.array([1 if v in (1, 2) else 4 for v in y])
    for tr, va in skf.split(df, y):
        feat = opt.stage_features(df, tr, y_c[tr], geo_cols, rad_cols, mode)
        pc = opt.fit_predict(
            model_name, params,
            df.iloc[tr][feat].astype(float), y_c[tr],
            df.iloc[va][feat].astype(float),
        )
        pred[va] = pc
    return pred, y_c


def subset_oof(df, y, mask, skf_labels, geo_cols, rad_cols, mode, model_name, params):
    idx = np.flatnonzero(mask)
    sub = df.iloc[idx].reset_index(drop=True)
    ys = y[idx]
    n_splits = min(5, int(pd.Series(ys).value_counts().min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    pred = opt.oof_flat(sub, ys, skf, geo_cols, rad_cols, mode, model_name, params)
    return idx, ys, pred


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    df = df[df["difficulty"].isin(LABELS)].reset_index(drop=True)
    y = df["difficulty"].to_numpy()
    n_splits, note = base.choose_n_splits(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    print(f"n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))} {note}", flush=True)

    rows = []
    store = {}

    def add(tag, architecture, pred, extra=None):
        row = pack(y, pred, tag, architecture, extra)
        rows.append(row)
        store[tag] = pred
        print(
            f"{tag}: macroF1={row['Macro-F1']:.3f} microF1={row['Micro-F1']:.3f} "
            f"QWKraw={row['QWK_raw_labels']:.3f} QWKrank={row['QWK_rank']:.3f} "
            f"kappa={row['Kappa']:.3f} r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} "
            f"r4={row['recall_4']:.2f} r5={row['recall_5']:.2f}",
            flush=True,
        )
        return row

    for mode in ("geo_rad", "geo_only"):
        for model_name in ("BalancedRF", "HistGBDT"):
            params = PARAMS[model_name]
            pred = opt.oof_flat(df, y, skf, geo_cols, rad_cols, mode, model_name, params)
            add(f"flat_{mode}_{model_name}", "flat_4class", pred)

            pred = opt.oof_cascade_low_high(df, y, skf, geo_cols, rad_cols, mode, model_name, params)
            add(f"cascade12_vs_45_{mode}_{model_name}", "cascade_12_vs_45", pred)

            pred = oof_need_more(df, y, skf, geo_cols, rad_cols, mode, model_name, params)
            add(f"cascade_1_then_2_then_45_{mode}_{model_name}", "cascade_1_then_245", pred)

    # binary low vs high (not 4-class)
    pred_b, y_c = oof_binary_low_high(
        df, y, skf, geo_cols, rad_cols, "geo_rad", "BalancedRF", PARAMS["BalancedRF"]
    )
    acc_lh = float((pred_b == y_c).mean())
    f1_lh = float(f1_score(y_c, pred_b, average="macro"))
    print(f"binary {{1,2}} vs {{4,5}}: acc={acc_lh:.3f} macroF1={f1_lh:.3f}", flush=True)

    # oracle subset heads
    for name, mask, labs in (
        ("oracle_1vs2", np.isin(y, [1, 2]), [1, 2]),
        ("oracle_4vs5", np.isin(y, [4, 5]), [4, 5]),
    ):
        idx, ys, pred = subset_oof(
            df, y, mask, y, geo_cols, rad_cols, "geo_rad", "BalancedRF", PARAMS["BalancedRF"]
        )
        acc = float((pred == ys).mean())
        f1 = float(f1_score(ys, pred, average="macro"))
        print(f"{name} n={len(ys)} acc={acc:.3f} macroF1={f1:.3f} cm=\n",
              __import__("sklearn.metrics", fromlist=["confusion_matrix"]).confusion_matrix(ys, pred, labels=labs),
              flush=True)
        pd.DataFrame({"case_id": df.iloc[idx]["case_id"].to_numpy(), "y_true": ys, "y_pred": pred}).to_csv(
            OUT / f"{name}_oof.csv", index=False
        )

    log = pd.DataFrame(rows).sort_values(["Macro-F1", "QWK_rank"], ascending=False)
    log.to_csv(OUT / "leaderboard.csv", index=False, encoding="utf-8-sig")
    best = log.iloc[0]
    pred = store[best["tag"]]
    d3.plot_cm4(y, pred, f"分组最佳 · {best['tag']}  (n={len(df)})", OUT / "best_confusion")
    pd.DataFrame({"case_id": df["case_id"], "y_true": y, **{k: v for k, v in store.items()}}).to_csv(
        OUT / "all_oof.csv", index=False
    )
    (OUT / "best_trial.json").write_text(
        json.dumps({**best.to_dict(), "binary_12_vs_45_acc": acc_lh, "binary_12_vs_45_macroF1": f1_lh},
                   ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print("\n===== TOP =====")
    print(log[["tag", "Macro-F1", "Micro-F1", "QWK_raw_labels", "QWK_rank", "Kappa",
               "recall_1", "recall_2", "recall_4", "recall_5"]].head(8).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
