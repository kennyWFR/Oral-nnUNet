# -*- coding: utf-8 -*-
"""Train/eval only classes 1,2,4,5 on human single-stone data (drop difficulty 3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_difficulty_optimization_sweep as opt
import run_feature_mode_model_sweep as base

# Defaults; override before main() for other cohorts.
base.DIFFICULTY_FILE = base.PROJECT / "asset" / "难度评分_人工识别单结石"
OUT = base.PROJECT / "test" / "difficulty_model_trial" / "exp_human_single_no3"
COHORT = "人工单结石"
LABELS = [1, 2, 4, 5]
RANDOM_STATE = 42


def plot_cm4(y, pred, title, stem: Path):
    cm = confusion_matrix(y, pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(cm, index=[f"true_{k}" for k in LABELS], columns=[f"pred_{k}" for k in LABELS]).to_csv(
        stem.with_name(stem.name + "_counts.csv")
    )


def extra4(y, pred) -> dict:
    y = np.asarray(y)
    pred = np.asarray(pred)
    m12 = np.isin(y, [1, 2])
    out = {
        "recall_1": opt.recall_of(y, pred, 1),
        "recall_2": opt.recall_of(y, pred, 2),
        "recall_4": opt.recall_of(y, pred, 4),
        "recall_5": opt.recall_of(y, pred, 5),
        "acc_12": float((pred[m12] == y[m12]).mean()) if m12.any() else np.nan,
        "swap_12": int(((y == 1) & (pred == 2)).sum() + ((y == 2) & (pred == 1)).sum()),
        "n": int(len(y)),
        "n_pred_as_3": int((pred == 3).sum()),
    }
    out.update(base.metrics(y, pred))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    df = df[df["difficulty"].isin(LABELS)].reset_index(drop=True)
    y = df["difficulty"].to_numpy()
    n_splits, note = base.choose_n_splits(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    print(f"n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))} {note}", flush=True)

    jobs = [
        ("HistGBDT", opt.DEFAULT_PARAMS["HistGBDT"], "geo_rad"),
        ("BalancedRF", opt.DEFAULT_PARAMS["BalancedRF"], "geo_rad"),
        ("HistGBDT", opt.DEFAULT_PARAMS["HistGBDT"], "geo_only"),
        ("BalancedRF", opt.DEFAULT_PARAMS["BalancedRF"], "geo_only"),
    ]
    rows = []
    for model_name, params, mode in jobs:
        pred = opt.oof_flat(df, y, skf, geo_cols, rad_cols, mode, model_name, params)
        row = extra4(y, pred)
        row.update({"model": model_name, "feature_mode": mode, "params": json.dumps(params)})
        rows.append(row)
        tag = f"{mode}_{model_name}"
        plot_cm4(y, pred, f"{COHORT}无难度3 · {model_name} · {mode}  (n={len(df)})", OUT / f"{tag}_confusion")
        pd.DataFrame({"case_id": df["case_id"], "y_true": y, "y_pred": pred}).to_csv(
            OUT / f"{tag}_oof.csv", index=False
        )
        print(
            f"{tag}: F1={row['Macro-F1']:.3f} QWK={row['QWK']:.3f} "
            f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} "
            f"r4={row['recall_4']:.2f} r5={row['recall_5']:.2f}",
            flush=True,
        )

    log = pd.DataFrame(rows).sort_values(["Macro-F1", "QWK"], ascending=False)
    log.to_csv(OUT / "leaderboard.csv", index=False, encoding="utf-8-sig")
    best = log.iloc[0]
    (OUT / "best_trial.json").write_text(
        json.dumps(best.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(log[["feature_mode", "model", "Macro-F1", "QWK", "recall_1", "recall_2", "recall_4", "recall_5"]].to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
