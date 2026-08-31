# -*- coding: utf-8 -*-
"""Systematic difficulty-model search after extraction-distance redefinition.

Architectures
  flat_5class          : 1/2/3/4/5 in one head
  cascade_endo_basket  : 1 | {2,3} | {4,5}  then 2vs3 (basket) and 4vs5
                         Basket is only asked inside {2,3}; 1/4/5 never receive 网篮
  cascade_low_high     : {1,2} | {3,4,5}  then 1vs2 and 3vs4vs5

Feature modes: geo_only, geo_rad (fold-internal Spearman top100 → mRMR-FCQ k=12).
Validation: stratified OOF, n_splits = min(5, min class count).
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_feature_mode_model_sweep as base

OUT = base.PROJECT / "test" / "difficulty_model_trial" / "exp_opt_sweep"
RANDOM_STATE = 42
LABELS = [1, 2, 3, 4, 5]


def recall_of(y, pred, k):
    m = y == k
    return float((pred[m] == k).mean()) if m.any() else np.nan


def extra_metrics(y, pred) -> dict:
    y = np.asarray(y)
    pred = np.asarray(pred)
    m12 = np.isin(y, [1, 2])
    out = {
        "recall_1": recall_of(y, pred, 1),
        "recall_2": recall_of(y, pred, 2),
        "recall_3": recall_of(y, pred, 3),
        "recall_4": recall_of(y, pred, 4),
        "recall_5": recall_of(y, pred, 5),
        "acc_12": float((pred[m12] == y[m12]).mean()) if m12.any() else np.nan,
        "swap_12": int(((y == 1) & (pred == 2)).sum() + ((y == 2) & (pred == 1)).sum()),
        "true12_to_3": int((m12 & (pred == 3)).sum()),
        "true3_to_1": int(((y == 3) & (pred == 1)).sum()),
        "true3_to_2": int(((y == 3) & (pred == 2)).sum()),
    }
    out.update(base.metrics(y, pred))
    return out


def plot_cm(y, pred, title, stem: Path):
    cm = confusion_matrix(y, pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(cm, index=[f"true_{k}" for k in LABELS], columns=[f"pred_{k}" for k in LABELS]).to_csv(
        stem.with_name(stem.name + "_counts.csv")
    )


def make_model(name: str, params: dict, classes: list[int]):
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    idx_to_class = {i: int(c) for c, i in class_to_idx.items()}
    if name == "BalancedRF":
        model = BalancedRandomForestClassifier(
            n_estimators=params.get("n_estimators", 500),
            max_depth=params.get("max_depth"),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif name == "RF":
        model = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 500),
            max_depth=params.get("max_depth"),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif name == "ExtraTrees":
        model = ExtraTreesClassifier(
            n_estimators=params.get("n_estimators", 500),
            max_depth=params.get("max_depth"),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif name == "XGBoost":
        model = XGBClassifier(
            n_estimators=params.get("n_estimators", 400),
            learning_rate=params.get("learning_rate", 0.03),
            max_depth=params.get("max_depth", 3),
            min_child_weight=params.get("min_child_weight", 5),
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            objective="multi:softprob",
            num_class=len(classes),
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    elif name == "SVM":
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svc", SVC(
                kernel="rbf",
                C=params.get("C", 1.0),
                gamma=params.get("gamma", "scale"),
                class_weight="balanced",
            )),
        ])
    elif name == "HistGBDT":
        model = HistGradientBoostingClassifier(
            max_iter=params.get("max_iter", 300),
            learning_rate=params.get("learning_rate", 0.05),
            max_depth=params.get("max_depth", 3),
            min_samples_leaf=params.get("min_samples_leaf", 8),
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(name)
    return model, class_to_idx, idx_to_class


def fit_predict(name, params, X_tr, y_tr, X_va):
    y_tr = np.asarray(y_tr)
    classes = sorted(set(int(v) for v in y_tr))
    if len(classes) == 1:
        return np.full(len(X_va), classes[0], dtype=int)
    X_tr, X_va = base.impute_train_val(X_tr, X_va)
    model, class_to_idx, idx_to_class = make_model(name, params, classes)
    if name == "XGBoost":
        y_enc = np.array([class_to_idx[int(v)] for v in y_tr])
        sw = compute_sample_weight(class_weight="balanced", y=y_enc)
        model.fit(X_tr, y_enc, sample_weight=sw)
        pred = np.asarray(model.predict(X_va)).reshape(-1)
        return np.array([idx_to_class[int(i)] for i in pred], dtype=int)
    if name == "HistGBDT":
        sw = compute_sample_weight(class_weight="balanced", y=y_tr)
        model.fit(X_tr, y_tr, sample_weight=sw)
        return model.predict(X_va).astype(int)
    model.fit(X_tr, y_tr)
    return model.predict(X_va).astype(int)


def stage_features(df, tr, y_stage, geo_cols, rad_cols, mode):
    if mode == "geo_only":
        return list(geo_cols)
    if len(set(y_stage)) < 2:
        return list(geo_cols)
    selected = base.select_mrmr_fcq(df.iloc[tr][rad_cols].astype(float), np.asarray(y_stage))
    return list(geo_cols) + list(selected)


def oof_flat(df, y, skf, geo_cols, rad_cols, mode, model_name, params):
    oof = np.full(len(df), -1)
    for tr, va in skf.split(df, y):
        feat = stage_features(df, tr, y[tr], geo_cols, rad_cols, mode)
        oof[va] = fit_predict(model_name, params, df.iloc[tr][feat].astype(float), y[tr], df.iloc[va][feat].astype(float))
    return oof


def oof_cascade_endo(df, y, skf, geo_cols, rad_cols, mode, model_name, params):
    """1 | {2,3} | {4,5}; basket only inside {2,3}."""
    oof = np.full(len(df), -1)
    y_coarse = np.array([1 if v == 1 else (2 if v in (2, 3) else 4) for v in y])
    for tr, va in skf.split(df, y):
        feat_c = stage_features(df, tr, y_coarse[tr], geo_cols, rad_cols, mode)
        pred_c = fit_predict(model_name, params, df.iloc[tr][feat_c].astype(float), y_coarse[tr], df.iloc[va][feat_c].astype(float))
        tr_b = [i for i in tr if y[i] in (2, 3)]
        tr_h = [i for i in tr if y[i] in (4, 5)]
        pred_b = pred_h = None
        if tr_b:
            feat_b = stage_features(df, tr_b, y[tr_b], geo_cols, rad_cols, mode)
            pred_b = fit_predict(model_name, params, df.iloc[tr_b][feat_b].astype(float), y[tr_b], df.iloc[va][feat_b].astype(float))
        if tr_h:
            feat_h = stage_features(df, tr_h, y[tr_h], geo_cols, rad_cols, mode)
            pred_h = fit_predict(model_name, params, df.iloc[tr_h][feat_h].astype(float), y[tr_h], df.iloc[va][feat_h].astype(float))
        for j, idx in enumerate(va):
            if pred_c[j] == 1:
                oof[idx] = 1
            elif pred_c[j] == 2:
                oof[idx] = int(pred_b[j]) if pred_b is not None else 2
            else:
                oof[idx] = int(pred_h[j]) if pred_h is not None else 4
    return oof


def oof_cascade_low_high(df, y, skf, geo_cols, rad_cols, mode, model_name, params):
    oof = np.full(len(df), -1)
    y_coarse = np.array([1 if v in (1, 2) else 3 for v in y])
    for tr, va in skf.split(df, y):
        feat_c = stage_features(df, tr, y_coarse[tr], geo_cols, rad_cols, mode)
        pred_c = fit_predict(model_name, params, df.iloc[tr][feat_c].astype(float), y_coarse[tr], df.iloc[va][feat_c].astype(float))
        tr_l = [i for i in tr if y[i] in (1, 2)]
        tr_h = [i for i in tr if y[i] in (3, 4, 5)]
        pred_l = pred_h = None
        if tr_l:
            feat_l = stage_features(df, tr_l, y[tr_l], geo_cols, rad_cols, mode)
            pred_l = fit_predict(model_name, params, df.iloc[tr_l][feat_l].astype(float), y[tr_l], df.iloc[va][feat_l].astype(float))
        if tr_h:
            feat_h = stage_features(df, tr_h, y[tr_h], geo_cols, rad_cols, mode)
            pred_h = fit_predict(model_name, params, df.iloc[tr_h][feat_h].astype(float), y[tr_h], df.iloc[va][feat_h].astype(float))
        for j, idx in enumerate(va):
            if pred_c[j] == 1:
                oof[idx] = int(pred_l[j]) if pred_l is not None else 1
            else:
                oof[idx] = int(pred_h[j]) if pred_h is not None else 3
    return oof


ARCH = {
    "flat_5class": oof_flat,
    "cascade_endo_basket": oof_cascade_endo,
    "cascade_low_high": oof_cascade_low_high,
}

DEFAULT_PARAMS = {
    "BalancedRF": {"n_estimators": 500},
    "RF": {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1},
    "ExtraTrees": {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1},
    "XGBoost": {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 5},
    "SVM": {"C": 1.0, "gamma": "scale"},
    "HistGBDT": {"max_iter": 300, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 8},
}

GRID = {
    "BalancedRF": [
        {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf}
        for n, d, leaf in product([300, 500, 800], [None, 4], [1, 3])
    ],
    "RF": [
        {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf}
        for n, d, leaf in product([300, 500], [None, 4, 8], [1, 3])
    ],
    "XGBoost": [
        {"n_estimators": 400, "learning_rate": lr, "max_depth": d, "min_child_weight": w}
        for lr, d, w in product([0.03, 0.1], [2, 3, 4], [3, 5])
    ],
    "SVM": [{"C": c, "gamma": "scale"} for c in (0.3, 1.0, 3.0)],
    "HistGBDT": [
        {"max_iter": 300, "learning_rate": lr, "max_depth": d, "min_samples_leaf": leaf}
        for lr, d, leaf in product([0.05, 0.1], [2, 3], [5, 8])
    ],
    "ExtraTrees": [
        {"n_estimators": 500, "max_depth": d, "min_samples_leaf": 1}
        for d in (None, 6)
    ],
}


def run_one(df, y, skf, geo_cols, rad_cols, arch, mode, model_name, params, tag):
    runner = ARCH[arch]
    oof = runner(df, y, skf, geo_cols, rad_cols, mode, model_name, params)
    row = extra_metrics(y, oof)
    row.update({
        "tag": tag,
        "architecture": arch,
        "feature_mode": mode,
        "model": model_name,
        "params": json.dumps(params, ensure_ascii=False),
    })
    oof_df = pd.DataFrame({"case_id": df["case_id"], "y_true": y, "y_pred": oof})
    return row, oof_df


def append_log(path: Path, row: dict):
    df = pd.DataFrame([row])
    if path.exists():
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    y = df["difficulty"].to_numpy()
    n_splits, note = base.choose_n_splits(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    print(f"n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))} {note}")
    print("extraction_distance describe:\n", df["extraction_distance_mm"].describe())
    print(df.groupby(df["difficulty"])["extraction_distance_mm"].median())

    meta = {
        "n": int(len(df)),
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "n_splits": n_splits,
        "extraction_distance": {
            "outer": "euclidean distance between centroid and chin projections on LR-chin plane",
            "intersect": 0,
            "inner": "negative MAS shortest distance",
        },
        "basket_rule": "only classes 2 and 3 may use 网篮; 1/4/5 never asked",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path = OUT / "all_trials.csv"

    jobs = []
    # Phase A: architecture × default models × geo_rad/geo_only
    for arch in ARCH:
        for mode in ("geo_rad", "geo_only"):
            for model_name in DEFAULT_PARAMS:
                jobs.append((arch, mode, model_name, DEFAULT_PARAMS[model_name], f"A_{arch}_{mode}_{model_name}"))

    # Phase B: grids on the two theoretically preferred architectures, geo_rad only
    for arch in ("flat_5class", "cascade_endo_basket"):
        for model_name, grid in GRID.items():
            for params in grid:
                tag = f"B_{arch}_geo_rad_{model_name}_{json.dumps(params, sort_keys=True)}"
                jobs.append((arch, "geo_rad", model_name, params, tag))

    # de-duplicate
    seen = set()
    uniq = []
    for job in jobs:
        key = (job[0], job[1], job[2], json.dumps(job[3], sort_keys=True))
        if key not in seen:
            seen.add(key)
            uniq.append(job)
    jobs = uniq
    print(f"planned trials={len(jobs)}", flush=True)

    best = None
    for i, (arch, mode, model_name, params, tag) in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] {tag}", flush=True)
        try:
            row, oof_df = run_one(df, y, skf, geo_cols, rad_cols, arch, mode, model_name, params, tag)
        except Exception as exc:
            print(f"  FAIL {exc}", flush=True)
            row = {"tag": tag, "architecture": arch, "feature_mode": mode, "model": model_name,
                   "params": json.dumps(params, ensure_ascii=False), "error": str(exc)}
            append_log(log_path, row)
            continue
        append_log(log_path, row)
        print(
            f"  QWK={row['QWK']:.3f} MacroF1={row['Macro-F1']:.3f} "
            f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} r3={row['recall_3']:.2f} acc12={row['acc_12']:.2f}",
            flush=True,
        )
        score = (row["QWK"], row["Macro-F1"], row["acc_12"], row["recall_3"])
        if best is None or score > best[0]:
            best = (score, row, oof_df)
            oof_df.to_csv(OUT / "best_oof_predictions.csv", index=False)
            plot_cm(y, oof_df["y_pred"], f"{arch} · {model_name} · {mode}", OUT / "best_confusion")
            (OUT / "best_trial.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")

    log = pd.read_csv(log_path)
    log = log.sort_values(["QWK", "Macro-F1", "acc_12"], ascending=False)
    log.to_csv(OUT / "leaderboard.csv", index=False)
    print("\n===== TOP 10 =====")
    cols = ["architecture", "feature_mode", "model", "QWK", "Macro-F1", "Micro-F1",
            "recall_1", "recall_2", "recall_3", "acc_12", "swap_12", "params"]
    print(log[cols].head(10).to_string(index=False))
    print("best", OUT / "best_trial.json")


if __name__ == "__main__":
    main()
