# -*- coding: utf-8 -*-
"""Fix 1 vs 2 errors without breaking 4/5.

1) Ablate palpation / derived features on isolated 1 vs 2 (n=43).
2) Repeat BalancedRF over multiple seeds; average probabilities.
3) Integrate via residual rewrite: keep flat 4-class for {4,5},
   only overwrite when the flat model already says {1,2}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_difficulty_optimization_sweep as opt
import run_drop_class3 as d3
import run_feature_mode_model_sweep as base

PROJECT = base.PROJECT
base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_模型识别单结石"
OUT = PROJECT / "test" / "difficulty_model_trial" / "exp_fix_12"
FLAT_OOF = PROJECT / "test" / "difficulty_model_trial" / "exp_palpation_cascade" / "best_oof_predictions.csv"

PALP = [
    "dist_to_skin_mm",
    "dist_to_oral_air_mm",
    "dist_to_any_air_mm",
    "height_along_s_mm",
    "anterior_along_ap_mm",
    "lateral_from_midline_mm",
]
CORE3 = ["height_along_s_mm", "anterior_along_ap_mm", "lateral_from_midline_mm"]
CORE4 = CORE3 + ["dist_to_skin_mm"]
GEO_HELP = ["extraction_distance_mm", "vertical_distance_mm"]
LABELS = [1, 2, 4, 5]
SEEDS = [0, 1, 2, 7, 11, 21, 42]
FLAT_PARAMS = {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 3}
BRF12_PARAMS = {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 2}


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["oral_missing"] = out["dist_to_oral_air_mm"].isna().astype(float)
    out["skin_minus_oral"] = out["dist_to_skin_mm"] - out["dist_to_oral_air_mm"]
    out["palp_linear"] = (
        out["height_along_s_mm"]
        + 0.4 * out["anterior_along_ap_mm"]
        - 0.4 * out["lateral_from_midline_mm"]
        + 0.3 * out["dist_to_skin_mm"]
    )
    return out


def impute(X_tr, X_va):
    return base.impute_train_val(X_tr, X_va)


def fit_binary(name, X_tr, y_tr, X_va, seed=42):
    y_tr = np.asarray(y_tr)
    classes = sorted(set(int(v) for v in y_tr))
    if len(classes) == 1:
        p1 = np.full(len(X_va), 1.0 if classes[0] == 1 else 0.0)
        return np.full(len(X_va), classes[0], dtype=int), p1
    X_tr, X_va = impute(X_tr, X_va)
    if name == "BalancedRF":
        m = BalancedRandomForestClassifier(
            n_estimators=BRF12_PARAMS["n_estimators"],
            max_depth=BRF12_PARAMS["max_depth"],
            min_samples_leaf=BRF12_PARAMS["min_samples_leaf"],
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            random_state=seed,
            n_jobs=-1,
        )
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_va)
        idx1 = list(m.classes_).index(1) if 1 in m.classes_ else None
        p1 = proba[:, idx1] if idx1 is not None else np.zeros(len(X_va))
        pred = np.where(p1 >= 0.5, 1, 2).astype(int)
        return pred, p1
    if name == "LogReg":
        m = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=seed)),
        ])
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_va)
        idx1 = list(m.named_steps["clf"].classes_).index(1) if 1 in m.named_steps["clf"].classes_ else None
        p1 = proba[:, idx1] if idx1 is not None else np.zeros(len(X_va))
        pred = np.where(p1 >= 0.5, 1, 2).astype(int)
        return pred, p1
    if name == "LinSVM":
        m = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(class_weight="balanced", C=1.0, dual=True, random_state=seed)),
        ])
        m.fit(X_tr, y_tr)
        dec = np.asarray(m.decision_function(X_va)).reshape(-1)
        # decision > 0 → last class in classes_ after scaling; map via predict
        pred = m.predict(X_va).astype(int)
        # squash decision to (0,1) for ranking only
        p1 = 1 / (1 + np.exp(-dec))
        if 1 not in set(pred) and (pred == 2).all():
            pass
        # align p1 with class 1: LinearSVC classes_ order
        clf = m.named_steps["clf"]
        if list(clf.classes_) == [2, 1]:
            p1 = 1 / (1 + np.exp(dec))
        elif list(clf.classes_) == [1, 2]:
            p1 = 1 / (1 + np.exp(-dec))
        return pred, p1
    raise ValueError(name)


def rule_oof(values, y, splits, greater_means_1=True):
    pred = np.full(len(y), -1)
    p1 = np.full(len(y), np.nan)
    for tr, va in splits:
        tr_v = np.asarray(values)[tr]
        tr_y = y[tr]
        grid = np.unique(np.nanpercentile(tr_v[~np.isnan(tr_v)], np.linspace(10, 90, 17)))
        best_t, best = None, -1
        for t in grid:
            tr_p = np.where(np.isnan(tr_v), 2, np.where((tr_v >= t) == greater_means_1, 1, 2))
            sc = f1_score(tr_y, tr_p, average="macro", zero_division=0)
            if sc > best:
                best, best_t = sc, float(t)
        va_v = np.asarray(values)[va]
        pred[va] = np.where(np.isnan(va_v), 2, np.where((va_v >= best_t) == greater_means_1, 1, 2))
        span = np.nanstd(tr_v) + 1e-6
        p1[va] = 1 / (1 + np.exp(-(va_v - best_t) / span))
        if not greater_means_1:
            p1[va] = 1 - p1[va]
    return pred.astype(int), p1


def binary_metrics(y, pred, p1=None):
    y = np.asarray(y)
    pred = np.asarray(pred)
    cm = confusion_matrix(y, pred, labels=[1, 2])
    out = {
        "n": int(len(y)),
        "acc": float((pred == y).mean()),
        "Macro-F1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "recall_1": float((pred[y == 1] == 1).mean()) if (y == 1).any() else np.nan,
        "recall_2": float((pred[y == 2] == 2).mean()) if (y == 2).any() else np.nan,
        "swap_12": int(((y == 1) & (pred == 2)).sum() + ((y == 2) & (pred == 1)).sum()),
        "cm": json.dumps(cm.tolist()),
    }
    if p1 is not None and len(np.unique(y)) == 2 and np.isfinite(p1).all():
        try:
            out["AUC"] = float(roc_auc_score(y, p1))
        except ValueError:
            out["AUC"] = np.nan
    else:
        out["AUC"] = np.nan
    return out


def oof_binary(df, y, splits, cols, model, seeds):
    pred_sum = np.zeros(len(df), dtype=float)
    p1_sum = np.zeros(len(df), dtype=float)
    seed_rows = []
    for seed in seeds:
        pred = np.full(len(df), -1)
        p1 = np.full(len(df), np.nan)
        for tr, va in splits:
            pr, pp = fit_binary(model, df.iloc[tr][cols].astype(float), y[tr], df.iloc[va][cols].astype(float), seed)
            pred[va] = pr
            p1[va] = pp
        pred_sum += pred
        p1_sum += p1
        row = binary_metrics(y, pred, p1)
        row.update({"seed": seed})
        seed_rows.append(row)
    p1_mean = p1_sum / len(seeds)
    pred_vote = np.where(p1_mean >= 0.5, 1, 2).astype(int)
    return pred_vote, p1_mean, seed_rows


def pick_threshold(p1, y, grid=np.linspace(0.25, 0.75, 21)):
    best_t, best = 0.5, -1.0
    for t in grid:
        pred = np.where(p1 >= t, 1, 2)
        sc = f1_score(y, pred, average="macro", zero_division=0)
        if sc > best:
            best, best_t = sc, float(t)
    return best_t


def nested_threshold_oof(df, y, splits, cols, model, seed=42):
    pred = np.full(len(df), -1)
    p1 = np.full(len(df), np.nan)
    used_t = []
    for tr, va in splits:
        tr = np.asarray(tr)
        inner_y = y[tr]
        if len(set(inner_y)) < 2 or min(np.bincount(inner_y, minlength=3)[1:3]) < 2:
            pr, pp = fit_binary(model, df.iloc[tr][cols].astype(float), y[tr], df.iloc[va][cols].astype(float), seed)
            pred[va] = pr
            p1[va] = pp
            used_t.append(0.5)
            continue
        n_inner = min(4, int(np.bincount(inner_y, minlength=3)[1:3].min()))
        inner_splits = list(StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed).split(tr, inner_y))
        inner_p1 = np.full(len(tr), np.nan)
        inner_idx = {int(i): k for k, i in enumerate(tr)}
        for itr, iva in inner_splits:
            tr_i, va_i = tr[itr], tr[iva]
            _, pp = fit_binary(model, df.iloc[tr_i][cols].astype(float), y[tr_i], df.iloc[va_i][cols].astype(float), seed)
            for j, idx in enumerate(va_i):
                inner_p1[inner_idx[int(idx)]] = pp[j]
        ok = np.isfinite(inner_p1)
        t = pick_threshold(inner_p1[ok], inner_y[ok]) if ok.any() else 0.5
        used_t.append(t)
        _, pp = fit_binary(model, df.iloc[tr][cols].astype(float), y[tr], df.iloc[va][cols].astype(float), seed)
        p1[va] = pp
        pred[va] = np.where(pp >= t, 1, 2)
    return pred.astype(int), p1, float(np.mean(used_t))


def feat_4class(df, tr, y_tr, geo_cols, rad_cols):
    selected = base.select_mrmr_fcq(df.iloc[tr][rad_cols].astype(float), np.asarray(y_tr))
    return list(geo_cols) + list(selected)


def oof_flat4(df, y, splits, geo_cols, rad_cols, seed=42):
    pred = np.full(len(df), -1)
    p12 = np.full(len(df), np.nan)  # P(1) among {1,2}
    for tr, va in splits:
        feat = feat_4class(df, tr, y[tr], geo_cols, rad_cols)
        X_tr, X_va = impute(df.iloc[tr][feat].astype(float), df.iloc[va][feat].astype(float))
        m = BalancedRandomForestClassifier(
            n_estimators=FLAT_PARAMS["n_estimators"],
            max_depth=FLAT_PARAMS["max_depth"],
            min_samples_leaf=FLAT_PARAMS["min_samples_leaf"],
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            random_state=seed,
            n_jobs=-1,
        )
        m.fit(X_tr, y[tr])
        pred[va] = m.predict(X_va).astype(int)
        proba = m.predict_proba(X_va)
        cls = list(m.classes_)
        i1 = cls.index(1) if 1 in cls else None
        i2 = cls.index(2) if 2 in cls else None
        if i1 is not None and i2 is not None:
            s = proba[:, i1] + proba[:, i2]
            p12[va] = np.divide(proba[:, i1], s, out=np.full(len(va), 0.5), where=s > 1e-9)
    return pred, p12


def residual_apply(flat_pred, spec_pred, spec_p1, gate=0.0, thresh=0.5):
    out = np.array(flat_pred, dtype=int)
    for i, fp in enumerate(flat_pred):
        if fp not in (1, 2):
            continue
        if abs(spec_p1[i] - 0.5) < gate:
            continue
        out[i] = 1 if spec_p1[i] >= thresh else 2
    return out


def build_df():
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    geo = pd.read_csv(base.GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    extra = [c for c in PALP if c in geo.columns]
    df = df.merge(geo[["case_id", "stone_id"] + extra], on=["case_id", "stone_id"], how="left")
    df = add_derived(df)
    df = df[df["difficulty"].isin(LABELS)].reset_index(drop=True)
    rad_cols = [c for c in rad_cols if c not in PALP and c not in ("oral_missing", "skin_minus_oral", "palp_linear")]
    return df, geo_cols, extra, rad_cols


def autopsy(df, y):
    if not FLAT_OOF.exists():
        return None
    oof = pd.read_csv(FLAT_OOF)
    oof["case_id"] = oof["case_id"].astype(str)
    merged = df[["case_id"] + PALP + ["oral_missing", "palp_linear"]].merge(oof, on="case_id", how="left")
    m12 = merged["y_true"].isin([1, 2])
    err = merged[m12 & (merged["y_true"] != merged["y_pred"])].copy()
    ok = merged[m12 & (merged["y_true"] == merged["y_pred"])].copy()
    err.to_csv(OUT / "autopsy_flat_12_errors.csv", index=False, encoding="utf-8-sig")
    rows = []
    for col in PALP + ["palp_linear"]:
        rows.append({
            "feature": col,
            "err_med": float(err[col].median()) if len(err) else np.nan,
            "ok_med": float(ok[col].median()) if len(ok) else np.nan,
            "true1_pred2_med": float(err[(err.y_true == 1) & (err.y_pred == 2)][col].median())
            if ((err.y_true == 1) & (err.y_pred == 2)).any() else np.nan,
            "true2_pred1_med": float(err[(err.y_true == 2) & (err.y_pred == 1)][col].median())
            if ((err.y_true == 2) & (err.y_pred == 1)).any() else np.nan,
        })
    pd.DataFrame(rows).to_csv(OUT / "autopsy_feature_medians.csv", index=False, encoding="utf-8-sig")
    return merged


def feature_sets(geo_cols):
    sets = {
        "old_geo": list(geo_cols),
        "palp6": list(PALP),
        "palp5_no_oral": [c for c in PALP if c != "dist_to_oral_air_mm"],
        "core3": list(CORE3),
        "core4": list(CORE4),
        "core4_oralmiss": CORE4 + ["oral_missing"],
        "core4_derived": CORE4 + ["oral_missing", "skin_minus_oral"],
        "core4_linear": CORE4 + ["palp_linear"],
        "core4_geohelp": CORE4 + [c for c in GEO_HELP if True],
        "old_plus_core4": list(geo_cols) + list(CORE4),
        "height_only": ["height_along_s_mm"],
        "anterior_only": ["anterior_along_ap_mm"],
        "lateral_only": ["lateral_from_midline_mm"],
        "skin_only": ["dist_to_skin_mm"],
        "oral_only": ["dist_to_oral_air_mm"],
        "anyair_only": ["dist_to_any_air_mm"],
        "linear_only": ["palp_linear"],
    }
    for drop in PALP:
        sets[f"loo_{drop}"] = [c for c in PALP if c != drop]
    return sets


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, geo_cols, palp_cols, rad_cols = build_df()
    y = df["difficulty"].to_numpy()
    n_splits, note = base.choose_n_splits(y)
    splits4 = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(df, y))
    print(f"n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))} {note}", flush=True)
    print("palp", palp_cols, flush=True)

    autopsy(df, y)

    m12 = np.isin(y, [1, 2])
    df12 = df.loc[m12].reset_index(drop=True)
    y12 = df12["difficulty"].to_numpy()
    splits12 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(df12, y12))
    print(f"1vs2 n={len(y12)} dist={dict(zip(*np.unique(y12, return_counts=True)))}", flush=True)

    sets = feature_sets(geo_cols)
    bin_rows = []
    seed_rows = []
    best12 = None

    # univariate height rule (train-fold threshold)
    h_pred, h_p1 = rule_oof(df12["height_along_s_mm"].to_numpy(), y12, splits12, True)
    row = binary_metrics(y12, h_pred, h_p1)
    row.update({"tag": "rule_height", "model": "Rule", "features": "height_along_s_mm", "n_seeds": 1})
    bin_rows.append(row)
    print(f"  1vs2 rule_height acc={row['acc']:.3f} F1={row['Macro-F1']:.3f} swap={row['swap_12']}", flush=True)
    best12 = (row["Macro-F1"], row["acc"], "rule_height", h_pred, h_p1, ["height_along_s_mm"], "Rule")

    lin_pred, lin_p1 = rule_oof(df12["palp_linear"].to_numpy(), y12, splits12, True)
    row = binary_metrics(y12, lin_pred, lin_p1)
    row.update({"tag": "rule_palp_linear", "model": "Rule", "features": "palp_linear", "n_seeds": 1})
    bin_rows.append(row)
    print(f"  1vs2 rule_palp_linear acc={row['acc']:.3f} F1={row['Macro-F1']:.3f} swap={row['swap_12']}", flush=True)
    if (row["Macro-F1"], row["acc"]) > (best12[0], best12[1]):
        best12 = (row["Macro-F1"], row["acc"], "rule_palp_linear", lin_pred, lin_p1, ["palp_linear"], "Rule")

    for set_name, cols in sets.items():
        cols = [c for c in cols if c in df12.columns]
        if not cols:
            continue
        for model, seeds in (("LogReg", [42]), ("LinSVM", [42]), ("BalancedRF", SEEDS)):
            pred, p1, per_seed = oof_binary(df12, y12, splits12, cols, model, seeds)
            row = binary_metrics(y12, pred, p1)
            row.update({
                "tag": f"{set_name}_{model}",
                "model": model,
                "features": ",".join(cols),
                "n_seeds": len(seeds),
                "seed_f1_mean": float(np.mean([r["Macro-F1"] for r in per_seed])),
                "seed_f1_std": float(np.std([r["Macro-F1"] for r in per_seed])),
                "seed_acc_mean": float(np.mean([r["acc"] for r in per_seed])),
                "seed_acc_std": float(np.std([r["acc"] for r in per_seed])),
            })
            bin_rows.append(row)
            for srow in per_seed:
                srow.update({"tag": row["tag"], "model": model, "features": row["features"]})
                seed_rows.append(srow)
            print(
                f"  1vs2 {row['tag']} acc={row['acc']:.3f} F1={row['Macro-F1']:.3f} "
                f"swap={row['swap_12']} AUC={row['AUC']:.3f} "
                f"seedF1={row['seed_f1_mean']:.3f}±{row['seed_f1_std']:.3f}",
                flush=True,
            )
            key = (row["Macro-F1"], row["acc"])
            if key > (best12[0], best12[1]):
                best12 = (row["Macro-F1"], row["acc"], row["tag"], pred, p1, cols, model)

        # nested threshold on LogReg (pre-specified, leakage-safe)
        if set_name in ("core3", "core4", "palp6", "core4_oralmiss", "old_plus_core4", "linear_only"):
            pred_t, p1_t, t_mean = nested_threshold_oof(df12, y12, splits12, cols, "LogReg", 42)
            row = binary_metrics(y12, pred_t, p1_t)
            row.update({
                "tag": f"{set_name}_LogReg_nestedT",
                "model": "LogReg_nestedT",
                "features": ",".join(cols),
                "n_seeds": 1,
                "threshold_mean": t_mean,
            })
            bin_rows.append(row)
            print(
                f"  1vs2 {row['tag']} acc={row['acc']:.3f} F1={row['Macro-F1']:.3f} "
                f"swap={row['swap_12']} t={t_mean:.2f}",
                flush=True,
            )
            if (row["Macro-F1"], row["acc"]) > (best12[0], best12[1]):
                best12 = (row["Macro-F1"], row["acc"], row["tag"], pred_t, p1_t, cols, "LogReg")

    bin_df = pd.DataFrame(bin_rows).sort_values(["Macro-F1", "acc"], ascending=False)
    bin_df.to_csv(OUT / "leaderboard_1vs2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(seed_rows).to_csv(OUT / "seeds_1vs2.csv", index=False, encoding="utf-8-sig")
    print("BEST 1vs2", best12[2], "F1", best12[0], "acc", best12[1], flush=True)
    d3.plot_cm4  # keep import used
    cm = confusion_matrix(y12, best12[3], labels=[1, 2])
    pd.DataFrame(cm, index=["true_1", "true_2"], columns=["pred_1", "pred_2"]).to_csv(
        OUT / "best_1vs2_confusion.csv"
    )

    # ---- 4-class residual ----
    print("fitting flat 4-class baseline ...", flush=True)
    flat_pred, flat_p12 = oof_flat4(df, y, splits4, geo_cols, rad_cols, seed=42)
    four_rows = []
    base_row = d3.extra4(y, flat_pred)
    base_row.update({"tag": "flat_geo_rad_BalancedRF", "kind": "flat"})
    four_rows.append(base_row)
    print(
        f"  4c baseline F1={base_row['Macro-F1']:.3f} swap12={base_row['swap_12']} "
        f"r1={base_row['recall_1']:.2f} r2={base_row['recall_2']:.2f}",
        flush=True,
    )
    best4 = (base_row["Macro-F1"], base_row["QWK"], -base_row["swap_12"], "flat", flat_pred)

    # pre-specified specialists for residual (not the searched best, plus the searched best)
    residual_specs = [
        ("resid_core4_LogReg", CORE4, "LogReg", [42], 0.0, 0.5, False),
        ("resid_core3_LogReg", CORE3, "LogReg", [42], 0.0, 0.5, False),
        ("resid_palp6_LogReg", PALP, "LogReg", [42], 0.0, 0.5, False),
        ("resid_core4_BRF7", CORE4, "BalancedRF", SEEDS, 0.0, 0.5, False),
        ("resid_palp6_BRF7", PALP, "BalancedRF", SEEDS, 0.0, 0.5, False),
        ("resid_core4_LogReg_gate0.10", CORE4, "LogReg", [42], 0.10, 0.5, False),
        ("resid_core4_LogReg_gate0.15", CORE4, "LogReg", [42], 0.15, 0.5, False),
        ("resid_core4_LogReg_nestedT", CORE4, "LogReg", [42], 0.0, None, True),
        ("resid_best12", list(best12[5]), best12[6] if best12[6] != "Rule" else "LogReg", [42], 0.0, 0.5, False),
        ("resid_height_rule", ["height_along_s_mm"], "Rule", [42], 0.0, 0.5, False),
        ("resid_flatp12_nestedT", None, "flat_p12", [42], 0.0, None, True),
    ]

    # map 1vs2 OOF specialist onto full n=60 via case_id
    def specialist_full(cols, model, seeds, nested=False):
        p1_full = np.full(len(df), 0.5)
        pred_full = np.array(flat_pred, dtype=int)
        if model == "Rule":
            pred12, p112 = rule_oof(df12[cols[0]].to_numpy(), y12, splits12, True)
        elif nested:
            pred12, p112, _ = nested_threshold_oof(df12, y12, splits12, cols, model, 42)
        else:
            pred12, p112, _ = oof_binary(df12, y12, splits12, cols, model, seeds)
        # These 1vs2 OOF indices are on df12, not aligned to 4-class folds.
        # For residual we must retrain specialist on each 4-class train fold
        # using only true {1,2} in that fold — do that below instead.
        return pred12, p112

    def residual_oof(cols, model, seeds, gate, thresh, nested):
        pred = np.array(flat_pred, dtype=int)
        spec_p1 = np.full(len(df), 0.5)
        for tr, va in splits4:
            tr12 = [i for i in tr if y[i] in (1, 2)]
            if model == "Rule":
                pr, pp = rule_oof(
                    df.iloc[tr12 + list(va)][cols[0]].to_numpy() if False else df[cols[0]].to_numpy(),
                    y, [(np.array(tr12), np.array(va))], True,
                )
                # rule_oof with custom split
                values = df[cols[0]].to_numpy()
                tr_v, tr_y = values[tr12], y[tr12]
                grid = np.unique(np.nanpercentile(tr_v[~np.isnan(tr_v)], np.linspace(10, 90, 17))) if (~np.isnan(tr_v)).any() else [0]
                best_t, best = 0.0, -1
                for t in grid:
                    tr_p = np.where(np.isnan(tr_v), 2, np.where(tr_v >= t, 1, 2))
                    sc = f1_score(tr_y, tr_p, average="macro", zero_division=0)
                    if sc > best:
                        best, best_t = sc, float(t)
                va_v = values[va]
                pp = 1 / (1 + np.exp(-(va_v - best_t) / (np.nanstd(tr_v) + 1e-6)))
                pr = np.where(np.isnan(va_v), 2, np.where(va_v >= best_t, 1, 2)).astype(int)
            elif model == "flat_p12":
                pp = flat_p12[va]
                if nested:
                    tr_m = np.isin(y[tr], [1, 2])
                    t = pick_threshold(flat_p12[np.array(tr)[tr_m]], y[np.array(tr)[tr_m]])
                else:
                    t = 0.5
                pr = np.where(pp >= t, 1, 2).astype(int)
                for j, idx in enumerate(va):
                    spec_p1[idx] = pp[j]
                    if pred[idx] in (1, 2) and abs(pp[j] - 0.5) >= gate:
                        pred[idx] = pr[j]
                continue
            else:
                if nested:
                    # threshold from inner CV on tr12
                    tr12_arr = np.array(tr12)
                    y_tr12 = y[tr12_arr]
                    if len(set(y_tr12)) < 2 or min(np.bincount(y_tr12, minlength=3)[1:3]) < 2:
                        t = 0.5
                    else:
                        n_inner = min(4, int(np.bincount(y_tr12, minlength=3)[1:3].min()))
                        inner = list(StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=42).split(tr12_arr, y_tr12))
                        inner_p1 = np.full(len(tr12_arr), np.nan)
                        for itr, iva in inner:
                            ti, vi = tr12_arr[itr], tr12_arr[iva]
                            _, ip = fit_binary(model, df.iloc[ti][cols].astype(float), y[ti], df.iloc[vi][cols].astype(float), 42)
                            inner_p1[iva] = ip
                        ok = np.isfinite(inner_p1)
                        t = pick_threshold(inner_p1[ok], y_tr12[ok]) if ok.any() else 0.5
                else:
                    t = 0.5 if thresh is None else thresh
                p_acc = np.zeros(len(va), dtype=float)
                for seed in seeds:
                    _, pp = fit_binary(
                        model, df.iloc[tr12][cols].astype(float), y[tr12],
                        df.iloc[va][cols].astype(float), seed,
                    )
                    p_acc += pp
                pp = p_acc / len(seeds)
                pr = np.where(pp >= t, 1, 2).astype(int)
            for j, idx in enumerate(va):
                spec_p1[idx] = pp[j]
                if pred[idx] in (1, 2) and abs(pp[j] - 0.5) >= gate:
                    pred[idx] = int(pr[j])
        return pred, spec_p1

    for tag, cols, model, seeds, gate, thresh, nested in residual_specs:
        print(f"  4c {tag} ...", flush=True)
        pred, _ = residual_oof(cols, model, seeds, gate, thresh, nested)
        row = d3.extra4(y, pred)
        row.update({"tag": tag, "kind": "residual"})
        four_rows.append(row)
        print(
            f"    F1={row['Macro-F1']:.3f} QWK={row['QWK']:.3f} swap12={row['swap_12']} "
            f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} r4={row['recall_4']:.2f} r5={row['recall_5']:.2f}",
            flush=True,
        )
        key = (row["Macro-F1"], row["QWK"], -row["swap_12"])
        if key > (best4[0], best4[1], best4[2]):
            best4 = (row["Macro-F1"], row["QWK"], -row["swap_12"], tag, pred)

    # stuffed control: flat 4-class using geo+core4 + rad
    print("  4c stuffed core4 ...", flush=True)
    stuffed_pred, _ = oof_flat4(df, y, splits4, list(geo_cols) + list(CORE4), rad_cols, seed=42)
    row = d3.extra4(y, stuffed_pred)
    row.update({"tag": "flat_geo_core4_rad", "kind": "flat_stuffed"})
    four_rows.append(row)
    print(f"    F1={row['Macro-F1']:.3f} swap12={row['swap_12']}", flush=True)
    if (row["Macro-F1"], row["QWK"], -row["swap_12"]) > (best4[0], best4[1], best4[2]):
        best4 = (row["Macro-F1"], row["QWK"], -row["swap_12"], "flat_geo_core4_rad", stuffed_pred)

    four_df = pd.DataFrame(four_rows).sort_values(["Macro-F1", "QWK"], ascending=False)
    four_df.to_csv(OUT / "leaderboard_4class.csv", index=False, encoding="utf-8-sig")
    d3.plot_cm4(y, best4[4], f"{best4[3]}  (n={len(df)})", OUT / "best_4class_confusion")
    pd.DataFrame({"case_id": df["case_id"], "y_true": y, "y_pred": best4[4]}).to_csv(
        OUT / "best_4class_oof.csv", index=False, encoding="utf-8-sig"
    )
    (OUT / "best_summary.json").write_text(json.dumps({
        "best_1vs2_tag": best12[2],
        "best_1vs2_macro_f1": best12[0],
        "best_1vs2_acc": best12[1],
        "best_4class_tag": best4[3],
        "best_4class_macro_f1": best4[0],
        "best_4class_qwk": best4[1],
        "baseline_4class_macro_f1": base_row["Macro-F1"],
        "baseline_swap_12": int(base_row["swap_12"]),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BEST 4class", best4[3], "F1", best4[0], "QWK", best4[1], flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
