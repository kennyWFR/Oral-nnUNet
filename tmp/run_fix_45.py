# -*- coding: utf-8 -*-
"""Add height_along_s_mm to 4-class, ablate 4 vs 5 features, residual rewrite.

Keeps the 1vs2 anterior residual (gate 0.10) as the current 1/2 fix.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_drop_class3 as d3
import run_feature_mode_model_sweep as base
import run_fix_12 as fx

PROJECT = base.PROJECT
base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_模型识别单结石"
OUT = PROJECT / "test" / "difficulty_model_trial" / "exp_fix_45"
GLAND_CSV = PROJECT / "nnUNet_raw" / "Dataset001_XXY" / "nearest_gland_radiomics_features.csv"
LABELS = [1, 2, 4, 5]
SEEDS = fx.SEEDS
HU = [
    "original_firstorder_Mean",
    "original_firstorder_Median",
    "original_firstorder_Maximum",
]


def build_df():
    df, geo_cols, palp_cols, rad_cols = fx.build_df()
    geo = pd.read_csv(base.GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    extra_geo = [c for c in ["relation", "volume_voxels"] if c in geo.columns and c not in df.columns]
    if extra_geo:
        df = df.merge(geo[["case_id"] + extra_geo], on="case_id", how="left")
    if not all(c in df.columns for c in HU):
        rad = pd.read_csv(base.RAD_CSV)
        rad = rad.copy()
        rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)
        keep = [c for c in HU if c in rad.columns and c not in df.columns]
        if keep:
            df = df.merge(rad[["case_id"] + keep], on="case_id", how="left")
    if GLAND_CSV.exists():
        g = pd.read_csv(GLAND_CSV)
        g["case_id"] = g["case_id"].astype(str)
        gcols = [c for c in ["gland_volume_voxels", "min_surface_dist_to_gland_voxels"] if c in g.columns]
        df = df.merge(g[["case_id"] + gcols], on="case_id", how="left")
        if "gland_volume_voxels" in df.columns and "volume_voxels" in df.columns:
            df["stone_gland_vol_ratio"] = df["volume_voxels"] / df["gland_volume_voxels"].replace(0, np.nan)
        elif "gland_volume_voxels" in df.columns:
            df["stone_gland_vol_ratio"] = df["volume_mm3"] / df["gland_volume_voxels"].replace(0, np.nan)
    df["vol_x_caudal"] = df["volume_mm3"] * (-df["height_along_s_mm"])
    df["is_inner"] = (df["relation"] == "inner").astype(float) if "relation" in df.columns else 0.0
    df["is_intersect"] = (df["relation"] == "intersect").astype(float) if "relation" in df.columns else 0.0
    rad_cols = [c for c in rad_cols if c not in HU and c not in palp_cols]
    return df, geo_cols, palp_cols, rad_cols


def fit_pair(name, X_tr, y_tr, X_va, pos, neg, seed=42):
    """Binary classifier; returns pred in {neg,pos} and P(pos)."""
    y_tr = np.asarray(y_tr)
    classes = sorted(set(int(v) for v in y_tr))
    if len(classes) == 1:
        p = np.full(len(X_va), 1.0 if classes[0] == pos else 0.0)
        return np.full(len(X_va), classes[0], dtype=int), p
    pred12, p_high = fx.fit_binary(name, X_tr, np.where(y_tr == pos, 1, 2), X_va, seed)
    # fit_binary treats 1 as positive. We encoded pos→1, neg→2.
    pred = np.where(pred12 == 1, pos, neg).astype(int)
    return pred, p_high


def pair_metrics(y, pred, p_pos=None, pos=5, neg=4):
    y = np.asarray(y)
    pred = np.asarray(pred)
    cm = confusion_matrix(y, pred, labels=[neg, pos])
    out = {
        "n": int(len(y)),
        "acc": float((pred == y).mean()),
        "Macro-F1": float(f1_score(y, pred, average="macro", zero_division=0)),
        f"recall_{neg}": float((pred[y == neg] == neg).mean()) if (y == neg).any() else np.nan,
        f"recall_{pos}": float((pred[y == pos] == pos).mean()) if (y == pos).any() else np.nan,
        "swap": int((pred != y).sum()),
        "cm": json.dumps(cm.tolist()),
    }
    if p_pos is not None and np.isfinite(p_pos).all() and len(np.unique(y)) == 2:
        try:
            out["AUC"] = float(roc_auc_score((y == pos).astype(int), p_pos))
        except ValueError:
            out["AUC"] = np.nan
    else:
        out["AUC"] = np.nan
    return out


def oof_pair(df, y, splits, cols, model, seeds, pos=5, neg=4):
    p_sum = np.zeros(len(df))
    seed_f1 = []
    for seed in seeds:
        pred = np.full(len(df), -1)
        p = np.full(len(df), np.nan)
        for tr, va in splits:
            pr, pp = fit_pair(model, df.iloc[tr][cols].astype(float), y[tr], df.iloc[va][cols].astype(float), pos, neg, seed)
            pred[va] = pr
            p[va] = pp
        p_sum += p
        seed_f1.append(f1_score(y, pred, average="macro", zero_division=0))
    p_mean = p_sum / len(seeds)
    pred_vote = np.where(p_mean >= 0.5, pos, neg).astype(int)
    row = pair_metrics(y, pred_vote, p_mean, pos, neg)
    row["seed_f1_mean"] = float(np.mean(seed_f1))
    row["seed_f1_std"] = float(np.std(seed_f1))
    return pred_vote, p_mean, row


def residual_pair(flat_pred, df, y, splits, cols, model, seeds, pos, neg, gate, allowed):
    pred = np.array(flat_pred, dtype=int)
    for tr, va in splits:
        tr_pair = [i for i in tr if y[i] in (pos, neg)]
        if len(tr_pair) < 4 or len(set(y[tr_pair])) < 2:
            continue
        p_acc = None
        for seed in seeds:
            _, pp = fit_pair(
                model, df.iloc[tr_pair][cols].astype(float), y[tr_pair],
                df.iloc[va][cols].astype(float), pos, neg, seed,
            )
            p_acc = pp if p_acc is None else p_acc + pp
        pp = p_acc / len(seeds)
        for j, idx in enumerate(va):
            if pred[idx] not in allowed:
                continue
            if abs(pp[j] - 0.5) < gate:
                continue
            pred[idx] = pos if pp[j] >= 0.5 else neg
    return pred


def apply_12_residual(flat_pred, df, y, splits):
    return residual_pair(
        flat_pred, df, y, splits,
        ["anterior_along_ap_mm"], "LogReg", [42],
        pos=1, neg=2, gate=0.10, allowed=(1, 2),
    )


def feature_sets_45(geo_cols):
    sets = {
        "height": ["height_along_s_mm"],
        "volume": ["volume_mm3"],
        "vertical": ["vertical_distance_mm"],
        "feret": ["max_feret_diameter_mm"],
        "extract": ["extraction_distance_mm"],
        "hu_mean": ["original_firstorder_Mean"],
        "hu_med": ["original_firstorder_Median"],
        "height_vol": ["height_along_s_mm", "volume_mm3"],
        "height_vert": ["height_along_s_mm", "vertical_distance_mm"],
        "height_vol_vert": ["height_along_s_mm", "volume_mm3", "vertical_distance_mm"],
        "height_vol_hu": ["height_along_s_mm", "volume_mm3", "original_firstorder_Mean"],
        "vol_x_caudal": ["vol_x_caudal"],
        "height_vol_caudal": ["height_along_s_mm", "volume_mm3", "vol_x_caudal"],
        "old24": list(geo_cols),
        "old24_height": list(geo_cols) + ["height_along_s_mm"],
        "rel_inner": ["is_inner", "is_intersect"],
        "height_vol_rel": ["height_along_s_mm", "volume_mm3", "is_inner"],
    }
    return sets


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, geo_cols, palp_cols, rad_cols = build_df()
    extra45 = [c for c in [
        "height_along_s_mm", "volume_mm3", "vertical_distance_mm", "max_feret_diameter_mm",
        "extraction_distance_mm", "original_firstorder_Mean", "original_firstorder_Median",
        "vol_x_caudal", "stone_gland_vol_ratio", "gland_volume_voxels",
        "is_inner", "is_intersect", "anterior_along_ap_mm",
    ] if c in df.columns]
    y = df["difficulty"].to_numpy()
    n_splits, note = base.choose_n_splits(y)
    splits4 = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(df, y))
    print(f"n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))} {note}", flush=True)
    print("extra45", extra45, flush=True)

    m45 = np.isin(y, [4, 5])
    df45 = df.loc[m45].reset_index(drop=True)
    y45 = df45["difficulty"].to_numpy()
    n45 = min(5, int(pd.Series(y45).value_counts().min()))
    splits45 = list(StratifiedKFold(n_splits=n45, shuffle=True, random_state=42).split(df45, y45))
    print(f"4vs5 n={len(y45)} dist={dict(zip(*np.unique(y45, return_counts=True)))} folds={n45}", flush=True)

    sets = feature_sets_45(geo_cols)
    if "stone_gland_vol_ratio" in df.columns:
        sets["gland_ratio"] = ["stone_gland_vol_ratio"]
        sets["height_vol_gland"] = ["height_along_s_mm", "volume_mm3", "stone_gland_vol_ratio"]

    bin_rows = []
    best45 = None
    for set_name, cols in sets.items():
        cols = [c for c in cols if c in df45.columns]
        if not cols:
            continue
        for model, seeds in (("LogReg", [42]), ("BalancedRF", SEEDS)):
            _, _, row = oof_pair(df45, y45, splits45, cols, model, seeds, 5, 4)
            row.update({"tag": f"{set_name}_{model}", "model": model, "features": ",".join(cols)})
            bin_rows.append(row)
            print(
                f"  4vs5 {row['tag']} acc={row['acc']:.3f} F1={row['Macro-F1']:.3f} "
                f"r4={row['recall_4']:.2f} r5={row['recall_5']:.2f} "
                f"seedF1={row['seed_f1_mean']:.3f}±{row['seed_f1_std']:.3f}",
                flush=True,
            )
            key = (row["Macro-F1"], row.get("recall_5", 0), row["acc"])
            if best45 is None or key > best45[0]:
                best45 = (key, row["tag"], cols, model)

    bin_df = pd.DataFrame(bin_rows).sort_values(["Macro-F1", "recall_5"], ascending=False)
    bin_df.to_csv(OUT / "leaderboard_4vs5.csv", index=False, encoding="utf-8-sig")
    print("BEST 4vs5 isolated", best45[1], flush=True)

    # ---- 4-class flats ----
    four_rows = []
    flats = {}
    flat_jobs = [
        ("flat_geo24", list(geo_cols)),
        ("flat_geo24_height", list(geo_cols) + ["height_along_s_mm"]),
        ("flat_geo24_height_vert_already", list(geo_cols) + ["height_along_s_mm"]),  # alias kept once
        ("flat_geo24_height_hu", list(geo_cols) + ["height_along_s_mm", "original_firstorder_Mean"]),
    ]
    seen_geo = set()
    for tag, gcols in flat_jobs:
        key = tuple(gcols)
        if key in seen_geo and tag != "flat_geo24":
            if tag == "flat_geo24_height_vert_already":
                continue
        seen_geo.add(key)
        print(f"fitting {tag} ...", flush=True)
        pred, _ = fx.oof_flat4(df, y, splits4, gcols, rad_cols, seed=42)
        flats[tag] = pred
        row = d3.extra4(y, pred)
        row.update({"tag": tag, "kind": "flat"})
        four_rows.append(row)
        print(
            f"  F1={row['Macro-F1']:.3f} QWK={row['QWK']:.3f} swap12={row['swap_12']} "
            f"r4={row['recall_4']:.2f} r5={row['recall_5']:.2f}",
            flush=True,
        )

    # 7-seed average for geo24+height (stability)
    print("fitting flat_geo24_height 7-seed ...", flush=True)
    p_votes = []
    pred_seeds = []
    for seed in SEEDS:
        pred, _ = fx.oof_flat4(df, y, splits4, list(geo_cols) + ["height_along_s_mm"], rad_cols, seed=seed)
        pred_seeds.append(pred)
    # majority vote
    stack = np.vstack(pred_seeds)
    vote = np.array([np.bincount(stack[:, i], minlength=6).argmax() for i in range(stack.shape[1])])
    flats["flat_geo24_height_vote7"] = vote
    row = d3.extra4(y, vote)
    row.update({"tag": "flat_geo24_height_vote7", "kind": "flat_vote"})
    four_rows.append(row)
    print(f"  vote7 F1={row['Macro-F1']:.3f} r4={row['recall_4']:.2f} r5={row['recall_5']:.2f}", flush=True)

    # 1vs2 residual on baseline and on +height
    for base_tag in ("flat_geo24", "flat_geo24_height"):
        if base_tag not in flats:
            continue
        pred12 = apply_12_residual(flats[base_tag], df, y, splits4)
        flats[f"{base_tag}+resid12"] = pred12
        row = d3.extra4(y, pred12)
        row.update({"tag": f"{base_tag}+resid12_anterior", "kind": "resid12"})
        four_rows.append(row)
        print(f"  {row['tag']} F1={row['Macro-F1']:.3f} r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} r5={row['recall_5']:.2f}", flush=True)

    # 4vs5 residual candidates (pre-specified + isolated best)
    spec_jobs = [
        ("height", ["height_along_s_mm"], "LogReg", [42], 0.0),
        ("height_g10", ["height_along_s_mm"], "LogReg", [42], 0.10),
        ("vol", ["volume_mm3"], "LogReg", [42], 0.0),
        ("height_vol", ["height_along_s_mm", "volume_mm3"], "LogReg", [42], 0.0),
        ("height_vol_g10", ["height_along_s_mm", "volume_mm3"], "LogReg", [42], 0.10),
        ("height_vol_vert", ["height_along_s_mm", "volume_mm3", "vertical_distance_mm"], "LogReg", [42], 0.0),
        ("height_vol_hu", ["height_along_s_mm", "volume_mm3", "original_firstorder_Mean"], "LogReg", [42], 0.0),
        ("caudal", ["vol_x_caudal"], "LogReg", [42], 0.0),
        ("height_BRF7", ["height_along_s_mm"], "BalancedRF", SEEDS, 0.10),
        ("height_vol_BRF7", ["height_along_s_mm", "volume_mm3"], "BalancedRF", SEEDS, 0.10),
    ]
    if best45 is not None:
        spec_jobs.append((f"bestiso_{best45[1]}", list(best45[2]), best45[3], [42] if best45[3] == "LogReg" else SEEDS, 0.10))

    host_tags = [t for t in ("flat_geo24_height+resid12", "flat_geo24+resid12", "flat_geo24_height") if t in flats or t.replace("+resid12", "+resid12") in flats]
    # normalize host keys
    hosts = []
    if "flat_geo24_height" in flats:
        hosts.append(("flat_h", flats["flat_geo24_height"]))
    if "flat_geo24_height+resid12" in flats:
        hosts.append(("flat_h+12", flats["flat_geo24_height+resid12"]))
    elif "flat_geo24_height+resid12" not in flats and "flat_geo24_height" in flats:
        pass
    if "flat_geo24+resid12" in flats:
        hosts.append(("flat24+12", flats["flat_geo24+resid12"]))

    for host_name, host_pred in hosts:
        for spec_name, cols, model, seeds, gate in spec_jobs:
            cols = [c for c in cols if c in df.columns]
            if not cols:
                continue
            tag = f"resid45_{host_name}_{spec_name}"
            print(f"  {tag} ...", flush=True)
            pred = residual_pair(host_pred, df, y, splits4, cols, model, seeds, 5, 4, gate, (4, 5))
            row = d3.extra4(y, pred)
            row.update({"tag": tag, "kind": "resid45"})
            four_rows.append(row)
            print(
                f"    F1={row['Macro-F1']:.3f} r4={row['recall_4']:.2f} r5={row['recall_5']:.2f} "
                f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f}",
                flush=True,
            )
            flats[tag] = pred

    four_df = pd.DataFrame(four_rows).sort_values(["Macro-F1", "QWK", "recall_5"], ascending=False)
    four_df.to_csv(OUT / "leaderboard_4class.csv", index=False, encoding="utf-8-sig")
    best_row = four_df.iloc[0]
    best_tag = best_row["tag"]
    best_pred = flats[best_tag]
    d3.plot_cm4(y, best_pred, f"{best_tag}  (n={len(df)})", OUT / "best_4class_confusion")
    pd.DataFrame({"case_id": df["case_id"], "y_true": y, "y_pred": best_pred}).to_csv(
        OUT / "best_4class_oof.csv", index=False, encoding="utf-8-sig"
    )
    (OUT / "best_summary.json").write_text(json.dumps({
        "best_4vs5_isolated": best45[1] if best45 else None,
        "best_4class_tag": best_tag,
        "best_4class_macro_f1": float(best_row["Macro-F1"]),
        "best_4class_qwk": float(best_row["QWK"]),
        "best_recall_4": float(best_row["recall_4"]),
        "best_recall_5": float(best_row["recall_5"]),
        "baseline_geo24_macro_f1": float(four_df.loc[four_df.tag == "flat_geo24", "Macro-F1"].iloc[0]) if "flat_geo24" in set(four_df.tag) else None,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BEST 4class", best_tag, "F1", float(best_row["Macro-F1"]), flush=True)
    print(four_df[["tag", "Macro-F1", "QWK", "recall_1", "recall_2", "recall_4", "recall_5"]].head(12).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
