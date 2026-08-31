# -*- coding: utf-8 -*-
"""Same OOF protocol: explicit relation + size×location, and anatomy heads.

Routing uses observed relation (available at inference from landmarks + mask).
The outer head is restricted to labels {1,2,3}. This is not a clinical cascade.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_difficulty_optimization_sweep as opt
import run_feature_mode_model_sweep as base

OUT = base.PROJECT / "test" / "difficulty_model_trial" / "exp_relation_anatomy"
RANDOM_STATE = 42
PARAMS = opt.DEFAULT_PARAMS["BalancedRF"]
ZONES = ("outer", "intersect", "inner")
OUTER_LABELS = (1, 2, 3)


def attach_relation_and_interactions(df: pd.DataFrame) -> pd.DataFrame:
    geo = pd.read_csv(base.GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    rel = geo[["case_id", "stone_id", "relation"]].copy()
    out = df.merge(rel, on=["case_id", "stone_id"], how="left")
    if out["relation"].isna().any():
        missing = out.loc[out["relation"].isna(), "case_id"].tolist()
        raise RuntimeError(f"relation missing for {missing}")
    out["rel_outer"] = (out["relation"] == "outer").astype(float)
    out["rel_intersect"] = (out["relation"] == "intersect").astype(float)
    out["rel_inner"] = (out["relation"] == "inner").astype(float)
    out["abs_extraction_distance_mm"] = out["extraction_distance_mm"].abs()
    for zone, dummy in (
        ("outer", "rel_outer"),
        ("intersect", "rel_intersect"),
        ("inner", "rel_inner"),
    ):
        out[f"volume_x_{zone}"] = out["volume_mm3"] * out[dummy]
        out[f"feret_x_{zone}"] = out["max_feret_diameter_mm"] * out[dummy]
    return out


ONEHOT = ["rel_outer", "rel_intersect", "rel_inner"]
INTERACT = ONEHOT + [
    "abs_extraction_distance_mm",
    "volume_x_outer", "volume_x_intersect", "volume_x_inner",
    "feret_x_outer", "feret_x_intersect", "feret_x_inner",
]


def oof_flat(df, y, splits, geo_cols, rad_cols, extra_cols):
    pred = np.full(len(df), -1)
    for tr, va in splits:
        feat = opt.stage_features(df, tr, y[tr], geo_cols + extra_cols, rad_cols, "geo_rad")
        pred[va] = opt.fit_predict(
            "BalancedRF", PARAMS,
            df.iloc[tr][feat].astype(float), y[tr],
            df.iloc[va][feat].astype(float),
        )
    return pred


def fit_proba(X_tr, y_tr, X_va):
    y_tr = np.asarray(y_tr)
    classes = sorted({int(v) for v in y_tr})
    X_tr, X_va = base.impute_train_val(X_tr, X_va)
    if len(classes) == 1:
        return np.full(len(X_va), classes[0], dtype=int), np.ones((len(X_va), 1)), classes
    model, _, _ = opt.make_model("BalancedRF", PARAMS, classes)
    model.fit(X_tr, y_tr)
    return model.predict(X_va).astype(int), model.predict_proba(X_va), list(model.classes_.astype(int))


def oof_flat_outer_mask(df, y, splits, geo_cols, rad_cols, extra_cols):
    pred = np.full(len(df), -1)
    n_remap = 0
    for tr, va in splits:
        feat = opt.stage_features(df, tr, y[tr], geo_cols + extra_cols, rad_cols, "geo_rad")
        p, proba, classes = fit_proba(
            df.iloc[tr][feat].astype(float), y[tr],
            df.iloc[va][feat].astype(float),
        )
        rel = df.iloc[va]["relation"].to_numpy()
        class_index = {int(c): i for i, c in enumerate(classes)}
        allow = [c for c in OUTER_LABELS if c in class_index]
        for j, idx in enumerate(va):
            cur = int(p[j])
            if rel[j] == "outer" and cur not in OUTER_LABELS and allow:
                cur = int(max(allow, key=lambda c: proba[j, class_index[c]]))
                n_remap += 1
            pred[idx] = cur
    return pred, n_remap


def oof_anatomy_heads(df, y, splits, geo_cols, rad_cols, extra_cols, select_on: str):
    pred = np.full(len(df), -1)
    for tr, va in splits:
        tr = list(map(int, tr))
        va = list(map(int, va))
        feat_global = None
        if select_on == "global":
            feat_global = opt.stage_features(
                df, tr, y[tr], geo_cols + extra_cols, rad_cols, "geo_rad"
            )
        for zone in ZONES:
            tr_z = [i for i in tr if df.at[i, "relation"] == zone]
            va_z = [i for i in va if df.at[i, "relation"] == zone]
            if not va_z:
                continue
            if zone == "outer":
                tr_z = [i for i in tr_z if int(y[i]) in OUTER_LABELS]
            if not tr_z:
                pred[va_z] = 1 if zone == "outer" else 4
                continue
            y_tr = y[tr_z]
            feat = feat_global
            if select_on == "zone":
                feat = opt.stage_features(
                    df, tr_z, y_tr, geo_cols + extra_cols, rad_cols, "geo_rad"
                )
            pred[va_z] = opt.fit_predict(
                "BalancedRF", PARAMS,
                df.iloc[tr_z][feat].astype(float), y_tr,
                df.iloc[va_z][feat].astype(float),
            )
    return pred


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    df = attach_relation_and_interactions(df)
    y = df["difficulty"].to_numpy()
    n_splits, note = base.choose_n_splits(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(df, y))
    print(f"n={len(df)} {note} relation={df['relation'].value_counts().to_dict()}", flush=True)
    print(
        "outer by class:",
        df.loc[df["relation"] == "outer", "difficulty"].value_counts().sort_index().to_dict(),
        flush=True,
    )

    rows = []
    store = {}

    def add(tag, architecture, pred, extra=None):
        row = opt.extra_metrics(y, pred)
        illegal = int(((df["relation"] == "outer") & np.isin(pred, [4, 5])).sum())
        row.update({
            "tag": tag,
            "architecture": architecture,
            "illegal_outer_to_45": illegal,
        })
        if extra:
            row.update(extra)
        rows.append(row)
        store[tag] = pred
        print(
            f"{tag}: QWK={row['QWK']:.3f} F1={row['Macro-F1']:.3f} "
            f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} r3={row['recall_3']:.2f} "
            f"acc12={row['acc_12']:.3f} illegal_outer={illegal}",
            flush=True,
        )
        return row

    add("A_baseline_geo_rad", "flat_5class",
        oof_flat(df, y, splits, geo_cols, rad_cols, []))
    add("B_rel_onehot", "flat_5class",
        oof_flat(df, y, splits, geo_cols, rad_cols, ONEHOT))
    add("C_rel_interact", "flat_5class",
        oof_flat(df, y, splits, geo_cols, rad_cols, INTERACT))

    pred_mask, n_remap = oof_flat_outer_mask(df, y, splits, geo_cols, rad_cols, INTERACT)
    add("D_interact_outer_mask", "flat_plus_outer_mask", pred_mask, {"n_remap_outer": n_remap})

    add("E_anatomy_heads_basefeat", "anatomy_heads",
        oof_anatomy_heads(df, y, splits, geo_cols, rad_cols, [], "global"))
    add("F_anatomy_heads_interact", "anatomy_heads",
        oof_anatomy_heads(df, y, splits, geo_cols, rad_cols, INTERACT, "global"))
    add("G_anatomy_heads_zone_mrmr", "anatomy_heads",
        oof_anatomy_heads(df, y, splits, geo_cols, rad_cols, INTERACT, "zone"))

    log = pd.DataFrame(rows).sort_values(["QWK", "Macro-F1"], ascending=False)
    log.to_csv(OUT / "leaderboard.csv", index=False, encoding="utf-8-sig")

    best_tag = log.iloc[0]["tag"]
    best_pred = store[best_tag]
    oof = pd.DataFrame({
        "case_id": df["case_id"],
        "relation": df["relation"],
        "y_true": y,
        **{f"pred_{k}": v for k, v in store.items()},
    })
    oof.to_csv(OUT / "all_oof_predictions.csv", index=False)
    opt.plot_cm(y, store["A_baseline_geo_rad"], "对照：原协议 geo_rad BalancedRF", OUT / "baseline_confusion")
    opt.plot_cm(y, best_pred, f"最佳 · {best_tag}", OUT / "best_confusion")
    opt.plot_cm(y, store["C_rel_interact"], "平铺 + relation交互", OUT / "interact_confusion")
    opt.plot_cm(y, store["F_anatomy_heads_interact"], "解剖条件头 + relation交互", OUT / "anatomy_confusion")
    (OUT / "best_trial.json").write_text(
        json.dumps(log.iloc[0].to_dict(), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print("\n===== leaderboard =====")
    print(log[["tag", "QWK", "Macro-F1", "recall_1", "recall_2", "recall_3", "acc_12", "illegal_outer_to_45"]].to_string(index=False))
    print("best", best_tag, "wrote", OUT)


if __name__ == "__main__":
    main()
