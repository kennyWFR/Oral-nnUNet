# -*- coding: utf-8 -*-
"""Cascade {1,2} vs {4,5}, then 1vs2 with palpation features; grid search.

Cohort: model-identified single stone, drop difficulty 3.
Primary metric: Macro-F1.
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
import run_drop_class3 as d3
import run_feature_mode_model_sweep as base

PROJECT = base.PROJECT
base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_模型识别单结石"
OUT = PROJECT / "test" / "difficulty_model_trial" / "exp_palpation_cascade"
PALP = [
    "dist_to_skin_mm",
    "dist_to_oral_air_mm",
    "dist_to_any_air_mm",
    "height_along_s_mm",
    "anterior_along_ap_mm",
    "lateral_from_midline_mm",
]
LABELS = [1, 2, 4, 5]


def feat_cols(df, tr, y_stage, geo_cols, rad_cols, use_rad: bool):
    if not use_rad or len(set(y_stage)) < 2:
        return list(geo_cols)
    selected = base.select_mrmr_fcq(df.iloc[tr][rad_cols].astype(float), np.asarray(y_stage))
    return list(geo_cols) + list(selected)


def oof_flat(df, y, splits, geo_cols, rad_cols, use_rad, model_name, params):
    pred = np.full(len(df), -1)
    for tr, va in splits:
        feat = feat_cols(df, tr, y[tr], geo_cols, rad_cols, use_rad)
        pred[va] = opt.fit_predict(
            model_name, params,
            df.iloc[tr][feat].astype(float), y[tr],
            df.iloc[va][feat].astype(float),
        )
    return pred


def oof_cascade(df, y, splits, c1, c12, c45, rad_cols, r1, r12, r45, model_name, params):
    pred = np.full(len(df), -1)
    for tr, va in splits:
        tr = list(map(int, tr))
        va = list(map(int, va))
        y_c = np.array([12 if y[i] in (1, 2) else 45 for i in tr])
        f1 = feat_cols(df, tr, y_c, c1, rad_cols, r1)
        p1 = opt.fit_predict(
            model_name, params,
            df.iloc[tr][f1].astype(float), y_c,
            df.iloc[va][f1].astype(float),
        )
        tr12 = [i for i in tr if y[i] in (1, 2)]
        if tr12:
            f12 = feat_cols(df, tr12, y[tr12], c12, rad_cols, r12)
            p12 = opt.fit_predict(
                model_name, params,
                df.iloc[tr12][f12].astype(float), y[tr12],
                df.iloc[va][f12].astype(float),
            )
        else:
            p12 = np.full(len(va), 1)
        tr45 = [i for i in tr if y[i] in (4, 5)]
        if tr45:
            f45 = feat_cols(df, tr45, y[tr45], c45, rad_cols, r45)
            p45 = opt.fit_predict(
                model_name, params,
                df.iloc[tr45][f45].astype(float), y[tr45],
                df.iloc[va][f45].astype(float),
            )
        else:
            p45 = np.full(len(va), 4)
        for j, idx in enumerate(va):
            pred[idx] = int(p12[j]) if int(p1[j]) == 12 else int(p45[j])
    return pred


def score_tuple(row):
    return (
        float(row["Macro-F1"]),
        float(row["QWK"]),
        float(row.get("acc_12", 0)),
        float(row.get("recall_2", 0)),
    )


def build_df():
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    geo = pd.read_csv(base.GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    extra = [c for c in PALP if c in geo.columns]
    df = df.merge(geo[["case_id", "stone_id"] + extra], on=["case_id", "stone_id"], how="left")
    df = df[df["difficulty"].isin(LABELS)].reset_index(drop=True)
    return df, geo_cols, extra, rad_cols


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, geo_cols, palp_cols, rad_cols = build_df()
    y = df["difficulty"].to_numpy()
    n_splits, note = base.choose_n_splits(y)
    splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(df, y))
    geo_palp = list(geo_cols) + list(palp_cols)
    print(f"n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))} {note}", flush=True)
    print("palp", palp_cols, flush=True)

    jobs = []
    for use_rad, mode in ((True, "geo_rad"), (False, "geo_only")):
        for model, params in opt.DEFAULT_PARAMS.items():
            jobs.append({
                "kind": "flat", "structure": mode, "model": model, "params": params,
                "c1": geo_cols, "r1": use_rad, "tag": f"A_flat_{mode}_{model}",
            })

    for structure, c1, c12, c45, r1, r12, r45 in (
        ("cas_s1rad_s12palp_s45rad", geo_cols, palp_cols, geo_cols, True, False, True),
        ("cas_s1rad_s12geopalp_s45rad", geo_palp, geo_palp, geo_cols, True, False, True),
        ("cas_s1geo_s12palp_s45geo", geo_cols, palp_cols, geo_cols, False, False, False),
        ("cas_s1rad_s12palp_s45geopalp", geo_cols, palp_cols, geo_palp, True, False, False),
    ):
        for model, params in opt.DEFAULT_PARAMS.items():
            jobs.append({
                "kind": "cascade", "structure": structure, "model": model, "params": params,
                "c1": c1, "c12": c12, "c45": c45, "r1": r1, "r12": r12, "r45": r45,
                "tag": f"A_{structure}_{model}",
            })

    for model, grid in opt.GRID.items():
        for params in grid:
            ptag = json.dumps(params, sort_keys=True)
            jobs.append({
                "kind": "flat", "structure": "geo_rad", "model": model, "params": params,
                "c1": geo_cols, "r1": True, "tag": f"B_flat_geo_rad_{model}_{ptag}",
            })
            jobs.append({
                "kind": "cascade", "structure": "cas_s1rad_s12palp_s45rad",
                "model": model, "params": params,
                "c1": geo_cols, "c12": palp_cols, "c45": geo_cols,
                "r1": True, "r12": False, "r45": True,
                "tag": f"B_cas_palp_{model}_{ptag}",
            })

    seen, uniq = set(), []
    for job in jobs:
        key = (job["kind"], job["structure"], job["model"], json.dumps(job["params"], sort_keys=True),
               job.get("r12"), str(job.get("c12")))
        if key not in seen:
            seen.add(key)
            uniq.append(job)
    jobs = uniq
    print(f"planned={len(jobs)}", flush=True)

    log_path = OUT / "all_trials.csv"
    if log_path.exists():
        log_path.unlink()
    best = None
    n_ok = n_fail = 0
    for i, job in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] {job['tag']}", flush=True)
        try:
            if job["kind"] == "flat":
                pred = oof_flat(df, y, splits, job["c1"], rad_cols, job["r1"], job["model"], job["params"])
            else:
                pred = oof_cascade(
                    df, y, splits, job["c1"], job["c12"], job["c45"], rad_cols,
                    job["r1"], job["r12"], job["r45"], job["model"], job["params"],
                )
            row = d3.extra4(y, pred)
            row.update({
                "tag": job["tag"],
                "architecture": job["kind"],
                "structure": job["structure"],
                "model": job["model"],
                "params": json.dumps(job["params"], ensure_ascii=False),
            })
            n_ok += 1
        except Exception as exc:
            print(f"  FAIL {exc}", flush=True)
            opt.append_log(log_path, {
                "tag": job["tag"], "architecture": job["kind"], "structure": job["structure"],
                "model": job["model"], "error": str(exc),
            })
            n_fail += 1
            continue
        opt.append_log(log_path, row)
        print(
            f"  F1={row['Macro-F1']:.3f} QWK={row['QWK']:.3f} "
            f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} "
            f"r4={row['recall_4']:.2f} r5={row['recall_5']:.2f}",
            flush=True,
        )
        if best is None or score_tuple(row) > best[0]:
            best = (score_tuple(row), row, pred)
            pd.DataFrame({"case_id": df["case_id"], "y_true": y, "y_pred": pred}).to_csv(
                OUT / "best_oof_predictions.csv", index=False
            )
            d3.plot_cm4(y, pred, f"{job['structure']} · {job['model']}  (n={len(df)})", OUT / "best_confusion")
            (OUT / "best_trial.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")

    log = pd.read_csv(log_path).sort_values(["Macro-F1", "QWK"], ascending=False)
    log.to_csv(OUT / "leaderboard.csv", index=False, encoding="utf-8-sig")
    print(f"ok={n_ok} fail={n_fail}")
    cols = [c for c in ["tag", "architecture", "structure", "model", "Macro-F1", "QWK",
                        "recall_1", "recall_2", "recall_4", "recall_5"] if c in log.columns]
    print(log[cols].head(12).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
