# -*- coding: utf-8 -*-
"""Full model selection on human-confirmed single-stone cases.

Primary metric: Macro-F1. Tie-break: QWK, acc_12, recall_3.
Architectures: flat 5-class, endo-basket cascade, low/high cascade, clinical cascade.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_clinical_cascade as clin
import run_difficulty_optimization_sweep as opt
import run_feature_mode_model_sweep as base

PROJECT = base.PROJECT
base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_人工识别单结石"
opt.OUT = PROJECT / "test" / "difficulty_model_trial" / "exp_human_single_sweep"
OUT = opt.OUT
RANDOM_STATE = opt.RANDOM_STATE


def oof_clinical_same_mode(df, y, skf, geo_cols, rad_cols, mode, model_name, params):
    pred, *_ = clin.oof_clinical(
        df, y, skf, geo_cols, rad_cols, mode, mode, mode, mode, model_name, params
    )
    return pred


def oof_clinical_mix(mode_s1, mode_s2, mode_s3, mode_s4):
    def _run(df, y, skf, geo_cols, rad_cols, mode, model_name, params):
        pred, *_ = clin.oof_clinical(
            df, y, skf, geo_cols, rad_cols,
            mode_s1, mode_s2, mode_s3, mode_s4, model_name, params,
        )
        return pred
    return _run


ARCH = {
    "flat_5class": opt.oof_flat,
    "cascade_endo_basket": opt.oof_cascade_endo,
    "cascade_low_high": opt.oof_cascade_low_high,
    "clinical_cascade": oof_clinical_same_mode,
    "clinical_mix_depthgeo": oof_clinical_mix("geo_rad", "geo_only", "geo_rad", "geo_rad"),
    "clinical_mix_s3geo": oof_clinical_mix("geo_rad", "geo_only", "geo_only", "geo_rad"),
}

# mix arches ignore the job-level feature_mode; still record it as geo_rad
MIX_ARCH = {"clinical_mix_depthgeo", "clinical_mix_s3geo"}


def score_tuple(row: dict) -> tuple:
    return (
        float(row["Macro-F1"]),
        float(row["QWK"]),
        float(row["acc_12"]),
        float(row["recall_3"]),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    y = df["difficulty"].to_numpy()
    n_splits, note = base.choose_n_splits(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    print(f"labels={len(scores)} n={len(df)} dist={dict(zip(*__import__('numpy').unique(y, return_counts=True)))} {note}", flush=True)

    meta = {
        "difficulty_file": str(base.DIFFICULTY_FILE),
        "n_labels": len(scores),
        "n": int(len(df)),
        "class_counts": {int(k): int(v) for k, v in zip(*__import__("numpy").unique(y, return_counts=True))},
        "n_splits": n_splits,
        "primary_metric": "Macro-F1",
        "tie_break": ["QWK", "acc_12", "recall_3"],
        "architectures": list(ARCH),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path = OUT / "all_trials.csv"
    if log_path.exists():
        log_path.unlink()

    jobs = []
    for arch in ("flat_5class", "cascade_endo_basket", "cascade_low_high", "clinical_cascade"):
        for mode in ("geo_rad", "geo_only"):
            for model_name, params in opt.DEFAULT_PARAMS.items():
                jobs.append((arch, mode, model_name, params, f"A_{arch}_{mode}_{model_name}"))
    for arch in ("clinical_mix_depthgeo", "clinical_mix_s3geo"):
        for model_name, params in opt.DEFAULT_PARAMS.items():
            jobs.append((arch, "geo_rad", model_name, params, f"A_{arch}_{model_name}"))
    for arch in ("flat_5class", "cascade_endo_basket", "clinical_cascade"):
        for model_name, grid in opt.GRID.items():
            for params in grid:
                tag = f"B_{arch}_geo_rad_{model_name}_{json.dumps(params, sort_keys=True)}"
                jobs.append((arch, "geo_rad", model_name, params, tag))

    seen, uniq = set(), []
    for job in jobs:
        key = (job[0], job[1], job[2], json.dumps(job[3], sort_keys=True))
        if key not in seen:
            seen.add(key)
            uniq.append(job)
    jobs = uniq
    print(f"planned trials={len(jobs)}", flush=True)

    best = None
    n_ok = n_fail = 0
    for i, (arch, mode, model_name, params, tag) in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] {tag}", flush=True)
        try:
            pred = ARCH[arch](df, y, skf, geo_cols, rad_cols, mode, model_name, params)
            row = opt.extra_metrics(y, pred)
            row.update({
                "tag": tag,
                "architecture": arch,
                "feature_mode": mode,
                "model": model_name,
                "params": json.dumps(params, ensure_ascii=False),
            })
            oof_df = pd.DataFrame({"case_id": df["case_id"], "y_true": y, "y_pred": pred})
            n_ok += 1
        except Exception as exc:
            print(f"  FAIL {exc}", flush=True)
            opt.append_log(log_path, {
                "tag": tag, "architecture": arch, "feature_mode": mode, "model": model_name,
                "params": json.dumps(params, ensure_ascii=False), "error": str(exc),
            })
            n_fail += 1
            continue
        opt.append_log(log_path, row)
        print(
            f"  F1={row['Macro-F1']:.3f} QWK={row['QWK']:.3f} "
            f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} r3={row['recall_3']:.2f}",
            flush=True,
        )
        if best is None or score_tuple(row) > best[0]:
            best = (score_tuple(row), row, oof_df)
            oof_df.to_csv(OUT / "best_oof_predictions.csv", index=False)
            opt.plot_cm(y, oof_df["y_pred"], f"{arch} · {model_name} · {mode}", OUT / "best_confusion")
            (OUT / "best_trial.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    log = pd.read_csv(log_path)
    log = log.sort_values(["Macro-F1", "QWK", "acc_12"], ascending=False)
    log.to_csv(OUT / "leaderboard.csv", index=False, encoding="utf-8-sig")
    print(f"\nok={n_ok} fail={n_fail}")
    print("===== TOP 12 by Macro-F1 =====")
    cols = [c for c in [
        "architecture", "feature_mode", "model", "Macro-F1", "QWK", "Micro-F1",
        "recall_1", "recall_2", "recall_3", "acc_12", "params",
    ] if c in log.columns]
    print(log[cols].head(12).to_string(index=False))
    print("best", OUT / "best_trial.json")


if __name__ == "__main__":
    main()
