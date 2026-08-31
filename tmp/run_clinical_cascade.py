# -*- coding: utf-8 -*-
"""Clinical decision-tree cascade for stone-procedure difficulty.

Stage 1  要不要内镜: 1 vs {2,3,4,5}
Stage 2  口内径路是否仍可用: {2,3} vs {4,5}   (不深/可切或可套 vs 很深或兜底)
Stage 3  网篮头（仅 {2,3}）: 2 vs 3
Stage 4  碎石 vs 口外: 4 vs 5

1/4/5 never receive a 网篮 label from the basket head.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_difficulty_optimization_sweep as opt
import run_feature_mode_model_sweep as base

OUT = base.PROJECT / "test" / "difficulty_model_trial" / "exp_clinical_cascade"
RANDOM_STATE = 42
DEFAULT = opt.DEFAULT_PARAMS


def run_stage(df, tr, va, y_tr, mode, model_name, params, geo_cols, rad_cols):
    feat = opt.stage_features(df, tr, y_tr, geo_cols, rad_cols, mode)
    return opt.fit_predict(
        model_name, params,
        df.iloc[tr][feat].astype(float), y_tr,
        df.iloc[va][feat].astype(float),
    )


def oof_clinical(df, y, skf, geo_cols, rad_cols, mode_s1, mode_s2, mode_s3, mode_s4, model_name, params):
    n = len(df)
    pred = np.full(n, -1)
    p1 = np.full(n, -1)   # 1 or 0
    p2 = np.full(n, -1)   # 23 or 45
    p3 = np.full(n, -1)   # 2 or 3
    p4 = np.full(n, -1)   # 4 or 5
    for tr, va in skf.split(df, y):
        y_s1 = np.array([1 if y[i] == 1 else 0 for i in tr])
        pred_s1 = run_stage(df, tr, va, y_s1, mode_s1, model_name, params, geo_cols, rad_cols)

        tr23_45 = [i for i in tr if y[i] in (2, 3, 4, 5)]
        y_s2 = np.array([23 if y[i] in (2, 3) else 45 for i in tr23_45])
        pred_s2 = run_stage(df, tr23_45, va, y_s2, mode_s2, model_name, params, geo_cols, rad_cols) if tr23_45 else np.full(len(va), 23)

        tr23 = [i for i in tr if y[i] in (2, 3)]
        y_s3 = y[tr23]
        pred_s3 = run_stage(df, tr23, va, y_s3, mode_s3, model_name, params, geo_cols, rad_cols) if tr23 else np.full(len(va), 2)

        tr45 = [i for i in tr if y[i] in (4, 5)]
        y_s4 = y[tr45]
        pred_s4 = run_stage(df, tr45, va, y_s4, mode_s4, model_name, params, geo_cols, rad_cols) if tr45 else np.full(len(va), 4)

        for j, idx in enumerate(va):
            p1[idx] = int(pred_s1[j])
            p2[idx] = int(pred_s2[j])
            p3[idx] = int(pred_s3[j])
            p4[idx] = int(pred_s4[j])
            if p1[idx] == 1:
                pred[idx] = 1
            elif p2[idx] == 23:
                pred[idx] = p3[idx]
            else:
                pred[idx] = p4[idx]
    return pred, p1, p2, p3, p4


def stage_report(y, pred, p1, p2, p3, p4) -> dict:
    y = np.asarray(y)
    need = np.isin(y, [2, 3, 4, 5])
    s1_sens = float((p1[need] == 0).mean()) if need.any() else np.nan  # 检出「要内镜」
    s1_spec = float((p1[y == 1] == 1).mean()) if (y == 1).any() else np.nan
    s1_acc = float(((p1 == 1) == (y == 1)).mean())

    true_2345 = need
    s2_true = np.array([23 if v in (2, 3) else 45 for v in y])
    s2_acc_oracle = float((p2[true_2345] == s2_true[true_2345]).mean()) if true_2345.any() else np.nan

    m23 = np.isin(y, [2, 3])
    s3_acc_oracle = float((p3[m23] == y[m23]).mean()) if m23.any() else np.nan
    routed_23 = (p1 == 0) & (p2 == 23)
    s3_acc_routed = float((pred[routed_23] == y[routed_23]).mean()) if routed_23.any() else np.nan

    m45 = np.isin(y, [4, 5])
    s4_acc_oracle = float((p4[m45] == y[m45]).mean()) if m45.any() else np.nan
    return {
        "s1_need_scope_sens": s1_sens,
        "s1_class1_spec": s1_spec,
        "s1_acc": s1_acc,
        "s2_23_vs_45_acc_oracle": s2_acc_oracle,
        "s3_2_vs_3_acc_oracle": s3_acc_oracle,
        "s3_acc_among_routed": s3_acc_routed,
        "s4_4_vs_5_acc_oracle": s4_acc_oracle,
        "n_routed_to_basket": int(routed_23.sum()),
        "n_pred_class1": int((pred == 1).sum()),
        "n_pred_class3": int((pred == 3).sum()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores = base.load_scores()
    df, geo_cols, rad_cols = base.build_dataset(scores)
    y = df["difficulty"].to_numpy()
    n_splits, note = base.choose_n_splits(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    print(f"n={len(df)} dist={dict(zip(*np.unique(y, return_counts=True)))} {note}", flush=True)

    jobs = []
    # same feature mode at all stages
    for mode in ("geo_rad", "geo_only"):
        for model_name, params in DEFAULT.items():
            jobs.append((mode, mode, mode, mode, model_name, params, f"all_{mode}_{model_name}"))
    # clinical mix: s1 组学辅助「要不要镜」; s2 主要几何（深不深）; s3 几何+组学（大不大/能否越过）; s4 几何+组学
    for model_name, params in DEFAULT.items():
        jobs.append(("geo_rad", "geo_only", "geo_rad", "geo_rad", model_name, params, f"mix_depthgeo_{model_name}"))
    # s3 只用几何（体积/取出距离更贴「大且不深 vs 小可套」）
    for model_name, params in DEFAULT.items():
        jobs.append(("geo_rad", "geo_only", "geo_only", "geo_rad", model_name, params, f"mix_s3geo_{model_name}"))

    # flat baseline with new distance
    flat_pred = opt.oof_flat(df, y, skf, geo_cols, rad_cols, "geo_rad", "BalancedRF", DEFAULT["BalancedRF"])
    flat_row = opt.extra_metrics(y, flat_pred)
    flat_row.update({"tag": "baseline_flat_geo_rad_BalancedRF", "architecture": "flat_5class"})
    print(
        f"baseline flat QWK={flat_row['QWK']:.3f} r1={flat_row['recall_1']:.2f} "
        f"r2={flat_row['recall_2']:.2f} r3={flat_row['recall_3']:.2f}",
        flush=True,
    )

    rows = [flat_row]
    best = None
    for i, (m1, m2, m3, m4, model_name, params, tag) in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] {tag}", flush=True)
        try:
            pred, p1, p2, p3, p4 = oof_clinical(
                df, y, skf, geo_cols, rad_cols, m1, m2, m3, m4, model_name, params
            )
        except Exception as exc:
            print(f"  FAIL {exc}", flush=True)
            rows.append({"tag": tag, "model": model_name, "error": str(exc)})
            continue
        row = opt.extra_metrics(y, pred)
        row.update(stage_report(y, pred, p1, p2, p3, p4))
        row.update({
            "tag": tag,
            "architecture": "clinical_cascade",
            "model": model_name,
            "mode_s1": m1, "mode_s2": m2, "mode_s3": m3, "mode_s4": m4,
            "params": json.dumps(params, ensure_ascii=False),
        })
        rows.append(row)
        print(
            f"  QWK={row['QWK']:.3f} F1={row['Macro-F1']:.3f} "
            f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} r3={row['recall_3']:.2f} "
            f"s1_sens={row['s1_need_scope_sens']:.2f} s1_spec={row['s1_class1_spec']:.2f} "
            f"s3_oracle={row['s3_2_vs_3_acc_oracle']:.2f}",
            flush=True,
        )
        score = (row["QWK"], row["Macro-F1"], row["acc_12"], row["recall_3"])
        if best is None or score > best[0]:
            best = (score, row, pred, p1, p2, p3, p4)

    log = pd.DataFrame(rows)
    log = log.sort_values(["QWK", "Macro-F1"], ascending=False)
    log.to_csv(OUT / "leaderboard.csv", index=False, encoding="utf-8-sig")

    _, brow, pred, p1, p2, p3, p4 = best
    oof = pd.DataFrame({
        "case_id": df["case_id"],
        "y_true": y,
        "y_pred": pred,
        "stage1_need_scope_0": p1,
        "stage2_23_or_45": p2,
        "stage3_2_or_3": p3,
        "stage4_4_or_5": p4,
    })
    oof.to_csv(OUT / "best_oof_predictions.csv", index=False)
    opt.plot_cm(y, pred, f"临床级联 · {brow['model']}  (n={len(df)})", OUT / "best_confusion")
    opt.plot_cm(y, flat_pred, "对照：平铺 BalancedRF geo_rad", OUT / "flat_baseline_confusion")
    (OUT / "best_trial.json").write_text(json.dumps(brow, ensure_ascii=False, indent=2), encoding="utf-8")

    # stage-1 and 2vs3 oracle CMs for the best run
    y_s1 = np.where(y == 1, 1, 0)
    cm1 = confusion_matrix(y_s1, p1, labels=[1, 0])
    pd.DataFrame(cm1, index=["true_1", "true_need_scope"], columns=["pred_1", "pred_need_scope"]).to_csv(
        OUT / "best_stage1_counts.csv"
    )
    m23 = np.isin(y, [2, 3])
    cm23 = confusion_matrix(y[m23], p3[m23], labels=[2, 3])
    pd.DataFrame(cm23, index=["true_2", "true_3"], columns=["pred_2", "pred_3"]).to_csv(
        OUT / "best_stage3_oracle_2vs3_counts.csv"
    )

    print("\n===== leaderboard head =====")
    cols = [c for c in [
        "tag", "model", "QWK", "Macro-F1", "recall_1", "recall_2", "recall_3",
        "acc_12", "s1_need_scope_sens", "s1_class1_spec", "s3_2_vs_3_acc_oracle",
    ] if c in log.columns]
    print(log[cols].head(12).to_string(index=False))
    print("best", brow["tag"], "QWK", brow["QWK"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
